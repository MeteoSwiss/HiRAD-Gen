from abc import ABC, abstractmethod
from contextlib import contextmanager
import random
import torch
import numpy as np
import mlflow
import os
import json

from hirad.distributed import DistributedManager
from hirad.utils.console import PythonLogger
from hirad.datasets import DownscalingDataset
from hirad.models import UNet, EDMPrecondSuperResolution
from hirad.utils.dataset_utils import regrid_icon_to_rotlatlon
from hirad.utils.checkpoint import load_inference_weights

VALIDATION_SEED = 0


@contextmanager
def isolated_rng(seed: int, device: torch.device):
    """Seed the random generators a validation pass uses (torch CPU, torch CUDA on ``device``,
    Python ``random``) with ``seed``, and restore their previous states on exit, so the pass
    draws the same numbers every time and leaves training's random sequence unchanged."""
    device = torch.device(device)
    cuda_devices = [device] if device.type == "cuda" else []
    python_state = random.getstate()
    with torch.random.fork_rng(devices=cuda_devices):
        torch.default_generator.manual_seed(seed)
        for d in cuda_devices:
            with torch.cuda.device(d):
                torch.cuda.manual_seed(seed)
        random.seed(seed)
        try:
            yield
        finally:
            random.setstate(python_state)


class TrainingManagerBase(ABC):
    def __init__(self, dist: DistributedManager, logger: PythonLogger):
        self.dist = dist
        self.logger = logger

    @abstractmethod
    def load_and_preprocess_batch(self):
        pass

    @abstractmethod
    def get_static_data(self):
        pass

    @abstractmethod
    def create_model(self):
        pass

    @abstractmethod
    def run_validation(self):
        pass


class TrainingManagerCorrDiff(TrainingManagerBase):
    def __init__(
                self, 
                dist: DistributedManager, 
                logger: PythonLogger, 
                dataset: DownscalingDataset, 
                input_dtype: torch.dtype, 
                img_shape: tuple[int, int], 
                n_month_hour_channels: int, 
                fp16: bool,
                profile_mode: bool,
                enable_amp: bool,
                amp_dtype: torch.dtype,
                use_apex_gn: bool,
                is_real_target: bool, 
                songunet_checkpoint_level: int,
                use_patching: bool,
                hr_mean_conditioning: bool,
                prev_hr_conditioning: bool,
                logging_method: str,
                ):
        super().__init__(dist, logger)
        self.dataset = dataset
        self.input_dtype = input_dtype
        self.img_shape = img_shape
        self.is_real_target = is_real_target
        self.n_month_hour_channels = n_month_hour_channels
        self.fp16 = fp16
        self.songunet_checkpoint_level = songunet_checkpoint_level
        self.profile_mode = profile_mode
        self.enable_amp = enable_amp
        self.amp_dtype = amp_dtype
        self.use_apex_gn = use_apex_gn
        self.use_patching = use_patching
        self.hr_mean_conditioning = hr_mean_conditioning
        self.prev_hr_conditioning = prev_hr_conditioning
        self.logging_method = logging_method


    def _preprocess_hr_target(self, img):
        """Regrid/reshape, trim, flip and output-normalize a high-res target field, on device.
        Same pipeline for the clean target and the previous-step history field."""
        if self.is_real_target:
            img = regrid_icon_to_rotlatlon(
                img.to(self.dist.device, dtype=self.input_dtype),
                self.dataset.regrid_indices_real,
                self.dataset.regrid_weights_real,
            )
            if self.dataset.trim_edge > 0:
                img = img[:, :, self.dataset.trim_edge:-self.dataset.trim_edge,
                                self.dataset.trim_edge:-self.dataset.trim_edge]
            img = img.flip(-2)
        else:
            img = img.to(self.dist.device, dtype=self.input_dtype)
            img = img.reshape(*img.shape[:-1], *self.img_shape).flip(-2)
        return self.dataset.normalize_output(img)

    def load_and_preprocess_batch(self, dataset_iterator):
        """Load a batch from the iterator and preprocess it (interpolate, normalize, move to device)."""
        img_clean, img_lr, *rest = next(dataset_iterator)
        # Datasets expose optional trailing fields in a fixed order (see the anemoi datasets'
        # __getitem__): the previous-target pair (prev_target, has_prev) is always last, then an
        # integer lead-step label, then the date info for make_time_grids (a date string for
        # anemoi, or hour+month for era5). Pop them from the end in reverse; whatever remains is
        # the date info, passed through unchanged.
        prev_target = None
        has_prev = None
        if getattr(self.dataset, "provides_prev_target", False):
            has_prev = rest[-1].to(self.dist.device)
            prev_target = rest[-2]
            rest = rest[:-2]
        lead_time_label = None
        if getattr(self.dataset, "provides_lead_time", False):
            lead_time_label = rest[-1].to(self.dist.device)
            rest = rest[:-1]
        date_str = rest

        # Interpolate and normalize low-res input
        img_lr = self.dataset.interpolator(
            img_lr.to(self.dist.device, dtype=self.input_dtype)
        ).reshape(*img_lr.shape[:-1], *self.img_shape).flip(-2)
        img_lr = self.dataset.normalize_input(img_lr)

        # Process high-res target (and the previous-step history field the same way)
        img_clean = self._preprocess_hr_target(img_clean)
        prev_hr = self._preprocess_hr_target(prev_target) if prev_target is not None else None

        # Date embedding
        date_embedding = None
        if self.n_month_hour_channels > 0:
            date_embedding = self.dataset.make_time_grids(*date_str, self.dist.device, dtype=self.input_dtype)

        # Memory format
        if self.use_apex_gn:
            img_clean = img_clean.to(self.dist.device, dtype=self.input_dtype, non_blocking=True).to(
                memory_format=torch.channels_last
            )
            img_lr = img_lr.to(self.dist.device, dtype=self.input_dtype, non_blocking=True).to(
                memory_format=torch.channels_last
            )
            if prev_hr is not None:
                prev_hr = prev_hr.to(self.dist.device, dtype=self.input_dtype, non_blocking=True).to(
                    memory_format=torch.channels_last
                )
        else:
            img_clean = img_clean.to(self.dist.device).to(self.input_dtype).contiguous()
            img_lr = img_lr.to(self.dist.device).to(self.input_dtype).contiguous()
            if prev_hr is not None:
                prev_hr = prev_hr.to(self.dist.device).to(self.input_dtype).contiguous()

        return img_clean, img_lr, date_embedding, lead_time_label, prev_hr, has_prev

    def get_static_data(self):
        """Get static data from the dataset, preprocess it and move to device."""
        static_channels = self.dataset.get_static_data()
        if static_channels is not None:
            if isinstance(static_channels, np.ndarray):
                static_channels = torch.from_numpy(static_channels)

            static_channels = static_channels[None, ::].flip(-2)
            if self.use_apex_gn:
                static_channels = static_channels.to(
                    self.dist.device,
                    dtype=self.input_dtype,
                    non_blocking=True,
                ).to(memory_format=torch.channels_last)
            else:
                static_channels = (
                    static_channels.to(self.dist.device)
                    .to(self.input_dtype)
                    .contiguous()
                )
        return static_channels


    def create_model(self, cfg_model_name: str, cfg_model_args: dict):
        """Instantiate the model.

        Lead-time conditioning is a switch (``lead_time_mode`` in the model args), not a
        separate model name: when enabled it adds ``lead_time_channels`` input channels
        (the spatially-broadcast lead-time embedding) on top of the positional embedding.
        """
        n_input_channels = len(self.dataset.input_channels())
        n_static_channels = len(self.dataset.static_channels())
        n_output_channels = len(self.dataset.output_channels())

        img_in_channels = n_input_channels + n_static_channels + self.n_month_hour_channels
        if self.hr_mean_conditioning:
            img_in_channels += n_output_channels
        if self.prev_hr_conditioning and cfg_model_name != "regression":
            # Previous-HR history conditioning (temporal correlation); diffusion stage only.
            # Shaped like an extra output field, concatenated as the last block of y_lr.
            img_in_channels += n_output_channels
        if self.use_patching:
            img_in_channels += n_input_channels + n_static_channels

        img_out_channels = n_output_channels

        self.logger.info(f"Creating model {cfg_model_name} with {img_in_channels} input channels and {img_out_channels} output channels.")

        model_args = {  # default parameters for all networks
            "img_out_channels": img_out_channels,
            "img_resolution": list(self.img_shape),
            "use_fp16": self.fp16,
            "checkpoint_level": self.songunet_checkpoint_level,
        }

        if cfg_model_args:  # override defaults from config file
            model_args.update(cfg_model_args)

        model_args["use_apex_gn"] = self.use_apex_gn
        model_args["profile_mode"] = self.profile_mode

        if self.enable_amp:
            model_args["amp_mode"] = self.enable_amp

        # Total conditioning channels: positional embedding, plus the lead-time embedding
        # when lead_time_mode is on.
        img_in_channels += model_args["N_grid_channels"]
        if model_args.get("lead_time_mode", False):
            if not model_args.get("lead_time_channels"):
                raise ValueError("lead_time_channels must be set when lead_time_mode is True")
            img_in_channels += model_args["lead_time_channels"]

        if cfg_model_name == "regression":
            model = UNet(img_in_channels=img_in_channels, **model_args)
        else:  # diffusion or patched diffusion
            model = EDMPrecondSuperResolution(img_in_channels=img_in_channels, **model_args)
        model_args["img_in_channels"] = img_in_channels

        if self.prev_hr_conditioning and cfg_model_name != "regression":
            # The history block is concatenated into the CROPPED conditioning (the `input` path of
            # patching), right after [regression-mean?, low-res, static], so each patch gets its own
            # region's previous-HR field aligned with the target. Record where it lands in the
            # first-conv input (dim 1) so a warm start zero-inits exactly that block and shifts the
            # pretrained channels after it (see load_model_weights_partial). First-conv input order:
            # [noisy, y_mean?, low-res, static, HIST, low-res(interp), static(interp), date, pos_embd].
            hr_mean_ch = n_output_channels if self.hr_mean_conditioning else 0
            offset = img_out_channels + hr_mean_ch + n_input_channels + n_static_channels
            if not self.use_patching:
                # Non-patched: nothing is cropped; history is appended after the date embedding.
                offset += self.n_month_hour_channels
            model.prev_hr_channels = n_output_channels
            model.prev_hr_insert_offset = offset

        return model, model_args

    def load_regression_model(self, regression_checkpoint_path: str):
        """Load the regression model for the residual loss if applicable."""

        if not os.path.isdir(regression_checkpoint_path):
            raise FileNotFoundError(
                f"Expected this regression checkpoint but not found: {regression_checkpoint_path}"
            )
        #TODO make regression model loading more robust (model type is both in rergession_checkpoint_path and regression_name)
        #TODO add the option to choose epoch to load from / regression_checkpoint_path is now a folder
        regression_model_args_path = os.path.join(regression_checkpoint_path, 'model_args.json')
        if not os.path.isfile(regression_model_args_path):
            raise FileNotFoundError(f"Missing config file at '{regression_model_args_path}'.")

        with open(regression_model_args_path, 'r') as f:
            regression_model_args = json.load(f)

        regression_model_args.update({
            "use_apex_gn": self.use_apex_gn,
            "profile_mode": self.profile_mode,
            "amp_mode": self.enable_amp,
        })

        regression_net = UNet(**regression_model_args)

        load_inference_weights(
            path=regression_checkpoint_path,
            model=regression_net,
            device=self.dist.device
        )
        regression_net.eval().requires_grad_(False).to(self.dist.device)
        if self.use_apex_gn:
            regression_net.to(memory_format=torch.channels_last)
        self.logger.success("Loaded the pre-trained regression model")

        return regression_net


    def run_validation(self, cur_nimg, validation_loader, model, loss_fn, validation_steps,
                    static_channels, batch_size_per_gpu, patching,
                    patch_nums_iter, use_patch_grad_acc):
        """Run validation and return average validation loss.

        Every call evaluates the model in eval mode (no dropout) on the same samples (the first
        ``validation_steps`` batches of ``validation_loader``) with the same random draws (noise
        level, noise, history dropout, patch positions), so the validation loss changes only
        when the model does. Training's random sequence is left unchanged.
        """
        valid_loss_accum = 0
        was_training = model.training
        model.eval()
        with torch.no_grad(), isolated_rng(VALIDATION_SEED + self.dist.rank, self.dist.device):
            validation_iterator = iter(validation_loader)
            for _ in range(validation_steps):
                img_clean_valid, img_lr_valid, date_embedding, lead_time_label, prev_hr, has_prev = self.load_and_preprocess_batch(validation_iterator)

                loss_valid_kwargs = {
                    "net": model,
                    "img_clean": img_clean_valid,
                    "img_lr": img_lr_valid,
                    "static_channels": static_channels,
                    "date_embedding": date_embedding,
                    "augment_pipe": None,
                    "use_apex_gn": self.use_apex_gn,
                }
                if lead_time_label is not None:
                    loss_valid_kwargs["lead_time_label"] = lead_time_label
                if prev_hr is not None:
                    loss_valid_kwargs["prev_hr"] = prev_hr
                    loss_valid_kwargs["has_prev"] = has_prev
                if use_patch_grad_acc is not None:
                    loss_valid_kwargs["use_patch_grad_acc"] = use_patch_grad_acc
                if use_patch_grad_acc:
                    loss_fn.y_mean = None

                for patch_num_per_iter in patch_nums_iter:
                    if patching is not None:
                        patching.set_patch_num(patch_num_per_iter)
                        loss_valid_kwargs["patching"] = patching
                    with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.enable_amp):
                        loss_valid = loss_fn(**loss_valid_kwargs)
                    loss_valid = (loss_valid.sum() / batch_size_per_gpu / patch_num_per_iter).cpu().item()
                    valid_loss_accum += loss_valid / validation_steps / len(patch_nums_iter)
        model.train(was_training)

        valid_loss_sum = torch.tensor([valid_loss_accum], device=self.dist.device)
        if self.dist.world_size > 1:
            torch.distributed.barrier()
            torch.distributed.all_reduce(valid_loss_sum, op=torch.distributed.ReduceOp.SUM)
        average_valid_loss = (valid_loss_sum / self.dist.world_size).item()
        if self.dist.rank == 0 and self.logging_method == "mlflow":
            mlflow.log_metric("validation_loss", average_valid_loss, cur_nimg)

        return average_valid_loss