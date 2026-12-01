import hydra
import os
import json
import time
import traceback
from collections import defaultdict
from omegaconf import OmegaConf, DictConfig
import torch
import torch._dynamo
import numpy as np
import contextlib

from hirad.distributed import DistributedManager
from hirad.utils.console import PythonLogger, RankZeroLoggingWrapper
from concurrent.futures import ThreadPoolExecutor

from hirad.models import EDMPrecondSuperResolution, UNet
from hirad.inference import Generator
from hirad.utils.inference_utils import (
    save_results,
    forecast_run_key_and_step,
    accumulate_tp_channels,
    validate_tp_not_pre_accumulated,
)
from hirad.utils.function_utils import get_time_from_range
from hirad.utils.checkpoint import load_inference_weights
from hirad.utils.config_checks import check_generation_config
from hirad.models.conditioning import date_embedding_channels, network_input_channels
from hirad.utils.dataset_utils import regrid_icon_to_rotlatlon

from hirad.datasets import get_dataset_and_sampler_inference

from hirad.utils.train_helpers import set_patch_shape

def _log_writer_exception(logger, future):
    """done_callback for a writer_executor future: log a save_results failure as soon
    as it happens, rather than letting it sit silent until the final thread.result()
    sweep after every step has already been submitted (which, on a long run, can be
    well after the job's walltime runs out -- see thread.result() below)."""
    exc = future.exception()
    if exc is not None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        logger.error(f"Writer thread failed:\n{tb}")


def _sync_t() -> float:
    """Return wall-clock time after synchronizing all pending CUDA ops."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


@hydra.main(version_base="1.2", config_path="../conf", config_name="config_generate")
def main(cfg: DictConfig) -> None:
    """Generate random dowscaled atmospheric states using the techniques described in the paper
    "Elucidating the Design Space of Diffusion-Based Generative Models".
    """
    # torch.backends.cudnn.enabled = False
    # Initialize distributed manager
    DistributedManager.initialize()
    dist = DistributedManager()
    device = dist.device

    # Initialize logger
    logger = PythonLogger("generate")  # General python logger
    logger0 = RankZeroLoggingWrapper(logger, dist)

    # Synchronize
    if dist.world_size > 1:
        torch.distributed.barrier()

    # Data handling (statistics, regridding, inputs, outputs) stays in float32; force_fp16 only makes
    # the networks compute in float16 (they cast their inputs, see net.use_fp16 below). In float16,
    # 2t would be normalized with its mean rounded to 0.25 K and tp (~1e-4 m) would lose most digits.
    input_dtype = torch.float32

    # Parse the inference input times
    if cfg.generation.get("times_range", None) and cfg.generation.get("times", None):
        raise ValueError("Either times_range or times must be provided, but not both")
    if cfg.generation.get("times_range", None):
        times = get_time_from_range(cfg.generation.times_range, time_format="%Y%m%d-%H%M") #TODO check what time formats we are using and adapt
    elif cfg.generation.get("times", None):
        times = cfg.generation.times
    else:
        raise ValueError("Either times_range or times must be provided")

    # Create dataset object
    dataset_cfg = OmegaConf.to_container(cfg.dataset)
    if "has_lead_time" in cfg.generation:
        has_lead_time = cfg.generation["has_lead_time"]
    else:
        has_lead_time = False
    dataset, sampler = get_dataset_and_sampler_inference(
        dataset_cfg=dataset_cfg, times=times, has_lead_time=has_lead_time
    )
    dataset.stats_to_torch(device=dist.device, dtype=input_dtype)
    dataset.interpolator.to(device=dist.device)
    is_real_target = dataset_cfg.get("type").split("_")[-1] == "real"
    if is_real_target:
        dataset.regrid_indices_real = dataset.regrid_indices_real.to(dist.device)
        dataset.regrid_weights_real = dataset.regrid_weights_real.to(dist.device, dtype=input_dtype)      
    img_shape = dataset.image_shape()
    img_out_channels = len(dataset.output_channels())


    #TODO: Isolate loading into the method of generator
    # Parse the inference mode
    if cfg.generation.inference_mode == "regression":
        load_net_reg, load_net_res = True, False
    elif cfg.generation.inference_mode == "diffusion":
        # The output is the diffusion residual in physical units: full prediction minus the
        # regression mean. So the regression is always needed, to define the residual and (with
        # hr_mean_conditioning) as the diffusion model's input. A residual is not a forecast, so
        # it is never written as GRIB (EvalML reads the GRIB output as forecasts).
        load_net_reg, load_net_res = True, True
        if getattr(getattr(cfg.generation, "io", None), "output_format", "torch") != "torch":
            raise ValueError(
                "inference_mode 'diffusion' writes the residual, not a forecast: set "
                "generation.io.output_format=torch (GRIB output is not allowed in this mode)"
            )
    elif cfg.generation.inference_mode == "all":
        load_net_reg, load_net_res = True, True
    else:
        raise ValueError(f"Invalid inference mode {cfg.generation.inference_mode}")

    # Parse the patch shape
    if cfg.generation.patching:
        patch_shape_x = cfg.generation.patch_shape_x
        patch_shape_y = cfg.generation.patch_shape_y
    else:
        patch_shape_x, patch_shape_y = None, None
    patch_shape = (patch_shape_y, patch_shape_x)
    use_patching, img_shape, patch_shape = set_patch_shape(img_shape, patch_shape)

    # The config and dataset must match how the checkpoints were trained; checked before any
    # weights are loaded (a missing model_args.json is reported when its model is loaded).
    checkpoints, expected_channels = {}, {}
    n_date = date_embedding_channels(dataset_cfg.get("n_month_hour_channels") or 0)
    for name, load, path_key in (("regression", load_net_reg, "reg_ckpt_path"),
                                 ("diffusion", load_net_res, "res_ckpt_path")):
        args_path = os.path.join(cfg.generation.io[path_key], "model_args.json") if load else None
        if args_path is None or not os.path.isfile(args_path):
            continue
        with open(args_path, "r") as f:
            checkpoints[name] = json.load(f)
        diffusion = name == "diffusion"
        expected_channels[name] = network_input_channels(
            len(dataset.input_channels()), len(dataset.static_channels()), img_out_channels, n_date,
            hr_mean=diffusion and bool(cfg.generation.hr_mean_conditioning),
            prev_hr=diffusion and bool(cfg.generation.get("prev_hr_conditioning", False)),
            patching=diffusion and use_patching,
            n_grid=checkpoints[name].get("N_grid_channels", 4),  # 4: SongUNetPosEmbd's default
            n_lead_time=(checkpoints[name].get("lead_time_channels") or 0)
            if checkpoints[name].get("lead_time_mode", False) else 0,
        )
    for warning in check_generation_config(
        cfg.generation,
        provides_lead_time=getattr(dataset, "provides_lead_time", False),
        provides_prev_target=getattr(dataset, "provides_prev_target", False),
        checkpoints=checkpoints,
        expected_input_channels=expected_channels,
    ):
        logger0.warning(warning)

    # GroupNorm implementation; None keeps the one recorded in each checkpoint's model_args.json.
    # Checkpoints load into either implementation (see match_group_norm_layout).
    gn_override = cfg.generation.perf.get("use_apex_gn", None)
    use_apex_gn = True if gn_override is None else bool(gn_override)
    # Load diffusion network, move to device, change precision
    if load_net_res:
        res_ckpt_path = cfg.generation.io.res_ckpt_path
        logger0.info(f'Loading correction network from "{res_ckpt_path}"...')

        diffusion_model_args_path = os.path.join(res_ckpt_path, 'model_args.json')
        if not os.path.isfile(diffusion_model_args_path):
            raise FileNotFoundError(f"Missing config file at '{diffusion_model_args_path}'.")
        with open(diffusion_model_args_path, 'r') as f:
            diffusion_model_args = json.load(f)
        # Disable AMP for inference (even if model is trained with AMP)
        if "amp_mode" in diffusion_model_args:
            diffusion_model_args["amp_mode"] = False
        if gn_override is not None:
            diffusion_model_args["use_apex_gn"] = bool(gn_override)
        use_apex_gn = diffusion_model_args.get("use_apex_gn", False)

        net_res = EDMPrecondSuperResolution(**diffusion_model_args)

        load_inference_weights(
            path=res_ckpt_path,
            model=net_res,
            device=dist.device
        )
        
        net_res = net_res.eval().to(device)
        if use_apex_gn:
            net_res = net_res.to(memory_format=torch.channels_last)
        if cfg.generation.perf.force_fp16:
            net_res.use_fp16 = True
    else:
        net_res = None

    # load regression network, move to device, change precision
    if load_net_reg:
        reg_ckpt_path = cfg.generation.io.reg_ckpt_path
        logger0.info(f'Loading regression network from "{reg_ckpt_path}"...')


        regression_model_args_path = os.path.join(reg_ckpt_path, 'model_args.json')
        if not os.path.isfile(regression_model_args_path):
            raise FileNotFoundError(f"Missing config file at '{regression_model_args_path}'.")
        with open(regression_model_args_path, 'r') as f:
            regression_model_args = json.load(f)
        # Disable AMP for inference (even if model is trained with AMP)
        if "amp_mode" in regression_model_args:
            regression_model_args["amp_mode"] = False
        if gn_override is not None:
            regression_model_args["use_apex_gn"] = bool(gn_override)
        use_apex_gn_reg = regression_model_args.get("use_apex_gn", False)

        net_reg = UNet(**regression_model_args)

        load_inference_weights(
            path=reg_ckpt_path,
            model=net_reg,
            device=dist.device
        )
        
        net_reg = net_reg.eval().to(device)
        if use_apex_gn_reg:
            net_reg = net_reg.to(memory_format=torch.channels_last)
        if cfg.generation.perf.force_fp16:
            net_reg.use_fp16 = True
    else:
        net_reg = None

    # Reset since we are using a different mode.
    if cfg.generation.perf.use_torch_compile:
        torch._dynamo.config.cache_size_limit = 264
        torch._dynamo.reset()
        if net_res:
            net_res = torch.compile(net_res)
        if net_reg:
            net_reg = torch.compile(net_reg)



    generator = Generator(
        net_reg=net_reg,
        net_res=net_res,
        batch_size=cfg.generation.seed_batch_size,
        ensemble_size=cfg.generation.num_ensembles,
        hr_mean_conditioning=cfg.generation.hr_mean_conditioning,
        n_out_channels=img_out_channels,
        inference_mode=cfg.generation.inference_mode,
        dist=dist,
        )

    if use_patching:
        generator.initialize_patching(img_shape=img_shape,
                                      patch_shape=patch_shape,
                                      boundary_pix=cfg.generation.boundary_pix,
                                      overlap_pix=cfg.generation.overlap_pix,
                                      )
    sampler_params = dict(OmegaConf.to_container(cfg.sampler.params, resolve=True)) if "params" in cfg.sampler else {}
    sampler_params["use_apex_gn"] = use_apex_gn
    generator.initialize_sampler(cfg.sampler.type, **sampler_params)
    
    # generate images
    _io_cfg = getattr(cfg.generation, "io", None)
    output_path = getattr(_io_cfg, "output_path", "./outputs")
    output_format = getattr(_io_cfg, "output_format", "torch")
    if output_format not in ['torch', 'grib', 'both']:
        raise ValueError(f'Invalid output format {output_format}, must be \'torch\', \'grib\' or \'both\'')
    grib_template_path = getattr(_io_cfg, "grib_template_path", "")
    logger0.info(f"Generating images, saving results to {output_path}...")
    batch_size = 1
    warmup_steps = min(len(times) - 1, 2)
    enable_timing = cfg.generation.perf.get("enable_timing", True)
    _t = _sync_t if enable_timing else (lambda: 0.0)

    torch_cuda_profiler = (
        torch.cuda.profiler.profile()
        if torch.cuda.is_available() and cfg.generation.perf.get("profile", False)
        else contextlib.nullcontext()
    )
    torch_nvtx_profiler = (
        torch.autograd.profiler.emit_nvtx()
        if torch.cuda.is_available() and cfg.generation.perf.get("profile", False)
        else contextlib.nullcontext()
    )
    with torch_cuda_profiler:
        with torch_nvtx_profiler:
            with torch.inference_mode():

                data_loader = torch.utils.data.DataLoader(
                    dataset=dataset, sampler=sampler, batch_size=1, pin_memory=True,
                    num_workers=4, persistent_workers=True,
                )
                time_index = -1
                if dist.rank == 0:
                    writer_executor = ThreadPoolExecutor(
                        max_workers=cfg.generation.perf.num_writer_workers
                    )
                    writer_threads = []
                    # tp (precip) is only predicted/stored per-step (the 1h increment); GRIB/
                    # EvalML need a running total since forecast start (see the 'tp' comment in
                    # get_grib_template). Accumulate it here -- in the main, strictly
                    # sequential loop -- rather than in save_results itself, since that runs
                    # on writer_executor's thread pool where step order isn't guaranteed.
                    # Keyed per forecast run (base_time, or the fake base date for reanalysis
                    # data) since generation can cover multiple runs/times out of any order.
                    # Toggle via generation.accumulate_tp (default False): saved tp stays the
                    # per-step 1h increment. Set True to accumulate a running total since
                    # forecast start (GRIB/EvalML); tp_idx/input_tp_idx=None skips it.
                    # Diffusion prediction and regression prediction are two independent per-step
                    # predictions, so each needs its own running total (cumulative_precip /
                    # cumulative_precip_reg) -- one can't be derived from the other.
                    accumulate_tp = cfg.generation.get("accumulate_tp", False)
                    tp_idx = next(
                        (i for i, ch in enumerate(dataset.output_channels()) if ch.name == 'tp'),
                        None,
                    ) if accumulate_tp else None
                    cumulative_precip: dict = {}  # run_key -> (last_step_num, running total)
                    cumulative_precip_reg: dict = {}
                    # Baseline tp is the low-res input, not a model prediction. It only needs
                    # re-accumulating for real forecast data (base_times is not None): the IFS
                    # input pipeline deaccumulates tp to a 1h-increment during zarr build (see
                    # ifs_hres_precompute.py), same as the training target. Reanalysis (ERA5)
                    # input tp is a native 1h accumulation, not a deaccumulated forecast
                    # quantity, so it needs no re-accumulation.
                    input_tp_idx = next(
                        (i for i, ch in enumerate(dataset.input_channels()) if ch.name == 'tp'),
                        None,
                    ) if accumulate_tp else None
                    cumulative_precip_baseline: dict = {}
                    # Per-run history of baseline's raw (pre-accumulation) per-step tp, as a
                    # cheap spatial-mean scalar -- checked once per run after generation
                    # finishes (see validate_tp_not_pre_accumulated below) in case the "always
                    # deaccumulated" assumption above is ever wrong for some input pipeline.
                    baseline_tp_raw_history: dict = {}  # run_key -> [mean(tp_step), ...]
                    # Largest step a run reaches, so accumulate_tp_channel can drop a run from
                    # its cumulative dict once its final step is done (bounds memory to the runs
                    # still in flight, ~max_lead/init_spacing, rather than every run seen).
                    tp_run_max_lead = None
                    if tp_idx is not None or input_tp_idx is not None:
                        if hasattr(dataset, "base_time"):  # forecast: last step = (capped) max lead
                            steps_h = (dataset._input_dataset.steps / np.timedelta64(1, "h")).astype(int)
                            cap = getattr(dataset, "_max_lead_hours", None)
                            tp_run_max_lead = int(steps_h.max()) if cap is None else min(int(steps_h.max()), int(cap))
                        else:                              # reanalysis: fake step = hour of day (0..23)
                            tp_run_max_lead = 23

                # Create timer objects only if CUDA is available
                use_cuda_timing = torch.cuda.is_available()
                if use_cuda_timing:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                else:
                    # Dummy no-op functions for CPU case
                    class DummyEvent:
                        def record(self):
                            pass

                        def synchronize(self):
                            pass

                        def elapsed_time(self, _):
                            return 0

                    start = end = DummyEvent()

                # Per-section timing accumulators (wall-clock, GPU-synchronized)
                step_timings = defaultdict(float)
                timed_step_count = 0

                #TODO: Isolate static channel loading into the method of generator or reuse training manager static channel loading
                static_channels = dataset.get_static_data()
                if static_channels is not None:
                    static_channels = static_channels[None, ::].flip(-2)
                    if use_apex_gn:
                        static_channels = static_channels.to(
                            dist.device,
                            dtype=input_dtype,
                            non_blocking=True,
                        ).to(memory_format=torch.channels_last)
                    else:
                        static_channels = (
                            static_channels.to(dist.device)
                            .to(input_dtype)
                            .contiguous()
                        )
                times = dataset.time()
                # Present only on datasets where a valid time can be reached by more
                # than one (reference_time, step) pair (e.g. forecast datasets with
                # overlapping lead times); used to keep such pairs from overwriting
                # each other's output.
                base_times = dataset.base_time() if hasattr(dataset, "base_time") else None

                # Previous-HR temporal conditioning. When the diffusion net has the prev-HR input
                # channels, every step must supply them: the model's own previous prediction during
                # an autoregressive rollout, or a zeros ("null") field otherwise. `rollout` carries
                # the prediction across temporally-adjacent samples (reset at segment boundaries via
                # dataset.previous_index); without it the model runs in its no-history mode.
                prev_hr_conditioning = cfg.generation.get("prev_hr_conditioning", False)
                rollout = cfg.generation.get("rollout", False)
                # Where the history field comes from: "rollout" = the model's own previous output
                # (autoregressive), "teacher_forced" = the ground-truth previous target from the
                # dataset (needs provide_prev_target; a diagnostic to separate exposure bias from
                # a weak/unused conditioning), "zeros" = always null.
                history_source = cfg.generation.get("history_source", "rollout")
                # Periodic rollout reset: when set (in hours), force the null (no-history) token at
                # the start of each period so the autoregressive history cannot accumulate error
                # indefinitely. 24 -> reset at each day's first hour (00:00); 12 -> 00/12;
                # 6 -> 00/06/12/18. None/0 -> continuous rollout (no reset).
                rollout_reset_hours = cfg.generation.get("rollout_reset_hours", None)
                # Autoregressive rollout supports multi-rank: the ensemble is split across ranks
                # (Generator.get_rank_batches) and all ranks step the same time sequence in
                # lockstep. Each rank carries its own members' predictions as their history
                # (below), so the history needs no gather or broadcast.
                prev_out = None
                prev_pos = None

                # t_iter_end is updated at the end of each loop body; the gap between
                # t_iter_end[i] and the start of body[i+1] equals DataLoader fetch time.
                t_iter_end = _t()
                for index, (image_tar, image_lr, *rest) in enumerate(
                    iter(data_loader)
                ):
                    # Datasets expose optional trailing fields in a fixed order (see the anemoi
                    # datasets' __getitem__): the previous-target pair (prev_target, has_prev) is
                    # last, then the lead-time label, then the date info. Pop them from the end.
                    prev_target_raw = None
                    if getattr(dataset, "provides_prev_target", False):
                        prev_target_raw = rest[-2]  # GT previous-step target (for teacher-forced history)
                        rest = rest[:-2]
                    # Lead-time-conditioned forecast datasets append an integer lead label;
                    # everything before it is the date info for make_time_grids.
                    if getattr(dataset, "provides_lead_time", False):
                        lead_time_label = rest[-1].to(dist.device).contiguous()
                        date_str = rest[:-1]
                    else:
                        lead_time_label = None
                        date_str = rest
                    t_iter_start = _t()
                    t_data_load = t_iter_start - t_iter_end

                    t_preproc_start = _t()
                    
                    time_index += 1
                    if dist.rank == 0:
                        logger0.info(f"starting index: {time_index} time: {times[sampler[time_index]]}")

                    if time_index == warmup_steps:
                        start.record()

                    #TODO: Move all the data processing inside the generator and just pass raw data to it. This includes regridding, normalization, date embedding creation, etc.
                    # Same as with static channel loading, we can reuse some of the code from training manager for this. This will also make it easier to maintain and update the data processing steps in one place.
                    if is_real_target:
                        image_tar = regrid_icon_to_rotlatlon(
                            image_tar.to(dist.device, dtype=input_dtype),
                            dataset.regrid_indices_real,
                            dataset.regrid_weights_real,
                        )
                        if dataset.trim_edge > 0:
                            image_tar = image_tar[:, :, dataset.trim_edge:-dataset.trim_edge, dataset.trim_edge:-dataset.trim_edge]
                        #image_tar = image_tar.flip(-2)  # May be needed
                    else:
                        image_tar = image_tar.reshape(*image_tar.shape[:-1], *dataset.image_shape())
                    image_lr = dataset.interpolator(image_lr.to(dist.device, dtype=input_dtype)).reshape(*image_lr.shape[:-1], *dataset.image_shape()).flip(-2)
                    image_lr = dataset.normalize_input(image_lr)
                    if use_apex_gn:
                        image_lr = image_lr.to(memory_format=torch.channels_last)
                    date_embedding = None
                    if dataset._n_month_hour_channels:
                        date_embedding = dataset.make_time_grids(*date_str, dist.device, dtype=input_dtype)

                    random_seed = cfg.generation.get("random_seed", None)+index if cfg.generation.get("randomize", False) and cfg.generation.get("random_seed", None) is not None else None
                    t_preproc_end = _t()

                    prev_hr = None
                    if prev_hr_conditioning:
                        cur_pos = sampler[time_index]
                        # Reset point? times[cur_pos] is a 'YYYYMMDD-HHMM' string; reset when the
                        # hour-of-day aligns with the period (e.g. 24 -> every day at 00:00).
                        reset_now = False
                        if rollout_reset_hours:
                            cur_hour = int(times[cur_pos].split('-')[1][:2])
                            reset_now = (cur_hour % rollout_reset_hours == 0)
                        if history_source == "teacher_forced" and prev_target_raw is not None:
                            # Ground-truth previous target, preprocessed to the model's normalized
                            # output space exactly like training (regrid/trim/flip/normalize_output).
                            if is_real_target:
                                ph = regrid_icon_to_rotlatlon(
                                    prev_target_raw.to(dist.device, dtype=input_dtype),
                                    dataset.regrid_indices_real, dataset.regrid_weights_real,
                                )
                                if dataset.trim_edge > 0:
                                    ph = ph[:, :, dataset.trim_edge:-dataset.trim_edge, dataset.trim_edge:-dataset.trim_edge]
                                ph = ph.flip(-2)
                            else:
                                ph = prev_target_raw.to(dist.device, dtype=input_dtype)
                                ph = ph.reshape(*ph.shape[:-1], *dataset.image_shape()).flip(-2)
                            prev_hr = dataset.normalize_output(ph)
                        elif history_source == "rollout" and rollout and prev_out is not None and dataset.previous_index(cur_pos) == prev_pos and not reset_now:
                            prev_hr = prev_out
                        else:
                            # First step of a segment/reset period, no-history mode, or zeros source: null token.
                            prev_hr = torch.zeros(
                                (1, img_out_channels, *image_lr.shape[-2:]),
                                device=dist.device, dtype=input_dtype,
                            )
                        if use_apex_gn:
                            prev_hr = prev_hr.to(memory_format=torch.channels_last)

                    t_gen_start = _t()
                    image_out, image_reg, image_out_local = generator.generate(
                                                image_lr,
                                                static_channels=static_channels,
                                                date_embedding=date_embedding,
                                                lead_time_label=lead_time_label,
                                                prev_hr=prev_hr,
                                                randomize=cfg.generation.get("randomize", False),
                                                random_seed=random_seed,
                                                skip_timing=(not enable_timing or time_index < warmup_steps),
                                            )
                    t_gen_end = _t()

                    if rollout and prev_hr_conditioning:
                        # Carry each ensemble member's OWN prediction (normalized, model-internal
                        # orientation) as that member's history next step, so every member forms its
                        # own coherent autoregressive trajectory rather than all members sharing the
                        # (blurry) ensemble mean. image_out_local is this rank's own members only
                        # (shape (E_local, C, H, W)); the ensemble split across ranks is stable across
                        # steps, so each rank carries its slice forward with no gather/broadcast.
                        prev_out = image_out_local
                        prev_pos = sampler[time_index]

                    t_postproc_start = _t()
                    if dist.rank == 0:
                        batch_size = image_out.shape[0]
                        # write out data in a seperate thread so we don't hold up inferencing
                        image_tar = image_tar[0].squeeze().cpu().numpy()
                        if cfg.generation.inference_mode == "diffusion":
                            # Residual in physical units: full prediction minus regression mean.
                            # (Denormalizing the normalized residual itself would add the channel
                            # mean and, for tp, apply the Box-Cox inverse.) tp can be negative.
                            prediction_phys = (
                                dataset.denormalize_output(image_reg + image_out)
                                - dataset.denormalize_output(image_reg)
                            )
                        else:
                            prediction_phys = dataset.denormalize_output(image_out)
                        prediction_ensemble = prediction_phys.squeeze().flip(-2).cpu().numpy()
                        baseline = dataset.denormalize_input(image_lr)[0].squeeze().flip(-2).cpu().numpy()
                        if image_reg is not None:
                            mean_pred = dataset.denormalize_output(image_reg)[0].squeeze().flip(-2).cpu().numpy()

                        is_forecast = base_times is not None
                        if tp_idx is not None or (input_tp_idx is not None and is_forecast):
                            run_key, step_num = forecast_run_key_and_step(
                                times[sampler[time_index]],
                                base_times[sampler[time_index]] if base_times is not None else None,
                            )
                            final_step = tp_run_max_lead is not None and step_num >= tp_run_max_lead
                            if input_tp_idx is not None and is_forecast:
                                raw_tp = np.take(baseline, input_tp_idx, axis=baseline.ndim - 3)
                                baseline_tp_raw_history.setdefault(run_key, []).append(float(np.nanmean(raw_tp)))
                            accumulate_tp_channels(
                                prediction_ensemble,
                                mean_pred if image_reg is not None else None,
                                baseline,
                                tp_idx, input_tp_idx, is_forecast,
                                run_key, step_num,
                                cumulative_precip, cumulative_precip_reg, cumulative_precip_baseline,
                                final_step=final_step,
                            )
                    t_postproc_end = _t()

                    t_write_start = _t()
                    if dist.rank == 0:
                        writer_future = writer_executor.submit(
                            save_results,
                            output_path,
                            times[sampler[time_index]],
                            dataset,
                            prediction_ensemble,
                            image_tar,
                            baseline,
                            mean_pred if image_reg is not None else None,
                            base_time=base_times[sampler[time_index]] if base_times is not None else None,
                            output_format=output_format,
                            grib_template_path=grib_template_path,
                        )
                        writer_future.add_done_callback(lambda f: _log_writer_exception(logger, f))
                        writer_threads.append(writer_future)
                    t_write_end = _t()

                    if enable_timing and time_index >= warmup_steps:
                        timed_step_count += 1
                        step_timings["data_loading"] += t_data_load
                        step_timings["preprocessing"] += t_preproc_end - t_preproc_start
                        step_timings["generation"] += t_gen_end - t_gen_start
                        step_timings["postprocessing"] += t_postproc_end - t_postproc_start
                        step_timings["io_submit"] += t_write_end - t_write_start

                    t_iter_end = _t()

                end.record()
                end.synchronize()

                if dist.rank == 0:
                    # Sanity check, now that every run's steps are in: flag any forecast run
                    # whose baseline tp never decreased (see validate_tp_not_pre_accumulated),
                    # in case the "input is always deaccumulated" assumption behind
                    # baseline_tp_raw_history above doesn't hold for some input pipeline.
                    for run_key, raw_history in baseline_tp_raw_history.items():
                        validate_tp_not_pre_accumulated(raw_history, run_key)

                elapsed_time = (
                    start.elapsed_time(end) / 1000.0 if use_cuda_timing else 0
                )  # Convert ms to s
                timed_steps = time_index + 1 - warmup_steps
                if dist.rank == 0 and use_cuda_timing:
                    average_time_per_batch_element = elapsed_time / timed_steps / batch_size
                    logger.info(
                        f"Total time to run {timed_steps} steps and {batch_size} members = {elapsed_time} s"
                    )
                    logger.info(
                        f"Average time per batch element = {average_time_per_batch_element} s"
                    )

                # Log per-section timing breakdown
                if dist.rank == 0 and timed_step_count > 0:
                    logger0.info("--- Inference timing breakdown (avg over timed steps, wall-clock GPU-synced) ---")
                    for key in ["data_loading", "preprocessing", "generation", "postprocessing", "io_submit"]:
                        avg = step_timings[key] / timed_step_count
                        logger0.info(f"  {key:20s}: {avg:.3f} s/step")
                    # Log generator's internal breakdown (regression / diffusion / gather)
                    gen_timings = generator.get_timings()
                    if gen_timings:
                        logger0.info("--- Generator internal timing breakdown (avg over timed steps, warmup excluded) ---")
                        for key, (total, count) in gen_timings.items():
                            avg = total / count if count > 0 else 0.0
                            if key.endswith("_calls"):
                                logger0.info(f"  {key:20s}: {avg:.1f} calls/step  (n={count})")
                            else:
                                logger0.info(f"  {key:20s}: {avg:.3f} s/step  (n={count})")
                        # Derived: average time per individual net() forward call
                        if "diff_net_forward" in gen_timings and "diff_net_forward_calls" in gen_timings:
                            fwd_total, fwd_count = gen_timings["diff_net_forward"]
                            calls_total, calls_count = gen_timings["diff_net_forward_calls"]
                            if calls_total > 0:
                                per_call_ms = (fwd_total / calls_total) * 1000
                                logger0.info(f"  {'diff_net_fwd/call':20s}: {per_call_ms:.1f} ms/call")

                # make sure all the workers are done writing
                if dist.rank == 0:
                    for thread in list(writer_threads):
                        thread.result()
                        writer_threads.remove(thread)
                    writer_executor.shutdown()

    if dist.rank == 0:
        f.close()
    logger0.info("Generation Completed.")


if __name__ == "__main__":
    main()