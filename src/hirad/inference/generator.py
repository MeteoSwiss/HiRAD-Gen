from typing import Callable
from functools import partial
import time
from collections import defaultdict
import nvtx
import numpy as np
import random
import torch
from torch.distributed import gather
from hirad.utils.inference_utils import regression_step, diffusion_step
from hirad.utils.patching import GridPatching2D
from hirad.inference import stochastic_sampler
from hirad.inference.rank_groups import RankGroup


def _sync_t() -> float:
    """Return wall-clock time after synchronizing all pending CUDA ops."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def gather_members(image_out: torch.Tensor, counts: list[int], rank: int, world_size: int,
                   group=None, dst: int = 0):
    """Gather every rank's ensemble members on rank 0, concatenated in rank order.

    rank, world_size and counts are within the process group `group` (None: all ranks), whose
    rank 0 is the global rank dst. counts[r] is the number of members on rank r. Ranks can hold
    different numbers of members (11 members on 4 GPUs: 3/3/3/2), but gather needs the same
    tensor size from every rank, and NCCL does not check it: a smaller tensor leaves rank 0
    waiting forever. So each rank pads to the largest count and rank 0 drops the padding; with
    an even split nothing is padded. Returns the members on rank 0 and None on the other ranks.
    """
    if image_out.shape[0] != counts[rank]:
        raise RuntimeError(
            f"Rank {rank} holds {image_out.shape[0]} members but the split assigns it {counts[rank]}"
        )
    n_max = max(counts)
    send = image_out
    if send.shape[0] < n_max:
        send = torch.cat([send, send.new_zeros((n_max - send.shape[0], *send.shape[1:]))])
    # gather copies raw memory, so every rank sends the same layout
    send = send.contiguous()
    gathered = [torch.zeros_like(send) for _ in range(world_size)] if rank == 0 else None
    gather(send, gather_list=gathered, dst=dst, group=group)
    if rank != 0:
        return None
    return torch.cat([g[:n] for g, n in zip(gathered, counts)])


class Generator():
    def __init__(self, 
                net_reg: torch.nn.Module, 
                net_res: torch.nn.Module,
                batch_size: int,
                ensemble_size: int,
                hr_mean_conditioning: bool, 
                n_out_channels: int, 
                inference_mode: str,
                dist: RankGroup,
                ):
        """dist: the GPUs generating a time step together; the ensemble is split over them."""

        self.net_reg = net_reg
        self.net_res = net_res
        self.batch_size = batch_size
        self.hr_mean_conditioning = hr_mean_conditioning
        self.n_out_channels = n_out_channels
        self.inference_mode = inference_mode
        self.ensemble_size = ensemble_size
        self.dist = dist
        if net_res is not None and hr_mean_conditioning and net_reg is None:
            raise ValueError(
                "hr_mean_conditioning needs the regression model: the diffusion model takes the "
                "regression mean as input"
            )
        self.get_rank_batches()
        self.patching = None
        self._timings: dict[str, float] = defaultdict(float)
        self._timing_counts: dict[str, int] = defaultdict(int)

    def get_rank_batches(self, seeds=None):
        if seeds is None:
            seeds = list(np.arange(self.ensemble_size))
        num_batches = (
            (len(seeds) - 1) // (self.batch_size * self.dist.world_size) + 1
        ) * self.dist.world_size
        all_batches = torch.as_tensor(seeds).tensor_split(num_batches)
        self.rank_batches = all_batches[self.dist.rank :: self.dist.world_size]
        # Members per rank; unequal when the ensemble size is not a multiple of the number of
        # ranks (11 members on 4 GPUs: 3/3/3/2), which the gather in generate() must handle.
        self.rank_member_counts = [
            sum(len(b) for b in all_batches[r :: self.dist.world_size])
            for r in range(self.dist.world_size)
        ]
        # Rank 0 gathers the members rank by rank, which is not the seed order when a rank has
        # more than one batch (21 members on 4 GPUs gather as seeds 0-2, 12-14, 3-5, 15-16, ...).
        # gathered[member_order] restores the order of `seeds`, so member i is the same sample
        # whatever the number of GPUs. None when the gathered order already is the seed order.
        offsets = np.cumsum([0] + [len(b) for b in all_batches])
        gathered_positions = [
            p
            for r in range(self.dist.world_size)
            for i in range(r, len(all_batches), self.dist.world_size)
            for p in range(offsets[i], offsets[i + 1])
        ]
        member_order = np.argsort(gathered_positions)
        self.member_order = (
            None if np.array_equal(member_order, np.arange(len(seeds))) else member_order
        )

    def initialize_sampler(self, sampler_type, **sampler_args):
        if sampler_type == "stochastic":
            self.sampler = partial(stochastic_sampler, patching=self.patching, **sampler_args)
        else:
            raise ValueError(f"Unknown sampling method {sampler_type}")

    def get_timings(self) -> dict[str, tuple[float, int]]:
        """Return accumulated timing stats: {key: (total_seconds, call_count)}."""
        return {k: (self._timings[k], self._timing_counts[k]) for k in self._timings}

    def initialize_patching(self, img_shape, patch_shape, boundary_pix, overlap_pix):
        self.patching = GridPatching2D(
            img_shape=img_shape,
            patch_shape=patch_shape,
            boundary_pix=boundary_pix,
            overlap_pix=overlap_pix,
        )

    def generate(self, image_lr, static_channels=None, date_embedding=None, lead_time_label=None, prev_hr=None, randomize=False, random_seed=None, use_apex_gn=False, skip_timing=False):
        with nvtx.annotate("generate_fn", color="green"):
            # (1, C, H, W)
            img_shape = image_lr.shape[-2:]

            _step_timings: dict = {} if not skip_timing else None
            _t = _sync_t if not skip_timing else (lambda: 0.0)

            image_reg = None  # stays None without a regression model (diffusion mode, no conditioning)
            if self.net_reg:
                with nvtx.annotate("regression_model", color="yellow"):
                    _t0 = _t()
                    image_reg = regression_step(
                        net=self.net_reg,
                        img_lr=image_lr,
                        latents_shape=(
                            self.batch_size,
                            self.n_out_channels,
                            img_shape[0],
                            img_shape[1],
                        ), # (batch_size, C, H, W)
                        lead_time_label=lead_time_label,
                        static_channels=static_channels,
                        date_embedding=date_embedding,
                        use_apex_gn=use_apex_gn,
                        _timings=_step_timings,
                    )
                    if not skip_timing:
                        self._timings["regression"] += _t() - _t0
                        self._timing_counts["regression"] += 1
            if self.net_res:
                if self.hr_mean_conditioning:
                    mean_hr = image_reg[0:1]
                else:
                    mean_hr = None
                if randomize:
                    # Set random seed for numpy
                    if random_seed is not None:
                        np.random.seed((random_seed) % (1 << 31))
                    seeds = np.random.randint(0, 1<<31, size=self.ensemble_size)
                    self.get_rank_batches(seeds=seeds)
                with nvtx.annotate("diffusion model", color="purple"):
                    _t0 = _t()
                    image_res = diffusion_step(
                        net=self.net_res,
                        sampler_fn=self.sampler,
                        img_shape=img_shape,
                        img_out_channels=self.n_out_channels,
                        rank_batches=self.rank_batches,
                        img_lr=image_lr.expand(
                            self.batch_size, -1, -1, -1
                        ).to(memory_format=torch.channels_last),
                        # the progress bar: one per job, not per group
                        rank=self.dist.global_rank,
                        device=image_lr.device,
                        mean_hr=mean_hr,
                        # Match the ensemble batch of img_lr; the patched lead-time embedding
                        # indexing expects one label per batch element (regression stays batch-1).
                        lead_time_label=lead_time_label.expand(
                            self.batch_size, *lead_time_label.shape[1:]
                        ) if lead_time_label is not None else None,
                        static_channels=static_channels,
                        date_embedding=date_embedding,
                        prev_hr=prev_hr,
                        use_apex_gn=use_apex_gn,
                        _timings=_step_timings,
                    )
                    if not skip_timing:
                        self._timings["diffusion"] += _t() - _t0
                        self._timing_counts["diffusion"] += 1

            if not skip_timing and _step_timings:
                for k, v in _step_timings.items():
                    self._timings[k] += v
                    self._timing_counts[k] += 1
            if self.inference_mode == "regression":
                image_out = image_reg[0:1,::]
            elif self.inference_mode == "diffusion":
                image_out = image_res
            else:
                image_out = image_reg[0:1,::] + image_res

            # image_out is this rank's LOCAL ensemble (its own members, shape (E_local, C, H, W)).
            # It is returned as a third value for autoregressive rollout history: members are split
            # across ranks with a split that is stable across steps, so each rank can carry its own
            # members' predictions forward without any gather/broadcast (see generate.py rollout).
            # The history is the full prediction, which is what the model was trained with, also in
            # diffusion mode, where the output is the residual alone.
            if self.inference_mode == "diffusion" and image_reg is not None:
                image_out_local = image_reg[0:1,::] + image_res
            else:
                image_out_local = image_out
            # Regression mean returned alongside the ensemble (written as the regression
            # prediction); None when no regression model ran.
            reg_out = image_reg[0:1,::] if image_reg is not None else None

            # Gather tensors on rank 0 (full ensemble, for writing output only).
            if self.dist.world_size > 1:
                # The regression output is one field on every rank; otherwise each rank holds its
                # own members (rank_member_counts).
                counts = (
                    [image_out.shape[0]] * self.dist.world_size
                    if self.inference_mode == "regression" else self.rank_member_counts
                )
                _t0 = _t()
                torch.distributed.barrier(group=self.dist.group)
                gathered = gather_members(
                    image_out, counts, self.dist.rank, self.dist.world_size,
                    group=self.dist.group, dst=self.dist.dst,
                )
                if not skip_timing:
                    self._timings["gather"] += _t() - _t0
                    self._timing_counts["gather"] += 1

                if self.dist.rank == 0:
                    if self.inference_mode != "regression":
                        if self.member_order is not None:
                            gathered = gathered[
                                torch.as_tensor(self.member_order, device=gathered.device)
                            ]
                        return gathered, reg_out, image_out_local
                    return gathered[0:1,::], None, image_out_local
                else:
                    return None, None, image_out_local
            else:
                if self.inference_mode != "regression":
                    return image_out, reg_out, image_out_local
                return image_out, None, image_out_local
