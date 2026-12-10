"""Split generation over the GPUs by time step and by ensemble member.

The GPUs form groups of P (generation.perf.gpus_per_time). Each group generates its own block of
time steps: it splits the ensemble over its P GPUs (Generator.get_rank_batches) and gathers it on
its first GPU, which writes the output. With P = all GPUs, every time step runs on all of them.
"""
import math
from dataclasses import dataclass
from datetime import timedelta

import torch

from hirad.utils.inference_utils import forecast_run_key_and_step


@dataclass(frozen=True)
class RankGroup:
    """This rank's group: its rank and size within the group, the process group of the group's
    collectives (None: all ranks) and the global rank of the group's first GPU, which gathers
    the ensemble and writes the output."""

    rank: int = 0
    world_size: int = 1
    group: object = None
    dst: int = 0

    @property
    def global_rank(self) -> int:
        return self.dst + self.rank


def time_step_units(sample_times, sample_base_times=None, whole_runs=False):
    """Positions in the generation order that one group generates together: every time step on
    its own, or with whole_runs every forecast run (every day of reanalysis data). The running tp
    total (accumulate_tp) needs whole runs, as a group starts each run's total from zero.

    sample_times / sample_base_times: the valid / base time of each time step in the generation
    order. The units keep that order.
    """
    positions = range(len(sample_times))
    if not whole_runs:
        return [[p] for p in positions]
    runs = {}
    for p in positions:
        base_time = sample_base_times[p] if sample_base_times is not None else None
        runs.setdefault(forecast_run_key_and_step(sample_times[p], base_time)[0], []).append(p)
    return list(runs.values())


def split_units(units, n_groups):
    """Deal the units out in order into n_groups blocks of about equal numbers of time steps,
    each block in generation order. With fewer units than groups some blocks are empty, never
    the first (its GPU logs the timing)."""
    total = sum(len(unit) for unit in units)
    blocks = [[] for _ in range(n_groups)]
    done = 0
    for unit in units:
        # the block where the unit starts; integer arithmetic, so the split is exact
        blocks[done * n_groups // total].extend(unit)
        done += len(unit)
    return [sorted(block) for block in blocks]


def gpus_per_time_step(n_gpus, members, units, setting="auto"):
    """GPUs per time step, a divisor of n_gpus.

    setting: a number, or "auto" for the one with the least estimated generation time, the busiest
    group's time steps times the members per GPU, and of equal estimates the smallest, as every
    GPU of a group also runs the regression network for each of the group's time steps. The time
    per network call grows linearly with the members in it (one member already fills a GPU), so
    the estimate counts members. members: the members a time step generates (1 for regression).
    """
    if setting != "auto":
        gpus = int(setting)
        if gpus < 1 or n_gpus % gpus:
            raise ValueError(
                f"generation.perf.gpus_per_time={setting} must divide the number of GPUs ({n_gpus})"
            )
        return gpus

    def estimate(gpus):
        busiest = max(len(block) for block in split_units(units, n_gpus // gpus))
        return busiest * math.ceil(members / gpus)

    return min((g for g in range(1, n_gpus + 1) if n_gpus % g == 0), key=lambda g: (estimate(g), g))


def make_rank_group(rank, n_gpus, gpus_per_time):
    """This rank's group index and RankGroup; group g is the GPUs [g P, (g + 1) P). With more
    than one group, it also returns a CPU process group to wait for all groups at the end (None
    with one group): the groups finish at different times, and the final NCCL barrier would time
    out after 10 minutes. Every rank must call this, as every rank creates every process group."""
    gpus = gpus_per_time
    index, rank_in_group = divmod(rank, gpus)
    group, wait_group = None, None
    if gpus < n_gpus:
        if gpus > 1:
            groups = [
                torch.distributed.new_group(list(range(g * gpus, (g + 1) * gpus)))
                for g in range(n_gpus // gpus)
            ]
            group = groups[index]
        wait_group = torch.distributed.new_group(backend="gloo", timeout=timedelta(days=7))
    return index, RankGroup(rank=rank_in_group, world_size=gpus, group=group, dst=index * gpus), wait_group
