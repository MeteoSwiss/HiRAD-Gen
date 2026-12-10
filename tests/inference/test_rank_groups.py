from datetime import timedelta

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from hirad.inference.rank_groups import (
    RankGroup,
    gpus_per_time_step,
    make_rank_group,
    split_units,
    time_step_units,
)


class TestTimeStepUnits:
    def test_single_time_steps(self):
        assert time_step_units(["20250301-0100", "20250301-0200", "20250301-0300"]) == [[0], [1], [2]]

    def test_whole_forecast_runs(self):
        """Runs 00 and 12 UTC overlap: the 13 and 14 UTC valid times belong to both."""
        times = ["20250301-0100", "20250301-0200", "20250301-1300", "20250301-1300", "20250301-1400", "20250301-1400"]
        base = ["20250301-0000", "20250301-0000", "20250301-0000", "20250301-1200", "20250301-0000", "20250301-1200"]
        assert time_step_units(times, base, whole_runs=True) == [[0, 1, 2, 4], [3, 5]]

    def test_whole_reanalysis_days(self):
        times = ["20250301-2200", "20250301-2300", "20250302-0000", "20250302-0100"]
        assert time_step_units(times, whole_runs=True) == [[0, 1], [2, 3]]


class TestSplitUnits:
    @pytest.mark.parametrize(
        "n_units, n_groups, blocks",
        [
            (24, 4, [list(range(g * 6, g * 6 + 6)) for g in range(4)]),
            (6, 4, [[0, 1], [2], [3, 4], [5]]),
            (2, 4, [[0], [], [1], []]),   # fewer time steps than groups: the first is never empty
            (5, 1, [[0, 1, 2, 3, 4]]),
        ],
    )
    def test_single_time_steps(self, n_units, n_groups, blocks):
        assert split_units([[p] for p in range(n_units)], n_groups) == blocks

    def test_whole_runs_stay_together(self):
        assert split_units([[0, 1, 2, 4], [3, 5]], 2) == [[0, 1, 2, 4], [3, 5]]

    @pytest.mark.parametrize("n_units, n_groups", [(25, 4), (7, 16), (720, 4), (100, 3)])
    def test_balanced_and_complete(self, n_units, n_groups):
        blocks = split_units([[p] for p in range(n_units)], n_groups)
        assert sorted(p for block in blocks for p in block) == list(range(n_units))
        assert max(len(block) for block in blocks) == -(-n_units // n_groups)


class TestGpusPerTimeStep:
    @pytest.mark.parametrize(
        "n_gpus, members, n_steps, gpus",
        [
            (4, 4, 24, 1),    # enough time steps: one GPU each
            (4, 16, 720, 1),
            (4, 5, 24, 1),
            (4, 1, 24, 1),
            (4, 16, 6, 2),    # 6 time steps: P=1 would have a group with 2 of them
            (4, 4, 1, 4),     # one time step: the ensemble over all GPUs
            (16, 4, 24, 2),   # P=2 and P=4 estimate the same; the smaller wins
            (1, 16, 24, 1),
        ],
    )
    def test_auto(self, n_gpus, members, n_steps, gpus):
        units = [[p] for p in range(n_steps)]
        assert gpus_per_time_step(n_gpus, members, units) == gpus

    def test_whole_runs(self):
        """2 runs on 4 GPUs: one group per run, the ensemble over 2 GPUs."""
        units = [list(range(0, 24)), list(range(24, 48))]
        assert gpus_per_time_step(4, 4, units) == 2

    def test_setting(self):
        assert gpus_per_time_step(4, 4, [[0]], "2") == 2
        assert gpus_per_time_step(4, 4, [[0]], 4) == 4

    @pytest.mark.parametrize("setting", [3, 0, "8"])
    def test_setting_must_divide_the_gpus(self, setting):
        with pytest.raises(ValueError, match="must divide the number of GPUs"):
            gpus_per_time_step(4, 4, [[0]], setting)


def test_single_gpu_group():
    assert make_rank_group(0, 1, 1) == (0, RankGroup(), None)


def _rank_group_worker(rank, world_size, init_file):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        index, group, wait_group = make_rank_group(rank, world_size, 2)
        assert (index, group.rank, group.world_size, group.dst) == (rank // 2, rank % 2, 2, rank // 2 * 2)
        assert group.global_rank == rank
        assert dist.get_process_group_ranks(group.group) == [2 * index, 2 * index + 1]
        dist.barrier(group=wait_group)
    finally:
        dist.destroy_process_group()


def test_groups_of_two(tmp_path):
    mp.spawn(_rank_group_worker, args=(4, str(tmp_path / "pg")), nprocs=4, join=True)
