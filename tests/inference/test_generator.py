from datetime import timedelta
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import hirad.inference.generator as generator_module
from hirad.inference.generator import Generator, gather_members
from hirad.inference.rank_groups import RankGroup


def _generator(ensemble_size, batch_size, rank, world_size):
    return Generator(
        net_reg=None,
        net_res=None,
        batch_size=batch_size,
        ensemble_size=ensemble_size,
        hr_mean_conditioning=False,
        n_out_channels=4,
        inference_mode="all",
        dist=RankGroup(rank=rank, world_size=world_size),
    )


class TestRankBatches:
    @pytest.mark.parametrize(
        "ensemble_size, batch_size, world_size, counts",
        [
            (8, 4, 4, [2, 2, 2, 2]),
            (11, 4, 4, [3, 3, 3, 2]),
            (21, 4, 4, [6, 5, 5, 5]),
            (2, 4, 4, [1, 1, 0, 0]),
            (11, 4, 1, [11]),
        ],
    )
    def test_member_counts_match_split(self, ensemble_size, batch_size, world_size, counts):
        seen = []
        for rank in range(world_size):
            gen = _generator(ensemble_size, batch_size, rank, world_size)
            assert gen.rank_member_counts == counts
            members = [int(s) for b in gen.rank_batches for s in b]
            assert len(members) == counts[rank]
            assert all(len(b) <= batch_size for b in gen.rank_batches)
            seen += members
        # every member is generated exactly once
        assert sorted(seen) == list(range(ensemble_size))

    @pytest.mark.parametrize(
        "ensemble_size, batch_size, world_size, reordered",
        [
            (8, 4, 4, False),    # one batch per rank: gathered order is the seed order
            (11, 4, 4, False),
            (21, 4, 4, True),    # two batches per rank: 0-2, 12-14, 3-5, ...
            (32, 4, 4, True),
            (2, 4, 4, False),
            (11, 4, 1, False),   # single GPU: no gather
        ],
    )
    def test_member_order_restores_seed_order(self, ensemble_size, batch_size, world_size, reordered):
        seeds = [int(s) for s in torch.randperm(1000)[:ensemble_size]]  # as with randomize=True
        gens = [_generator(ensemble_size, batch_size, r, world_size) for r in range(world_size)]
        for g in gens:
            g.get_rank_batches(seeds=seeds)
        gathered = torch.tensor([int(s) for g in gens for b in g.rank_batches for s in b])  # rank by rank
        order = gens[0].member_order
        assert (order is not None) == reordered
        restored = gathered if order is None else gathered[torch.as_tensor(order)]
        assert restored.tolist() == seeds


def _gather_worker(rank, world_size, init_file, cases):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        for counts in cases:
            # row value = global member index, so rank 0 can check order and that padding is dropped
            start = sum(counts[:rank])
            local = torch.arange(start, start + counts[rank], dtype=torch.float64)
            local = local[:, None, None, None].expand(-1, 2, 3, 5).clone()
            out = gather_members(local, counts, rank, world_size)
            if rank == 0:
                expected = torch.arange(sum(counts), dtype=torch.float64)[:, None, None, None]
                assert torch.equal(out, expected.expand(-1, 2, 3, 5)), (counts, out[:, 0, 0, 0])
            else:
                assert out is None
    finally:
        dist.destroy_process_group()


def _group_gather_worker(rank, world_size, init_file):
    """Groups of 2 (ranks 0-1 and 2-3), each gathering its own members on its first rank."""
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        index, rank_in_group = divmod(rank, 2)
        counts = [3, 2]
        local = torch.full((counts[rank_in_group], 1, 1, 1), float(rank))
        out = gather_members(local, counts, rank_in_group, 2, group=groups[index], dst=2 * index)
        if rank_in_group == 0:
            expected = [float(rank)] * 3 + [float(rank + 1)] * 2
            assert out[:, 0, 0, 0].tolist() == expected, (rank, out[:, 0, 0, 0])
        else:
            assert out is None
    finally:
        dist.destroy_process_group()


class TestGatherMembers:
    def test_unequal_member_counts(self, tmp_path):
        """4 processes gather 3/3/3/2, 6/5/5/5, 1/1/0/0 and an even 2/2/2/2 split (gloo, CPU)."""
        cases = [[3, 3, 3, 2], [6, 5, 5, 5], [1, 1, 0, 0], [2, 2, 2, 2]]
        mp.spawn(_gather_worker, args=(4, str(tmp_path / "pg"), cases), nprocs=4, join=True)

    def test_gather_within_groups(self, tmp_path):
        mp.spawn(_group_gather_worker, args=(4, str(tmp_path / "pg")), nprocs=4, join=True)

    def test_count_mismatch_raises(self):
        with pytest.raises(RuntimeError, match="holds 2 members but the split assigns it 3"):
            gather_members(torch.zeros(2, 1, 1, 1), [3, 3], rank=0, world_size=2)


class TestInferenceModes:
    """generate() per inference mode, with the regression and diffusion steps stubbed out:
    regression mean = 10, diffusion residual = 1 (3 members)."""

    REG = torch.full((1, 4, 8, 8), 10.0)
    RES = torch.full((3, 4, 8, 8), 1.0)

    def _generate(self, monkeypatch, mode, net_reg, hr_mean_conditioning):
        calls = {"regression": 0}

        def regression_step(**kwargs):
            calls["regression"] += 1
            return self.REG.clone()

        def diffusion_step(**kwargs):
            calls["mean_hr"] = kwargs["mean_hr"]
            return self.RES.clone()

        monkeypatch.setattr(generator_module, "regression_step", regression_step)
        monkeypatch.setattr(generator_module, "diffusion_step", diffusion_step)
        gen = Generator(
            net_reg=net_reg, net_res=MagicMock(), batch_size=4, ensemble_size=3,
            hr_mean_conditioning=hr_mean_conditioning, n_out_channels=4, inference_mode=mode,
            dist=RankGroup(),
        )
        gen.sampler = MagicMock()
        out, reg, history = gen.generate(torch.zeros(1, 3, 8, 8), skip_timing=True)
        calls["history"] = history
        return out, reg, calls

    def test_diffusion_mode_with_mean_conditioning(self, monkeypatch):
        """The regression runs as conditioning; the output is the residual alone, but the rollout
        history is the full prediction (what the model was trained with)."""
        out, reg, calls = self._generate(monkeypatch, "diffusion", MagicMock(), True)
        assert calls["regression"] == 1
        assert torch.equal(calls["mean_hr"], self.REG)
        assert torch.equal(out, self.RES)
        assert torch.equal(reg, self.REG)
        assert torch.equal(calls["history"], self.REG + self.RES)

    def test_diffusion_mode_without_regression(self, monkeypatch):
        out, reg, calls = self._generate(monkeypatch, "diffusion", None, False)
        assert calls["regression"] == 0 and calls["mean_hr"] is None
        assert torch.equal(out, self.RES)
        assert reg is None

    def test_all_mode_adds_regression_mean(self, monkeypatch):
        out, reg, calls = self._generate(monkeypatch, "all", MagicMock(), True)
        assert torch.equal(out, self.REG + self.RES)
        assert torch.equal(reg, self.REG)
        assert torch.equal(calls["history"], self.REG + self.RES)

    def test_mean_conditioning_without_regression_model_raises(self):
        with pytest.raises(ValueError, match="hr_mean_conditioning needs the regression model"):
            Generator(
                net_reg=None, net_res=MagicMock(), batch_size=4, ensemble_size=3,
                hr_mean_conditioning=True, n_out_channels=4, inference_mode="diffusion",
                dist=RankGroup(),
            )
