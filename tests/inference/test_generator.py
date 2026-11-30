from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hirad.inference.generator import Generator, gather_members


def _generator(ensemble_size, batch_size, rank, world_size):
    return Generator(
        net_reg=None,
        net_res=None,
        batch_size=batch_size,
        ensemble_size=ensemble_size,
        hr_mean_conditioning=False,
        n_out_channels=4,
        inference_mode="all",
        dist=SimpleNamespace(rank=rank, world_size=world_size),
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


class TestGatherMembers:
    def test_unequal_member_counts(self, tmp_path):
        """4 processes gather 3/3/3/2, 6/5/5/5, 1/1/0/0 and an even 2/2/2/2 split (gloo, CPU)."""
        cases = [[3, 3, 3, 2], [6, 5, 5, 5], [1, 1, 0, 0], [2, 2, 2, 2]]
        mp.spawn(_gather_worker, args=(4, str(tmp_path / "pg"), cases), nprocs=4, join=True)

    def test_count_mismatch_raises(self):
        with pytest.raises(RuntimeError, match="holds 2 members but the split assigns it 3"):
            gather_members(torch.zeros(2, 1, 1, 1), [3, 3], rank=0, world_size=2)
