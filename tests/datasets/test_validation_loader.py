from unittest.mock import MagicMock, patch

import pytest
import torch

from hirad.datasets import dataset as dataset_module
from hirad.datasets.dataset import evenly_spaced_indices, init_validation_loader


class _Indexed(torch.utils.data.Dataset):
    """Each sample is its own index."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.tensor(i)


def _loader(n_total, rank=0, world_size=1, batch_size=2, n_batches=3, num_workers=0):
    dist = MagicMock(rank=rank, world_size=world_size)
    with patch.object(dataset_module, "DistributedManager", return_value=dist):
        return init_validation_loader(
            _Indexed(n_total), {"num_workers": num_workers}, batch_size=batch_size, n_batches=n_batches
        )


def _samples(loader):
    return torch.cat(list(loader)).tolist()


class TestEvenlySpacedIndices:
    def test_spread_over_the_period(self):
        assert evenly_spaced_indices(8760, 4) == [0, 2190, 4380, 6570]

    def test_more_samples_than_the_period_repeat(self):
        assert evenly_spaced_indices(3, 6) == [0, 0, 1, 1, 2, 2]


class TestValidationLoader:
    def test_ranks_split_the_evenly_spaced_samples(self):
        """24 samples over 8760 hours: one every 365 h; rank r takes every 4th, so each rank
        covers the whole period with n_batches batches."""
        per_rank = [_samples(_loader(8760, r, world_size=4)) for r in range(4)]
        assert per_rank[1] == [365, 1825, 3285, 4745, 6205, 7665]
        assert all(len(_loader(8760, r, world_size=4)) == 3 for r in range(4))
        assert sorted(sum(per_rank, [])) == evenly_spaced_indices(8760, 24)

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_same_samples_every_pass(self, num_workers):
        loader = _loader(100, num_workers=num_workers)
        assert _samples(loader) == _samples(loader) == evenly_spaced_indices(100, 6)
