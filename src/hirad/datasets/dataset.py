# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Iterable, List, Tuple, Union
import copy
import torch

from hirad.utils.console import PythonLogger
from hirad.utils.function_utils import InfiniteSampler
from hirad.distributed import DistributedManager

from .anemoi_dataset import ANEMOI_ERA5_COSMO, ANEMOI_ERA5_REAL
from .anemoi_forecast_dataset import ANEMOI_IFS_REAL
from .base import DownscalingDataset

logger = PythonLogger(__name__)


# this maps all known dataset types to the corresponding init function
known_datasets = {
    "anemoi_era5_cosmo": ANEMOI_ERA5_COSMO,
    "anemoi_era5_real": ANEMOI_ERA5_REAL,
    "anemoi_ifs_real": ANEMOI_IFS_REAL,
}


def init_train_valid_datasets_from_config(
    dataset_cfg: dict,
    dataloader_cfg: Union[dict, None] = None,
    batch_size: int = 1,
    seed: int = 0,
    train_test_split: bool = True,
    sampler_start_idx: int = 0,
    validation_batches: int = 1,
) -> Tuple[
    DownscalingDataset,
    Iterable,
    Union[DownscalingDataset, None],
    Union[torch.utils.data.DataLoader, None],
]:
    """
    A wrapper function for managing the train-test split for the CWB dataset.

    Parameters:
    - dataset_cfg (dict): Configuration for the dataset.
    - dataloader_cfg (dict, optional): Configuration for the dataloader. Defaults to None.
    - batch_size (int): The number of samples in each batch of data. Defaults to 1.
    - seed (int): The random seed for dataset shuffling. Defaults to 0.
    - train_test_split (bool): A flag to determine whether to create a validation dataset. Defaults to True.
    - sampler_start_idx (int): The initial index of the sampler to use for resuming training. Defaults to 0.
    - validation_batches (int): Number of validation batches per rank (see ``init_validation_loader``).

    Returns:
    - Tuple[base.DownscalingDataset, Iterable, Optional[base.DownscalingDataset], Optional[DataLoader]]: A tuple containing the training dataset and iterator, and optionally the validation dataset and loader if train_test_split is True.
    """

    config = copy.deepcopy(dataset_cfg)
    config.pop("validation", None)
    config.pop("validation_start_date", None)
    config.pop("validation_end_date", None)
    (dataset, dataset_iter) = init_dataset_from_config(
        config, dataloader_cfg, batch_size=batch_size, seed=seed, sampler_start_idx=sampler_start_idx,
    )
    if train_test_split:
        valid_dataset_cfg = copy.deepcopy(dataset_cfg)
        del valid_dataset_cfg['validation']
        if "validation_start_date" not in valid_dataset_cfg or "validation_end_date" not in valid_dataset_cfg:
            raise ValueError("validation_start_date and validation_en_date must be specified in anemoi dataset_cfg when validation is set to True")
        valid_dataset_cfg["start_date"] = valid_dataset_cfg["validation_start_date"]
        valid_dataset_cfg["end_date"] = valid_dataset_cfg["validation_end_date"]
        del valid_dataset_cfg['validation_start_date']
        del valid_dataset_cfg['validation_end_date']
        # The train-range exclude-window must not touch the validation set: the validation year
        # is deliberately drawn from the held-out block, so applying the exclusion would empty it.
        valid_dataset_cfg.pop('exclude_start_date', None)
        valid_dataset_cfg.pop('exclude_end_date', None)

        valid_dataset = _build_dataset(valid_dataset_cfg)
        valid_loader = init_validation_loader(
            valid_dataset, dataloader_cfg, batch_size=batch_size, n_batches=validation_batches
        )
    else:
        valid_dataset = valid_loader = None

    return dataset, dataset_iter, valid_dataset, valid_loader


def evenly_spaced_indices(n_total: int, n_samples: int) -> List[int]:
    """``n_samples`` indices spread evenly over ``range(n_total)``, starting at 0. Indices repeat
    when ``n_samples > n_total``."""
    return [(i * n_total) // n_samples for i in range(n_samples)]


def init_validation_loader(
    dataset: DownscalingDataset,
    dataloader_cfg: Union[dict, None] = None,
    batch_size: int = 1,
    n_batches: int = 1,
) -> torch.utils.data.DataLoader:
    """A loader over the same validation samples every time it is iterated.

    The samples are ``n_batches * batch_size * world_size`` indices spread evenly over the
    validation period. Rank r takes every world_size-th of them, starting at the r-th, so each
    rank covers the whole period with ``n_batches`` batches.
    """
    dist = DistributedManager()
    n_samples = n_batches * batch_size * dist.world_size
    if n_samples > len(dataset):
        logger.warning(
            f"{n_samples} validation samples requested from {len(dataset)}: some are used twice"
        )
    indices = evenly_spaced_indices(len(dataset), n_samples)[dist.rank::dist.world_size]
    dataloader_cfg = dict(dataloader_cfg or {})
    return torch.utils.data.DataLoader(
        dataset=dataset,
        sampler=indices,
        batch_size=batch_size,
        persistent_workers=dataloader_cfg.get("num_workers", 0) > 0,
        **dataloader_cfg,
    )


def _build_dataset(dataset_cfg: dict) -> DownscalingDataset:
    dataset_cfg = copy.deepcopy(dataset_cfg)
    dataset_type = dataset_cfg.get("type")
    if dataset_type not in known_datasets:
        raise ValueError(
            f"Unknown dataset type {dataset_type!r}; set dataset.type to one of {sorted(known_datasets)}"
        )
    return known_datasets[dataset_type](**dataset_cfg)


def init_dataset_from_config(
    dataset_cfg: dict,
    dataloader_cfg: Union[dict, None] = None,
    batch_size: int = 1,
    seed: int = 0,
    sampler_start_idx: int = 0,
    pop_type: bool = True,
) -> Tuple[DownscalingDataset, Iterable]:

    dataset_obj = _build_dataset(dataset_cfg)
    if dataloader_cfg is None:
        dataloader_cfg = {}

    dist = DistributedManager()
    dataset_sampler = InfiniteSampler(
        dataset=dataset_obj, rank=dist.rank, num_replicas=dist.world_size, seed=seed, start_idx=sampler_start_idx,
    )

    dataset_iterator = iter(
        torch.utils.data.DataLoader(
            dataset=dataset_obj,
            sampler=dataset_sampler,
            batch_size=batch_size,
            worker_init_fn=None,
            **dataloader_cfg,
        )
    )

    return (dataset_obj, dataset_iterator)


def get_dataset_and_sampler_inference(dataset_cfg, times, has_lead_time=False):
    """
    Get a dataset and sampler for generation.
    """
    (dataset, _) = init_dataset_from_config(dataset_cfg, batch_size=1)
    # if has_lead_time:
    #     plot_times = times
    # else:
    #     plot_times = [
    #         datetime.datetime.strptime(time, "%Y-%m-%dT%H:%M:%S")
    #         for time in times
    #     ]
    # A requested valid time can match more than one dataset item (e.g. a
    # forecast dataset with overlapping (base_date, step) pairs sharing a
    # valid time), so gather every match rather than just the first.
    all_times = dataset.time()
    time_indices = []
    for t in times:
        matches = [i for i, time in enumerate(all_times) if time == t]
        if not matches:
            raise ValueError(f"Requested time {t} not found in dataset")
        time_indices.extend(matches)
    sampler = time_indices

    return dataset, sampler
