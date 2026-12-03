from .base import DownscalingDataset, ChannelMetadata

from anemoi.datasets import open_dataset
import datetime
import os
import numpy as np
from pandas import to_datetime, to_timedelta
import torch
from typing import List, Tuple
import yaml
import torch.nn.functional as F
import time
from pathlib import Path
# import zarr

from .constants import REAL_TO_ERA_CHANNEL_MAP, REAL_TO_ERA_CHANNEL_MAP_6H
from hirad.utils.console import PythonLogger
from hirad.utils.dataset_utils import GridData, regrid_icon_to_rotlatlon


logger = PythonLogger(__name__)

# Margin to use for ERA dataset (to avoid nans from interpolation at boundary)
INPUT_MARGIN_DEGREES = 0.5

# real<->era channel name maps keyed by the input time step in whole hours. They differ
# only in the precip variable, which the real target stores accumulated over one input
# step (TOT_PREC_1H for hourly input, TOT_PREC_6H for 6-hourly input).
REAL_TO_ERA_CHANNEL_MAP_BY_FREQUENCY_HOURS = {
    1: REAL_TO_ERA_CHANNEL_MAP,
    6: REAL_TO_ERA_CHANNEL_MAP_6H,
}


def _per_channel(stat, x):
    """Per-channel stats of shape (C,) shaped to broadcast over x of shape (B, C, ...)."""
    return stat[(None,) + (...,) + (None,) * (x.ndim - 2)]


def _cast_like(values, like):
    """``values`` in the dtype of ``like``, as if stored into it."""
    if isinstance(like, torch.Tensor):
        return values.to(like.dtype)
    return np.asarray(values, dtype=like.dtype)


def _normalize(x, mean, std, transforms):
    """(x - mean) / std per channel, transforming the channels in ``transforms`` first.

    The transformed channels are computed from ``x`` into the result, so ``x`` is left unchanged;
    the transformed values are cast to x's dtype as if stored into x, which keeps the result the
    same as transforming x in place and then normalizing.
    """
    mean, std = _per_channel(mean, x), _per_channel(std, x)
    y = (x - mean) / std
    for channel_idx, transform in transforms.items():
        transformed = _cast_like(transform(x[:, channel_idx, ::]), x)
        y[:, channel_idx, ::] = (transformed - mean[:, channel_idx, ::]) / std[:, channel_idx, ::]
    return y


def _denormalize(x, mean, std, inverse_transforms):
    """x * std + mean per channel, then the inverse transforms, into a new array."""
    y = x * _per_channel(std, x) + _per_channel(mean, x)
    for channel_idx, inverse_transform in inverse_transforms.items():
        y[:, channel_idx, ::] = inverse_transform(y[:, channel_idx, ::])
    return y


class AnemoiDataset(DownscalingDataset):
    # Names accepted for the "input dataset" segment of `type` (e.g. "anemoi_era5_cosmo").
    # Overridden by subclasses backed by a different input source (e.g. AnemoiForecastDataset's "ifs").
    VALID_INPUT_DATASETS = {'era5'}

    def __init__(self,
                type: str,
                input_anemoi_dataset_path: str,
                target_anemoi_dataset_path: str,
                input_stats_anemoi_dataset_path: str = None,
                target_stats_anemoi_dataset_path: str = None,
                start_date: datetime.datetime = None,
                end_date: datetime.datetime = None,
                input_channel_names: List[str] = [], 
                output_channel_names: List[str] = [], 
                static_channel_names: List[str] = [], 
                transform_channels: List[str] = [],
                transform_input_means: dict = {},
                transform_input_stdevs: dict = {},
                transform_output_means: dict = {},
                transform_output_stdevs: dict = {},
                n_month_hour_channels: int = None,
                trim_edge: int = 0,
                target_missing_as_zeros: bool = False,
                input_frequency: str = None,
                exclude_start_date: datetime.datetime = None,
                exclude_end_date: datetime.datetime = None,
                provide_prev_target: bool = False,
                ):
        super().__init__()

        # When True, __getitem__ appends the previous timestep's target field and a 0/1
        # has-predecessor flag, used by temporally-conditioned models. The training/inference
        # loops detect it via self.provides_prev_target (see hirad.datasets.preprocessing.unpack_batch).
        self.provides_prev_target = provide_prev_target

        input_dataset = type.split('_')[-2]
        target_dataset = type.split('_')[-1]
        self.real_target = target_dataset == 'real'
        self.trim_edge = trim_edge
        # When True (used for generation), iteration is driven by the input dataset and
        # any date missing from the target dataset yields a zeros target tensor instead
        # of failing. See __getitem__ and the input->target index mapping built below.
        self.target_missing_as_zeros = target_missing_as_zeros

        if input_dataset not in self.VALID_INPUT_DATASETS:
            raise ValueError(f"Input dataset {input_dataset} not supported for {self.__class__.__name__}. Only {sorted(self.VALID_INPUT_DATASETS)} is supported.")
        if target_dataset != 'cosmo' and target_dataset !='real':
            raise ValueError(f"Target dataset {target_dataset} not supported for AnemoiDataset. Only 'cosmo' and 'real' are supported.")

        if self.real_target:
            # The real target stores precip accumulated over one input step, so the
            # real<->era channel name map depends on the input frequency (see
            # REAL_TO_ERA_CHANNEL_MAP_BY_FREQUENCY_HOURS). Select it accordingly.
            in_freq_hours = self._input_frequency_hours(input_anemoi_dataset_path, input_frequency)
            if in_freq_hours not in REAL_TO_ERA_CHANNEL_MAP_BY_FREQUENCY_HOURS:
                raise ValueError(
                    f"No real<->era channel name map defined for input frequency "
                    f"{in_freq_hours}h; add one to REAL_TO_ERA_CHANNEL_MAP_BY_FREQUENCY_HOURS."
                )
            era_to_real_map = {v: k for k, v in REAL_TO_ERA_CHANNEL_MAP_BY_FREQUENCY_HOURS[in_freq_hours].items()}
            # Map output channel names from era5 to real
            output_channel_names_real = [era_to_real_map[name] for name in output_channel_names]
            self.lat_lon_real = torch.load("/capstor/store/cscs/pasc/c38/real_grid_info/realch1-lat-lon", weights_only=False)
            self.regrid_indices_real = torch.from_numpy(np.load("/capstor/store/cscs/pasc/c38/real_grid_info/remap_indices.npy")).long()
            self.regrid_weights_real = torch.from_numpy(np.load("/capstor/store/cscs/pasc/c38/real_grid_info/remap_weights.npy"))
        # The target variables as named in the target store (the real store's precipitation
        # variable depends on the input frequency) and the transform descriptors, both recorded
        # in each checkpoint's data spec.
        self.target_channel_names = list(output_channel_names_real if self.real_target else output_channel_names)
        self.transform_channels = list(transform_channels)

        #TODO switch hanbdling paths to Path rather than pure strings
        self._n_month_hour_channels = n_month_hour_channels
        target_open_dataset_kwargs = {}
        if start_date is not None and end_date is not None:
            assert start_date < end_date, "start_date must be before end_date"
            if not self.target_missing_as_zeros:
                # When emitting zeros for missing target dates, the requested range may lie
                # partly or wholly outside the target dataset, so it is applied only to the
                # input dataset below; the target is opened over its full available range.
                target_open_dataset_kwargs['start'] = start_date
                target_open_dataset_kwargs['end'] = end_date
        if trim_edge > 0 and not self.real_target:
            target_open_dataset_kwargs['trim_edge'] = trim_edge
        self._output_dataset = open_dataset(target_anemoi_dataset_path, select=output_channel_names_real if self.real_target else output_channel_names, **target_open_dataset_kwargs)
        assert self._output_dataset.shape[1] == len(output_channel_names)

        # Load ERA dataset, trimming the area and limiting the dates to the target dataset
        start_date = self._output_dataset.metadata()['start_date'] if start_date is None else start_date
        end_date = self._output_dataset.metadata()['end_date'] if end_date is None else end_date
        latitudes = self.latitude()
        longitudes = self.longitude()
        min_lat = min(latitudes) - INPUT_MARGIN_DEGREES
        max_lat = max(latitudes) + INPUT_MARGIN_DEGREES
        min_lon = max(0, min(longitudes) - INPUT_MARGIN_DEGREES)
        max_lon = max(longitudes) + INPUT_MARGIN_DEGREES
        area=(max_lat, min_lon, min_lat, max_lon)
        
        # Optionally resample the input to a coarser frequency (e.g. '6h') so it can be
        # paired with an hourly target. A natively-lower-frequency input works without
        # this; it is only needed to subsample a finer input.
        input_open_dataset_kwargs = {}
        if input_frequency is not None:
            input_open_dataset_kwargs['frequency'] = input_frequency

        self._input_dataset = self._open_input_dataset(
            input_anemoi_dataset_path,
            input_channel_names,
            start_date,
            end_date,
            area,
            input_open_dataset_kwargs)
        # Channel count check only; order is guaranteed by select=input_channel_names
        # (base case), or must be handled explicitly by subclasses that can't use
        # `select` (e.g. AnemoiForecastDataset reorders via self._channel_indices,
        # since a store's native variable order isn't guaranteed to match).
        assert self._input_dataset.shape[1] == len(input_channel_names)

        self._align_input_output()

        # Optional single exclude-window carved out of [start_date, end_date], used for
        # non-contiguous training ranges (e.g. cross-validation folds that hold out a middle
        # block). Input timesteps whose valid time falls within [exclude_start_date,
        # exclude_end_date] are dropped from the sample index; the remaining samples keep their
        # original input-dataset positions via self._sample_indices. When no window is given,
        # this is the identity map, so iteration is unchanged for every other dataset/config.
        # Forecast (trajectory) input stores expose base_dates x steps rather than a single
        # `.dates` axis and drive iteration via self._pairs (see AnemoiForecastDataset), so this
        # analysis sample-index map and its exclude-window do not apply there.
        if hasattr(self._input_dataset, "dates"):
            self._sample_indices = list(range(len(self._input_dataset.dates)))
            if exclude_start_date is not None and exclude_end_date is not None:
                excl_start = to_datetime(exclude_start_date)
                excl_end = to_datetime(exclude_end_date)
                # A bare end date excludes the whole day, matching anemoi's inclusive `end` semantics.
                if excl_end == excl_end.normalize():
                    excl_end = excl_end + to_timedelta("1D") - to_timedelta("1s")
                dates = to_datetime(self._input_dataset.dates)
                self._sample_indices = [
                    i for i in self._sample_indices if not (excl_start <= dates[i] <= excl_end)
                ]
                logger.info(
                    f"Excluding [{excl_start} .. {excl_end}] from the training range: "
                    f"{len(self._input_dataset.dates) - len(self._sample_indices)} timesteps dropped, "
                    f"{len(self._sample_indices)} kept."
                )
        else:
            self._sample_indices = None
            if exclude_start_date is not None and exclude_end_date is not None:
                raise ValueError(
                    "exclude_start_date/exclude_end_date is not supported for forecast "
                    "(trajectory) datasets; split by init time via start_date/end_date instead."
                )

        # Load static info and channel names
        if static_channel_names:
            self._static_channels = [ChannelMetadata(name) if len(name.split('_'))==1 
                                            else ChannelMetadata(name.split('_')[0],name.split('_')[1])
                                            for name in static_channel_names]
            static_open_dataset_kwargs = {}
            if not self.real_target and trim_edge > 0:
                static_open_dataset_kwargs['trim_edge'] = trim_edge
            if self.target_missing_as_zeros:
                # The requested start_date may lie outside the target dataset; static
                # (time-invariant) channels are read from its first available time point.
                static_dataset = open_dataset(target_anemoi_dataset_path, select=static_channel_names, **static_open_dataset_kwargs)
            else:
                static_dataset = open_dataset(target_anemoi_dataset_path, select=static_channel_names, start=start_date, end=start_date, **static_open_dataset_kwargs)
            assert static_dataset.shape[1] == len(static_channel_names)
            # take first time point, and squeeze() to remove ensemble dimension
            static_data = static_dataset[0,:,:,:].squeeze()
            # Could also get these from stats, but one-time calculation is OK.
            self.static_mean = static_data.mean(axis=-1, keepdims=True)
            self.static_std = static_data.std(axis=-1, keepdims=True)
            target_shape = self.image_shape()
            self.static_data_normalized = (static_data - self.static_mean.reshape((self.static_mean.shape[0],1))) \
                                            / self.static_std.reshape((self.static_std.shape[0],1))
            self.static_data_normalized = torch.from_numpy(self.static_data_normalized)
            if self.real_target:
                # REAL target is stored on the ICON unstructured grid: regrid onto the rotated
                # lat-lon model grid, then trim the edge by slicing (an unstructured grid can't be
                # edge-trimmed at open the way a regular non-real grid is, above).
                self.static_data_normalized = regrid_icon_to_rotlatlon(self.static_data_normalized, self.regrid_indices_real, self.regrid_weights_real)
                if trim_edge > 0:
                    self.static_data_normalized = self.static_data_normalized[:, trim_edge:-trim_edge, trim_edge:-trim_edge]
            else:
                # Non-real target already lives on a regular grid (and was edge-trimmed at open):
                # reshape the flat spatial axis to (H, W) so static matches the target field,
                # mirroring Preprocessor.target_on_grid.
                self.static_data_normalized = self.static_data_normalized.reshape(
                    *self.static_data_normalized.shape[:-1], *target_shape)
        else:
            self.static_data_normalized = None
            self._static_channels = []

        # Load target channel names
        self._output_channels = [ChannelMetadata(name) if len(name.split('_'))==1 
                                        else ChannelMetadata(name.split('_')[0],name.split('_')[1])
                                        for name in output_channel_names]
        # Load era5 channel names
        self._input_channels = [ChannelMetadata(name) if len(name.split('_'))==1
                                    else ChannelMetadata(name.split('_')[0],name.split('_')[1])
                                    for name in input_channel_names]
        
        # Load stats for normalizing channels of input and output.
        # Optionally read the statistics from a different dataset than the one providing
        # the data. This is needed at inference when the data comes from a different
        # dataset than the one used for training: normalization must use the training
        # dataset's stats so the model sees inputs in the same normalized space it was
        # trained on. The stats dataset is opened with the same channel selection so the
        # returned statistics align with the (input/output) channel order.
        if target_stats_anemoi_dataset_path is not None:
            target_stats = open_dataset(
                target_stats_anemoi_dataset_path,
                select=output_channel_names_real if self.real_target else output_channel_names,
            ).statistics
        else:
            target_stats = self._output_dataset.statistics
        self.output_mean = target_stats['mean'][:]
        self.output_std = target_stats['stdev'][:]

        input_stats = self._input_statistics(input_stats_anemoi_dataset_path, input_channel_names)
        self.input_mean = input_stats['mean'][:]
        self.input_std = input_stats['stdev'][:]

        # assert len(transform_channels) == len(transform_input_means) ==\
        #     len(transform_input_stdevs) == len(transform_output_means) == \
        #         len(transform_output_stdevs)

        # FEATURE: load the mean and std values for transformed channels and update the normalization statistics
        self.input_transforms = {}
        self.input_inverse_transforms = {}
        self.output_transforms = {}
        self.output_inverse_transforms = {}
        for transform_descriptor in transform_channels:
            channel, transformation = transform_descriptor.split('-')
            input_channel_idx = input_channel_names.index(channel) if channel in input_channel_names else None
            output_channel_idx = output_channel_names.index(channel) if channel in output_channel_names else None
            if transformation.startswith('box_cox'):
                lmbda_str = transformation.split('_')[-1]
                lmbda = float(transformation.split('_')[-1])/(10**(len(lmbda_str)-1))
                print(f"Applying Box-Cox transformation with lambda={lmbda} to channel {channel} (input idx: {input_channel_idx} ({input_channel_names[input_channel_idx] if input_channel_idx else None}), output idx: {output_channel_idx} ({output_channel_names[output_channel_idx] if output_channel_idx else None}))")
                if input_channel_idx is not None:
                    self.input_transforms[input_channel_idx] = lambda x, lmbda=lmbda: self.box_cox_transform(x, lmbda)
                    self.input_inverse_transforms[input_channel_idx] = lambda x, lmbda=lmbda: self.box_cox_inverse_transform(x, lmbda)
                    self.input_mean[input_channel_idx] = transform_input_means[transform_descriptor]
                    self.input_std[input_channel_idx] = transform_input_stdevs[transform_descriptor]
                if output_channel_idx is not None:
                    self.output_transforms[output_channel_idx] = lambda x, lmbda=lmbda: self.box_cox_transform(x, lmbda)
                    self.output_inverse_transforms[output_channel_idx] = lambda x, lmbda=lmbda: self.box_cox_inverse_transform(x, lmbda)
                    self.output_mean[output_channel_idx] = transform_output_means[transform_descriptor]
                    self.output_std[output_channel_idx] = transform_output_stdevs[transform_descriptor]
            else:
                raise ValueError(f"Transformation: {transformation} for channel {channel} not implemented.")

        # Initialize the interpolator
        self.interpolator = GridData(
            self._input_dataset.longitudes,
            self._input_dataset.latitudes,
            self.longitude(),
            self.latitude())

    def _input_statistics(self, input_stats_anemoi_dataset_path, input_channel_names):
        """Per-channel input statistics (mean/stdev/...), in input_channel_names order."""
        if input_stats_anemoi_dataset_path is not None:
            return open_dataset(input_stats_anemoi_dataset_path, select=input_channel_names).statistics
        return self._fallback_input_statistics(input_channel_names)

    def _fallback_input_statistics(self, input_channel_names):
        """Statistics from the input dataset itself, used when no separate
        input_stats_anemoi_dataset_path is given. Already in input_channel_names order,
        guaranteed by _open_input_dataset's select=input_channel_names.

        Overridden by subclasses (e.g. AnemoiForecastDataset) whose input dataset can't be
        opened with select=input_channel_names and so must reorder these explicitly.
        """
        return self._input_dataset.statistics

    def _open_input_dataset(self, input_anemoi_dataset_path, input_channel_names, start_date, end_date, area, open_dataset_kwargs):
        """Open the input dataset, restricted to the target's date range and area.

        Overridden by subclasses whose input dataset can't be subset by start/end
        the same way (e.g. AnemoiForecastDataset's 5D forecast store).
        """
        return open_dataset(input_anemoi_dataset_path, select=input_channel_names, start=start_date, end=end_date, area=area, **open_dataset_kwargs)

    def _align_input_output(self):
        """
        Align input and output samples by valid time.
        
        By default, iteration is driven by the input dataset and each input date
        is mapped to the target index at the same
        date. This supports different input/target frequencies (e.g. 6h input with an
        hourly target, where only the matching target times are used) as well as
        targets missing some dates. `_output_index_for_input[i]` is the target index
        for input date i, or None when the target has no matching date.
        
        Overridden by subclasses (e.g. AnemoiForecastDataset) whose input dataset
        has a different time structure (e.g. reference_time x step) than the
        analysis-only target dataset.
        """
        
        output_date_to_idx = {
            to_datetime(d): i for i, d in enumerate(self._output_dataset.dates)
        }
        self._output_index_for_input = [
            output_date_to_idx.get(to_datetime(d)) for d in self._input_dataset.dates
        ]
        # Shape of a single (pre-squeeze) target sample, used to emit zeros when missing.
        self._target_sample_shape = self._output_dataset.shape[1:]

        if not self.target_missing_as_zeros:
            # Outside generation every input timestep must have a target at the same valid
            # time; emitting zeros for missing targets is only enabled via
            # target_missing_as_zeros.
            unmatched = [
                to_datetime(d)
                for d, out_idx in zip(self._input_dataset.dates, self._output_index_for_input)
                if out_idx is None
            ]
            if unmatched:
                raise ValueError(
                    f"{len(unmatched)} input timesteps have no target at the same valid "
                    f"time (first: {unmatched[0]}). Input and target valid times must "
                    f"align; check start_date/end_date and input_frequency."
                )

    def _input_frequency_hours(self, input_anemoi_dataset_path: str, input_frequency: str = None) -> int:
        """Effective input time step, in whole hours.

        Uses the explicit ``input_frequency`` override when given (which also drives anemoi's
        resampling), otherwise reads the native step from the dataset's timestamps. Used to
        pick the real<->era channel name map, whose precip variable is accumulated over the
        input step.
        """
        if input_frequency is not None:
            hours = to_timedelta(input_frequency).total_seconds() / 3600
        else:
            dates = open_dataset(input_anemoi_dataset_path).dates
            hours = (dates[1] - dates[0]) / np.timedelta64(1, 'h')
        return int(round(hours))

    def _get_target_by_position(self, pos):
        """Raw (squeezed) target sample for sample position `pos`, or zeros when the target
        is missing (only possible under target_missing_as_zeros).

        Overridden by subclasses whose input/target pairing isn't the analysis-timeline map
        (e.g. AnemoiForecastDataset indexes via self._pairs)."""
        native_idx = self._sample_indices[pos]
        output_idx = self._output_index_for_input[native_idx]
        if output_idx is None:
            return np.zeros(self._target_sample_shape, dtype=np.float32).squeeze()
        return self._output_dataset[output_idx].squeeze()

    def previous_index(self, pos):
        """See DownscalingDataset.previous_index. Analysis case: the predecessor is the
        previous timestep on the continuous timeline, valid only if it is temporally
        adjacent (no exclude-window gap) and has a target."""
        if pos <= 0:
            return None
        native_idx = self._sample_indices[pos]
        prev_native_idx = self._sample_indices[pos - 1]
        if prev_native_idx != native_idx - 1:
            return None
        if self._output_index_for_input[prev_native_idx] is None:
            return None
        return pos - 1

    def _prev_target_sample(self, pos):
        """(prev_target, has_prev) for sample position `pos`: the raw previous target (to be
        preprocessed in the loop like the clean target) with has_prev=1, or a zeros field with
        has_prev=0 when there is no contiguous predecessor. Shared by both dataset families via
        the overridable previous_index / _get_target_by_position."""
        prev_pos = self.previous_index(pos)
        if prev_pos is None:
            zeros = np.zeros(self._target_sample_shape, dtype=np.float32).squeeze()
            return torch.from_numpy(zeros.copy()), 0
        return torch.from_numpy(self._get_target_by_position(prev_pos).copy()), 1

    def __getitem__(self, idx):
        """Get input and target data. Transform and normalize, but do not interpolate."""

        # Map sample position to input-dataset index (identity unless an exclude-window
        # dropped some timesteps; see self._sample_indices).
        native_idx = self._sample_indices[idx]

        # Pull input, replacing the corrected tp if applicable
        date_str = to_datetime(self._input_dataset.dates[native_idx]).strftime('%Y%m%d-%H%M')

        # Don't reshape, but do squeeze ensemble dimension.
        input_data = self._input_dataset[native_idx].squeeze()
        # Pull target data at the same valid time as the input (squeeze the ensemble
        # dimension). The target is zeros only when target_missing_as_zeros is set and the
        # target has no data for this date.
        target_data = self._get_target_by_position(idx)

        # next two steps only if target is cosmo, real has to be regridded first (done in training loop on gpu-s for efficiency)
        # reshape to image_shape
        # flip so that it starts in top-left corner (by default it is bottom left)
        # if not self.real_target:
        #     target_shape = self.image_shape()
        #     target_data = np.flip(target_data \
        #             .reshape(-1,*target_shape),
        #         1)

        if self.provides_prev_target:
            prev_target, has_prev = self._prev_target_sample(idx)
            return torch.from_numpy(target_data.copy()),\
                    torch.from_numpy(input_data),\
                    date_str,\
                    prev_target,\
                    has_prev

        return torch.from_numpy(target_data.copy()),\
                torch.from_numpy(input_data),\
                date_str
    
    def get_static_data(self):
        return self.static_data_normalized

    def get_static_data_raw(self):
        """Static channel data in physical units, for writing to output (e.g. GRIB)
        rather than feeding to the network -- inverts the per-channel normalization
        applied in get_static_data().
        """
        if self.static_data_normalized is None:
            return None
        mean = torch.as_tensor(self.static_mean, dtype=self.static_data_normalized.dtype).reshape(-1, 1, 1)
        std = torch.as_tensor(self.static_std, dtype=self.static_data_normalized.dtype).reshape(-1, 1, 1)
        return self.static_data_normalized * std + mean

    def __len__(self):
        # Iteration is driven by the input dataset (each input date is paired with the
        # target at the same valid time). Length is the number of kept samples, which
        # equals the number of input dates unless an exclude-window dropped some.
        return len(self._sample_indices)

    # Question: Do we need an input longitude as well?
    def longitude(self) -> np.ndarray:
        """Get longitude values from the target dataset."""
        if self.real_target:
            return self.lat_lon_real[:,1]
        return self._output_dataset.longitudes

    def latitude(self) -> np.ndarray:
        """Get latitude values from the target dataset."""
        if self.real_target:
            return self.lat_lon_real[:,0]
        return self._output_dataset.latitudes

    def input_channels(self) -> List[ChannelMetadata]:
        """Metadata for the input channels. A list of ChannelMetadata, one for each channel"""
        return self._input_channels

    def output_channels(self) -> List[ChannelMetadata]:
        """Metadata for the output channels. A list of ChannelMetadata, one for each channel"""
        return self._output_channels

    def static_channels(self) -> List[ChannelMetadata]:
        """Metadata for the static channels. A list of ChannelMetadata, one for each channel"""
        return self._static_channels

    def time(self) -> List:
        """Get time values from the dataset."""
        #TODO Choose the time format and convert to that, currently it's a string from a filename
        # Iteration is driven by the input dataset, so its dates define the sample times
        # (restricted to the kept samples when an exclude-window is in effect).
        dates = self._input_dataset.dates
        return [to_datetime(dates[i]).strftime('%Y%m%d-%H%M') for i in self._sample_indices]

    def image_shape(self) -> Tuple[int, int]:
        """Get the (height, width) of the data."""
        if self.real_target:
            return 704,1088
        return self._output_dataset.field_shape
    
    def normalization_stats(self):
        """Get the mean and std stats for normalizing the input and output data."""
        return {"input_mean": self.input_mean,
                "input_std": self.input_std,
                "output_mean": self.output_mean,
                "output_std": self.output_std}

    def stats_to_torch(self, device: torch.device, dtype: torch.dtype = torch.float32):
        """Convert the mean and std stats to torch tensors on the specified device."""
        self.input_mean = torch.from_numpy(self.input_mean).to(device=device, dtype=dtype)
        self.input_std = torch.from_numpy(self.input_std).to(device=device, dtype=dtype)
        self.output_mean = torch.from_numpy(self.output_mean).to(device=device, dtype=dtype)
        self.output_std = torch.from_numpy(self.output_std).to(device=device, dtype=dtype)

    def stats_to_numpy(self):
        """Convert the mean and std stats to numpy arrays."""
        self.input_mean = self.input_mean.cpu().numpy() if isinstance(self.input_mean, torch.Tensor) else self.input_mean
        self.input_std = self.input_std.cpu().numpy() if isinstance(self.input_std, torch.Tensor) else self.input_std
        self.output_mean = self.output_mean.cpu().numpy() if isinstance(self.output_mean, torch.Tensor) else self.output_mean
        self.output_std = self.output_std.cpu().numpy() if isinstance(self.output_std, torch.Tensor) else self.output_std
    
    def normalize_input(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Convert input from physical units to normalized data. ``x`` is left unchanged."""
        return _normalize(x, self.input_mean, self.input_std, self.input_transforms)

    def denormalize_input(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Convert input from normalized data to physical units. ``x`` is left unchanged."""
        return _denormalize(x, self.input_mean, self.input_std, self.input_inverse_transforms)

    def normalize_output(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Convert output from physical units to normalized data. ``x`` is left unchanged."""
        return _normalize(x, self.output_mean, self.output_std, self.output_transforms)

    def denormalize_output(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Convert output from normalized data to physical units. ``x`` is left unchanged."""
        return _denormalize(x, self.output_mean, self.output_std, self.output_inverse_transforms)

    def box_cox_transform(self, channel_array: np.ndarray | torch.Tensor, lmbda: float) -> np.ndarray | torch.Tensor:
        """Apply Box-Cox transformation to the data."""
        if isinstance(channel_array, torch.Tensor):
            channel_array = torch.clamp(channel_array, min=0)
            return (torch.pow(channel_array, lmbda) - 1) / lmbda
        channel_array = np.clip(channel_array, 0, None)
        return (np.power(channel_array, lmbda) - 1) / lmbda

    def box_cox_inverse_transform(self, channel_array: np.ndarray | torch.Tensor, lmbda: float) -> np.ndarray | torch.Tensor:
        """Apply inverse Box-Cox transformation to the data."""
        if isinstance(channel_array, torch.Tensor):
            channel_array = torch.clamp(channel_array, min=-1/lmbda)
            return torch.pow((lmbda * channel_array) + 1, 1 / lmbda)
        channel_array = np.clip(channel_array, -1/lmbda, None)
        return np.power((lmbda * channel_array) + 1, 1 / lmbda)

    def make_time_grids(self, dates: list[str], device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        Create multi-frequency cyclic sin/cos feature grids for hour and month (batched).

        Parameters
        ----------
        dates : Sequence[str]
            Date strings in the format 'YYYYMMDD-HHMM', length = B

        Returns
        -------
        grid : torch.Tensor, shape (B, C)
            Channels = [sin(k*hour), cos(k*hour), sin(k*month), cos(k*month) for each k]
        """

        B = len(dates)

        # --- parse month and hour ---
        months = torch.tensor(
            [int(d.split("-")[0][4:6]) for d in dates],
            dtype=torch.float32,
            device=device,
        )
        hours = torch.tensor(
            [int(d.split("-")[1][0:2]) for d in dates],
            dtype=torch.float32,
            device=device,
        )

        # normalize cyclic components
        hours = (hours % 24) / 24.0        # (B,)
        months = ((months - 1) % 12) / 12.0  # (B,)

        # frequencies
        n_freq = self._n_month_hour_channels // 2
        freqs = torch.arange(
            1, n_freq + 1, dtype=torch.float32, device=device
        )  # (K,)

        # shape helpers
        hours = hours[:, None]    # (B, 1)
        months = months[:, None]  # (B, 1)

        # --- hour encodings ---
        hour_angles = 2 * torch.pi * hours * freqs  # (B, K)
        hour_feats = torch.stack(
            [torch.sin(hour_angles), torch.cos(hour_angles)],
            dim=2
        )  # (B, K, 2)

        # --- month encodings ---
        month_angles = 2 * torch.pi * months * freqs
        month_feats = torch.stack(
            [torch.sin(month_angles), torch.cos(month_angles)],
            dim=2
        )  # (B, K, 2)

        # concatenate and flatten channels
        feats = torch.cat([hour_feats, month_feats], dim=1)  # (B, 2K, 2)
        feats = feats.reshape(B, -1)  # (B, C)

        # expand to spatial grid
        # grid = feats[:, :, None, None].expand(B, feats.shape[1], H, W)

        return feats

ANEMOI_ERA5_REAL = AnemoiDataset
ANEMOI_ERA5_COSMO = AnemoiDataset
