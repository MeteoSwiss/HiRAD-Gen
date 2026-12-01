"""Preprocessing of dataset samples into network inputs, shared by training and generation.

Each field goes through its steps in this order (the order changes the result, e.g. interpolating
normalized values is not the same as normalizing interpolated ones):

- input:  interpolate to the model grid, reshape to (H, W), flip the rows, ``normalize_input``
- target: regrid from the ICON grid and trim the edge (real target) or reshape to (H, W) (other
  targets), flip the rows, ``normalize_output``; the previous-step history field goes the same way
- static: add the batch dimension, flip the rows (``get_static_data`` is already normalized and
  on the model grid)

The rows are flipped into the order the networks were trained with; generation flips its outputs
back before writing them.
"""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from hirad.utils.dataset_utils import regrid_icon_to_rotlatlon


@dataclass
class RawBatch:
    """A data-loader batch split into its fields, not yet preprocessed."""

    target: Tensor
    input: Tensor
    date_info: tuple
    lead_time_label: Optional[Tensor] = None
    prev_target: Optional[Tensor] = None
    has_prev: Optional[Tensor] = None


def unpack_batch(batch, dataset) -> RawBatch:
    """Split a data-loader batch into its fields.

    A dataset returns ``(target, input, date info, [lead_time_label], [prev_target, has_prev])``:
    the optional fields come last, in this order, when ``dataset.provides_lead_time`` and
    ``dataset.provides_prev_target`` are set (see ``AnemoiDataset.__getitem__`` and
    ``AnemoiForecastDataset.__getitem__``). They are taken from the end; what remains is the date
    info for ``make_time_grids``, passed on unchanged.
    """
    target, input_, *rest = batch
    prev_target = has_prev = None
    if getattr(dataset, "provides_prev_target", False):
        *rest, prev_target, has_prev = rest
    lead_time_label = None
    if getattr(dataset, "provides_lead_time", False):
        *rest, lead_time_label = rest
    return RawBatch(target, input_, tuple(rest), lead_time_label, prev_target, has_prev)


def dataset_to_device(dataset, device, dtype: torch.dtype, real_target: bool) -> None:
    """Move what preprocessing computes with to ``device``: the normalization statistics (in
    ``dtype``), the interpolation weights (kept in float64) and, for a real target, the regridding
    indices and weights (in ``dtype``)."""
    dataset.stats_to_torch(device=device, dtype=dtype)
    dataset.interpolator.to(device=device)
    if real_target:
        dataset.regrid_indices_real = dataset.regrid_indices_real.to(device)
        dataset.regrid_weights_real = dataset.regrid_weights_real.to(device, dtype=dtype)


class Preprocessor:
    """Prepares dataset fields on the device the way the networks see them.

    Parameters
    ----------
    dataset : DownscalingDataset
        The dataset, after ``dataset_to_device``.
    device : torch.device
        Where the prepared fields go.
    dtype : torch.dtype
        Dtype of the data processing (float32; float16 for float16 training).
    real_target : bool
        The target is on the ICON grid and is regridded to the model grid.
    channels_last : bool
        Prepared fields are channels_last (apex GroupNorm), otherwise contiguous.
    date_embedding : bool
        Build the date embedding (the dataset has month and hour channels).
    """

    def __init__(self, dataset, device, dtype: torch.dtype, *, real_target: bool,
                 channels_last: bool, date_embedding: bool):
        self.dataset = dataset
        self.device = device
        self.dtype = dtype
        self.real_target = real_target
        self.channels_last = channels_last
        self.with_date_embedding = date_embedding
        self.img_shape = tuple(dataset.image_shape())

    def memory_format(self, x: Tensor) -> Tensor:
        """``x`` in the networks' memory format: channels_last with apex GroupNorm, else contiguous."""
        return x.to(memory_format=torch.channels_last) if self.channels_last else x.contiguous()

    def input(self, img_lr: Tensor, *, cast: bool = True) -> Tensor:
        """Low-res input: interpolate to the model grid, reshape to (H, W), flip the rows,
        ``normalize_input``.

        The interpolation weights are float64, so the interpolated and normalized input is
        float64. ``cast`` rounds it to ``dtype`` after the normalization (training). Generation
        keeps the float64 values (``cast=False``): the networks cast their input when they read
        it, and the baseline generation writes is denormalized from the float64 values.
        """
        x = self.dataset.interpolator(img_lr.to(self.device, dtype=self.dtype))
        x = self.dataset.normalize_input(x.reshape(*img_lr.shape[:-1], *self.img_shape).flip(-2))
        if cast:
            x = x.to(self.dtype)
        return self.memory_format(x)

    def target_on_grid(self, img: Tensor) -> Tensor:
        """High-res target on the model grid, in physical units and the stored row order (as
        generation writes it). A real target is regridded on the device and its edge trimmed;
        other targets are reshaped where they are."""
        if self.real_target:
            img = regrid_icon_to_rotlatlon(
                img.to(self.device, dtype=self.dtype),
                self.dataset.regrid_indices_real,
                self.dataset.regrid_weights_real,
            )
            trim = self.dataset.trim_edge
            return img[..., trim:-trim, trim:-trim] if trim > 0 else img
        return img.reshape(*img.shape[:-1], *self.img_shape)

    def target(self, img: Tensor) -> Tensor:
        """High-res target as the networks see it: ``target_on_grid``, flip the rows,
        ``normalize_output``. Also the previous-step history field."""
        img = self.target_on_grid(img).to(self.device, dtype=self.dtype)  # a real target is already there
        return self.memory_format(self.dataset.normalize_output(img.flip(-2)))

    def static(self) -> Optional[Tensor]:
        """Static fields with a batch dimension and flipped rows, or None without static fields."""
        static = self.dataset.get_static_data()
        if static is None:
            return None
        static = torch.as_tensor(static)[None].flip(-2)
        return self.memory_format(static.to(self.device, dtype=self.dtype))

    def date_embedding(self, date_info) -> Optional[Tensor]:
        """Date embedding (``make_time_grids``) of the batch's dates, or None without date channels."""
        if not self.with_date_embedding:
            return None
        return self.dataset.make_time_grids(*date_info, self.device, dtype=self.dtype)
