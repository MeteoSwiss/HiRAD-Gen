"""Conditioning of the regression and diffusion networks, built here for training and generation.

Besides the target-shaped input (zeros for the regression, the noisy residual for the diffusion),
the networks receive these conditioning blocks, in this order (fixed by the trained checkpoints):

- regression: [low-res input, static fields, date]
- diffusion, not patched: [regression mean, low-res input, static fields, date, previous high-res]
- diffusion, patched: the patch's crop of [regression mean, low-res input, static fields,
  previous high-res], then [low-res input, static fields, date] of the whole domain interpolated to
  the patch size

The regression mean (``hr_mean_conditioning``) and the previous high-res field
(``prev_hr_conditioning``) are optional. The network appends its positional and lead-time
embeddings itself (``SongUNetPosEmbd``). ``conditioning_blocks`` describes the same layout as
channel counts.
"""

from typing import List, Optional, Tuple

import torch
from torch import Tensor

PREVIOUS_HR = "previous_hr"


def date_embedding_channels(n_month_hour_channels: int) -> int:
    """Channels of the date embedding (``make_time_grids``): sin and cos of the hour and the month at
    ``n_month_hour_channels // 2`` frequencies each."""
    return 2 * n_month_hour_channels


def conditioning_blocks(
    n_input: int,
    n_static: int,
    n_output: int,
    n_date: int,
    *,
    hr_mean: bool,
    prev_hr: bool,
    patching: bool,
    n_grid: int,
    n_lead_time: int,
) -> List[Tuple[str, int]]:
    """The conditioning blocks the network receives, in order, as ``(name, channels)``; blocks
    without channels are left out. The last two are the embeddings the network appends itself."""
    blocks = [("regression_mean", n_output if hr_mean else 0), ("input", n_input), ("static", n_static)]
    history = (PREVIOUS_HR, n_output if prev_hr else 0)
    if patching:
        blocks += [history, ("input_whole_domain", n_input), ("static_whole_domain", n_static),
                   ("date_whole_domain", n_date)]
    else:
        blocks += [("date", n_date), history]
    blocks += [("positional_embedding", n_grid), ("lead_time_embedding", n_lead_time)]
    return [(name, channels) for name, channels in blocks if channels > 0]


def network_input_channels(*args, **kwargs) -> int:
    """Conditioning channels the network is built with (``img_in_channels``; the network wrapper
    adds the target-shaped input's channels). Arguments as for ``conditioning_blocks``."""
    return sum(channels for _, channels in conditioning_blocks(*args, **kwargs))


def block_offset(blocks: List[Tuple[str, int]], name: str) -> int:
    """Channel at which block ``name`` starts in the conditioning described by ``blocks``."""
    offset = 0
    for block, channels in blocks:
        if block == name:
            return offset
        offset += channels
    raise KeyError(f"no {name} block in the conditioning {blocks}")


def _check_grid(name: str, x: Tensor, img_lr: Tensor) -> None:
    if x.shape[-2:] != img_lr.shape[-2:]:
        raise ValueError(
            f"{name} and img_lr must have the same height and width, "
            f"but found {x.shape[-2:]} vs {img_lr.shape[-2:]}."
        )


def _with_static(x: Tensor, static_channels: Optional[Tensor]) -> Tensor:
    if static_channels is None:
        return x
    _check_grid("static_channels", static_channels, x)
    return torch.cat((x, static_channels.expand(x.shape[0], *static_channels.shape[1:])), dim=1)


def _with_date(x: Tensor, date_embedding: Optional[Tensor], channels_last: bool) -> Tensor:
    """Appends the (B, C_date) date features as fields constant in space."""
    if date_embedding is None:
        return x
    date = date_embedding[:, :, None, None].expand(x.shape[0], date_embedding.shape[1], *x.shape[2:])
    date = date.to(x.dtype, non_blocking=True)
    date = date.to(memory_format=torch.channels_last) if channels_last else date.contiguous()
    return torch.cat((x, date), dim=1)


def _with_history(x: Tensor, history: Optional[Tensor]) -> Tensor:
    if history is None:
        return x
    return torch.cat((x, history.expand(x.shape[0], -1, -1, -1)), dim=1)


def regression_conditioning(
    img_lr: Tensor,
    static_channels: Optional[Tensor] = None,
    date_embedding: Optional[Tensor] = None,
    channels_last: bool = False,
) -> Tensor:
    """[low-res input, static fields, date] for the regression network.

    ``img_lr`` (B, C_in, H, W), ``static_channels`` (1, C_static, H, W), ``date_embedding``
    (B or 1, C_date). ``channels_last``: the date fields in channels-last memory format (apex
    GroupNorm) instead of contiguous.
    """
    return _with_date(_with_static(img_lr, static_channels), date_embedding, channels_last)


def diffusion_conditioning(
    img_lr: Tensor,
    static_channels: Optional[Tensor] = None,
    date_embedding: Optional[Tensor] = None,
    channels_last: bool = False,
    *,
    hr_mean: Optional[Tensor] = None,
    history: Optional[Tensor] = None,
    patching=None,
) -> Tensor:
    """Conditioning of the diffusion network; the layout is in the module docstring.

    Arguments as for ``regression_conditioning``, plus ``hr_mean``: the regression mean and
    ``history``: the previous high-res field, each (B or 1, C_out, H, W); ``patching``: a
    ``RandomPatching2D`` (training) or ``GridPatching2D`` (generation), which makes the result
    (B * patch_num, C, patch_shape_y, patch_shape_x).
    """
    x = img_lr
    if hr_mean is not None:
        _check_grid("hr_mean", hr_mean, img_lr)
        x = torch.cat((hr_mean.expand(x.shape[0], -1, -1, -1), x), dim=1)
    x = _with_static(x, static_channels)
    if history is not None:
        _check_grid("history", history, img_lr)
    if patching is None:
        return _with_history(_with_date(x, date_embedding, channels_last), history)
    # The previous high-res field is aligned with the target, so it is cropped with the patch; the
    # date enters only with the whole-domain context.
    whole_domain = regression_conditioning(img_lr, static_channels, date_embedding, channels_last)
    return patching.apply(input=_with_history(x, history), additional_input=whole_domain)
