"""The data a model was trained on, saved as ``data_spec.json`` next to ``model_args.json`` in its
checkpoint directory.

``model_args.json`` says how the network is built; the data spec says what its input and output
channels mean: their names and order, the normalization they were trained with (statistics and
transforms), the grid and the date embedding. Training writes it; resuming a run, the regression
checkpoint of a diffusion training and generation check the data they use against it, because a
mismatch (e.g. other tp Box-Cox statistics, or statistics paired with the wrong channels) does not
fail by itself: it silently produces wrong outputs.

Store paths and date ranges are not part of it: generation may read other stores (e.g. IFS input
for a model trained on ERA5) as long as the data matches.
"""

import json
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .base import get_strings_from_channels

DATA_SPEC_FILE = "data_spec.json"
FORMAT = 1
# Statistics are compared with a relative tolerance: the same store gives identical values, a
# recomputed one may differ in the last digits.
STATS_RTOL = 1e-6
# Each statistic and the channel list that names its entries.
STATISTICS = {
    "input_mean": "input_channels",
    "input_std": "input_channels",
    "output_mean": "output_channels",
    "output_std": "output_channels",
    "static_mean": "static_channels",
    "static_std": "static_channels",
}
NOT_COMPARED = ("format", "source")


def _values(x) -> Optional[List[float]]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return [float(v) for v in np.asarray(x).ravel()]


def build_data_spec(dataset, source: str) -> Dict[str, Any]:
    """The data spec of ``dataset``, read from the dataset itself (the statistics after the
    transform overrides, as the run normalizes with them). ``source`` says what wrote it."""
    static_channels = get_strings_from_channels(dataset.static_channels())
    return {
        "format": FORMAT,
        "source": source,
        "real_target": bool(dataset.real_target),
        "input_channels": get_strings_from_channels(dataset.input_channels()),
        "output_channels": get_strings_from_channels(dataset.output_channels()),
        "target_channels": list(dataset.target_channel_names),
        "static_channels": static_channels,
        "transforms": list(dataset.transform_channels),
        "input_mean": _values(dataset.input_mean),
        "input_std": _values(dataset.input_std),
        "output_mean": _values(dataset.output_mean),
        "output_std": _values(dataset.output_std),
        "static_mean": _values(dataset.static_mean) if static_channels else None,
        "static_std": _values(dataset.static_std) if static_channels else None,
        "image_shape": [int(n) for n in dataset.image_shape()],
        "trim_edge": int(dataset.trim_edge),
        "n_month_hour_channels": int(dataset._n_month_hour_channels or 0),
    }


def read_data_spec(path: str) -> Optional[Dict[str, Any]]:
    """The data spec in the checkpoint directory ``path``, or None when it has none."""
    file_name = os.path.join(path, DATA_SPEC_FILE)
    if not os.path.isfile(file_name):
        return None
    with open(file_name, "r") as f:
        return json.load(f)


def write_data_spec(path: str, spec: Dict[str, Any]) -> None:
    """Write ``spec`` to the checkpoint directory ``path``, atomically (other ranks may read it)."""
    file_name = os.path.join(path, DATA_SPEC_FILE)
    tmp_name = f"{file_name}.tmp{os.getpid()}"
    with open(tmp_name, "w") as f:
        json.dump(spec, f, indent=1)
    os.replace(tmp_name, file_name)


def data_spec_differences(trained: Dict[str, Any], given: Dict[str, Any]) -> List[str]:
    """How the ``given`` data differs from the data a model was ``trained`` on, one message per
    differing value (statistics per channel). Fields the trained spec does not have are not compared."""
    differences = []
    for key, trained_value in trained.items():
        if key in NOT_COMPARED or key not in given:
            continue
        given_value = given[key]
        if (key in STATISTICS and trained_value is not None and given_value is not None
                and len(trained_value) == len(given_value)):
            names = trained.get(STATISTICS[key]) or range(len(trained_value))
            for name, a, b in zip(names, trained_value, given_value):
                if not math.isclose(a, b, rel_tol=STATS_RTOL, abs_tol=0.0):
                    differences.append(f"{key} of {name}: trained with {a!r}, given {b!r}")
        elif trained_value != given_value:
            differences.append(f"{key}: trained with {trained_value!r}, given {given_value!r}")
    return differences


def checkpoint_data_differences(path: str, given: Dict[str, Any]) -> Optional[List[str]]:
    """``data_spec_differences`` against the data spec of the checkpoint directory ``path``, or
    None when the checkpoint has no data spec."""
    trained = read_data_spec(path)
    return None if trained is None else data_spec_differences(trained, given)


def raise_if_different(differences: Optional[List[str]], what: str) -> None:
    """ValueError listing ``differences`` from the data ``what`` was trained on, if any."""
    if differences:
        raise ValueError(
            f"The data differs from the data {what} was trained on:\n  - " + "\n  - ".join(differences)
        )
