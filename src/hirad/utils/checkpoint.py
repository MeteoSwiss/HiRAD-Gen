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

import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, NewType, Optional, Union, Tuple

import torch
from torch.cuda.amp import GradScaler
from torch.optim.lr_scheduler import _LRScheduler

from .console import PythonLogger

optimizer = NewType("optimizer", torch.optim.Optimizer)
scheduler = NewType("scheduler", _LRScheduler)
scaler = NewType("scaler", GradScaler)

checkpoint_logging = PythonLogger("checkpoint")

_APEX_GN_SUFFIXES = (".gn.weight", ".gn.bias")


def match_group_norm_layout(
    state_dict: Dict[str, torch.Tensor], model: torch.nn.Module
) -> Dict[str, torch.Tensor]:
    """Return ``state_dict`` with its GroupNorm parameters stored under the names ``model`` uses.

    ``hirad.models.layers.GroupNorm`` keeps its affine parameters in ``<norm>.weight/bias``.
    With ``use_apex_gn=True`` it wraps an apex GroupNorm, and the parameters actually used (and
    trained) are the wrapped module's ``<norm>.gn.weight/bias``; ``<norm>.weight/bias`` are
    then unused and keep their initial values. Moving the trained parameters to the other name
    lets a checkpoint trained with one implementation run with the other. The state dict is
    returned unchanged when its layout already matches the model.
    """
    model_keys = set(model.state_dict().keys())
    converted = dict(state_dict)
    n_to_torch = n_to_apex = 0
    for key in state_dict:
        for suffix in _APEX_GN_SUFFIXES:
            if not key.endswith(suffix):
                continue
            plain = key[: -len(suffix)] + suffix.removeprefix(".gn")
            if key not in model_keys and plain in model_keys:
                converted[plain] = converted.pop(key)
                n_to_torch += 1
    for key in model_keys:
        for suffix in _APEX_GN_SUFFIXES:
            if not key.endswith(suffix):
                continue
            plain = key[: -len(suffix)] + suffix.removeprefix(".gn")
            if key not in state_dict and plain in state_dict:
                converted[key] = state_dict[plain]
                n_to_apex += 1
    if n_to_torch or n_to_apex:
        direction = "apex -> torch" if n_to_torch else "torch -> apex"
        checkpoint_logging.info(
            f"GroupNorm parameters moved to the model's layout ({direction}, "
            f"{n_to_torch + n_to_apex} tensors)"
        )
    return converted


def _get_checkpoint_filename(
    path: str,
    base_name: str = "checkpoint",
    index: Union[int, None] = None,
    saving: bool = False,
    model_type: str = "pt",
) -> str:
    """Gets the file name /path of checkpoint

    This function has three different ways of providing a checkout filename:
    - If supplied an index this will return the checkpoint name using that index.
    - If index is None and saving is false, this will get the checkpoint with the
    largest index (latest save).
    - If index is None and saving is true, it will return the next valid index file name
    which is calculated by indexing the largest checkpoint index found by one.

    Parameters
    ----------
    path : str
        Path to checkpoints
    base_name: str, optional
        Base file name, by default checkpoint
    index : Union[int, None], optional
        Checkpoint index, by default None
    saving : bool, optional
        Get filename for saving a new checkpoint, by default False
    model_type : str
        Model type, by default "mdlus" for PhysicsNeMo models and "pt" for PyTorch models


    Returns
    -------
    str
        Checkpoint file name
    """
    # Checkpoint names carry a model-parallel rank after the base name
    # (<base_name>.0.<index>.<ext>). Models are never split across GPUs, so it is always 0;
    # it stays in the name so existing checkpoints keep loading.
    model_parallel_rank = 0

    # Input file name
    checkpoint_filename = str(
        Path(path).resolve() / f"{base_name}.{model_parallel_rank}"
    )

    # File extension for PhysicsNeMo models or PyTorch models
    file_extension = "."+model_type

    # If epoch is provided load that file
    if index is not None:
        checkpoint_filename = checkpoint_filename + f".{index}"
        checkpoint_filename += file_extension
    # Otherwise try loading the latest epoch or rolling checkpoint
    else:
        file_names = [
            Path(fname).name
            for fname in glob.glob(
                checkpoint_filename + "*" + file_extension, recursive=False
            )
        ]

        if len(file_names) > 0:
            # If checkpoint from a null index save exists load that
            # This is the most likely line to error since it will fail with
            # invalid checkpoint names
            file_idx = [
                int(
                    re.sub(
                        f"^{base_name}.{model_parallel_rank}.|" + file_extension,
                        "",
                        fname,
                    )
                )
                for fname in file_names
            ]
            file_idx.sort()
            # If we are saving index by 1 to get the next free file name
            if saving:
                checkpoint_filename = checkpoint_filename + f".{file_idx[-1]+1}"
            else:
                checkpoint_filename = checkpoint_filename + f".{file_idx[-1]}"
            checkpoint_filename += file_extension
        else:
            checkpoint_filename += ".0" + file_extension

    return checkpoint_filename


def _checkpoint_index(file_name: str) -> int:
    """The index N of a checkpoint file named <base_name>.0.N.pt."""
    return int(Path(file_name).name.split(".")[-2])


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Strip torch.compile and DDP wrappers, which do not change the state dict's content."""
    if isinstance(model, torch._dynamo.eval_frame.OptimizedModule):
        model = model._orig_mod
    if hasattr(model, "module"):
        model = model.module
    if isinstance(model, torch._dynamo.eval_frame.OptimizedModule):
        model = model._orig_mod
    return model


def _newest_model_file(path: str, name: str) -> str:
    """The model file of the newest complete save in ``path``.

    That is <name>.0.N.pt for the N of the newest training-state file checkpoint.0.N.pt (only
    its name is read), or the newest <name>.0.*.pt when ``path`` has no training-state file.
    The returned file may not exist when ``path`` has neither.

    Raises FileNotFoundError when checkpoint.0.N.pt exists but <name>.0.N.pt does not.
    """
    checkpoint_filename = _get_checkpoint_filename(path)
    if not Path(checkpoint_filename).is_file():
        return _get_checkpoint_filename(path, name)
    file_name = _get_checkpoint_filename(path, name, index=_checkpoint_index(checkpoint_filename))
    if not Path(file_name).is_file():
        raise FileNotFoundError(
            f"Training-state file {checkpoint_filename} has no matching model file {file_name}"
        )
    return file_name


def _save_atomic(obj: Any, file_name: str) -> None:
    """torch.save ``obj`` to ``file_name`` so that the file is either complete or absent.

    The data goes to <file_name>.tmp, is flushed to disk, and is then renamed. A save cut short
    (job killed, node failure) leaves only the .tmp file, which the loaders never match.
    """
    tmp_name = file_name + ".tmp"
    with open(tmp_name, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_name, file_name)


def save_checkpoint(
    path: str,
    model: Union[torch.nn.Module, None] = None,
    optimizer: Union[optimizer, None] = None,
    scheduler: Union[scheduler, None] = None,
    scaler: Union[scaler, None] = None,
    epoch: Union[int, None] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Training checkpoint saving utility

    Writes the model file <ModelClass>.0.N.pt, then the training-state file checkpoint.0.N.pt,
    with N = ``epoch``. Each file is written atomically. The training-state file is written last
    and marks the save as complete: the loaders only use a model file whose training-state file
    exists (see ``load_checkpoint``).

    Parameters
    ----------
    path : str
        Path to save the training checkpoint
    models : Union[torch.nn.Module, List[torch.nn.Module], None], optional
        A single or list of PyTorch models, by default None
    optimizer : Union[optimizer, None], optional
        Optimizer, by default None
    scheduler : Union[scheduler, None], optional
        Learning rate scheduler, by default None
    scaler : Union[scaler, None], optional
        AMP grad scaler. Will attempt to save on in static capture if none provided, by
        default None
    epoch : Union[int, None], optional
        Epoch checkpoint to load. If none this will save the checkpoint in the next
        valid index, by default None
    metadata : Optional[Dict[str, Any]], optional
        Additional metadata to save, by default None
    """
    # Create checkpoint directory if it does not exist
    if not Path(path).is_dir():
        checkpoint_logging.warning(
            f"Output directory {path} does not exist, will " "attempt to create"
        )
        Path(path).mkdir(parents=True, exist_ok=True)

    # == Saving model checkpoint ==
    if model is not None:
        model = _unwrap_model(model)
        name = model.__class__.__name__
        # Get full file path / name
        file_name = _get_checkpoint_filename(
            path, name, index=epoch, saving=True, model_type="pt"
        )

        _save_atomic(model.state_dict(), file_name)
        checkpoint_logging.success(f"Saved model state dictionary: {file_name}")

    # == Saving training checkpoint ==
    checkpoint_dict = {}
    # Optimizer state dict
    if optimizer:
        checkpoint_dict["optimizer_state_dict"] = optimizer.state_dict()

    # Scheduler state dict
    if scheduler:
        checkpoint_dict["scheduler_state_dict"] = scheduler.state_dict()

    # Scaler state dict
    if scaler:
        checkpoint_dict["scaler_state_dict"] = scaler.state_dict()

    # Output file name
    output_filename = _get_checkpoint_filename(
        path, index=epoch, saving=True, model_type="pt"
    )
    if epoch:
        checkpoint_dict["epoch"] = epoch
    if metadata:
        checkpoint_dict["metadata"] = metadata

    if bool(checkpoint_dict):
        _save_atomic(checkpoint_dict, output_filename)
        checkpoint_logging.success(f"Saved training checkpoint: {output_filename}")


def load_model_weights_partial(
    path: str,
    model: torch.nn.Module,
    device: Union[str, torch.device] = "cpu",
) -> None:
    """Initialise ``model`` weights from a pretrained checkpoint, tolerating a grown input.

    Loads only the model state dict (no optimizer / step counter) from ``path`` for
    fine-tuning. Parameters with matching shapes are copied directly. A parameter that
    differs only in its input-channel dimension (dim 1) — e.g. the first conv after
    enabling lead-time conditioning, whose input grows by ``lead_time_channels`` appended
    at the end — is copied over its overlapping slice with the new channels zero-initialised
    (an identity warm start: the new conditioning contributes nothing until trained).

    When the model records ``prev_hr_channels`` / ``prev_hr_insert_offset`` (previous-HR temporal
    conditioning adds its channels in the middle of the first-conv input, before the positional /
    lead-time embeddings), the grown first conv is adapted by inserting the zero-init block at that
    offset and shifting the pretrained trailing channels past it, so they stay aligned.
    """
    model = _unwrap_model(model)
    file_name = _newest_model_file(path, model.__class__.__name__)
    if not Path(file_name).exists():
        raise FileNotFoundError(f"No pretrained weights found at {file_name}")

    pretrained = match_group_norm_layout(torch.load(file_name, map_location=device), model)
    model_sd = model.state_dict()
    new_sd = {}
    copied, adapted, missing = [], [], []
    # Previous-HR conditioning inserts its channels mid-input (before pos/lead-time embeddings);
    # these let the grown first conv be adapted in place rather than naively zero-padding the tail.
    prev_hr_channels = getattr(model, "prev_hr_channels", 0)
    prev_hr_insert_offset = getattr(model, "prev_hr_insert_offset", None)
    for k, v in model_sd.items():
        if k not in pretrained:
            new_sd[k] = v
            missing.append(k)
            continue
        pv = pretrained[k]
        if pv.shape == v.shape:
            new_sd[k] = pv
            copied.append(k)
        elif (
            pv.dim() == v.dim()
            and all(a == b for i, (a, b) in enumerate(zip(pv.shape, v.shape)) if i != 1)
        ):
            w = torch.zeros_like(v)
            if (
                prev_hr_channels
                and prev_hr_insert_offset is not None
                and v.shape[1] == pv.shape[1] + prev_hr_channels
            ):
                # Insert the zero-init prev-HR block at the recorded offset, shifting the
                # pretrained trailing channels (pos / lead-time embeddings) past it.
                off = prev_hr_insert_offset
                w[:, :off] = pv[:, :off]
                w[:, off + prev_hr_channels:] = pv[:, off:]
            else:
                n = min(pv.shape[1], v.shape[1])
                w[:, :n] = pv[:, :n]
            new_sd[k] = w
            adapted.append((k, tuple(pv.shape), tuple(v.shape)))
        else:
            new_sd[k] = v
            missing.append(k)
    model.load_state_dict(new_sd, strict=True)
    checkpoint_logging.success(
        f"Fine-tune init from {file_name}: {len(copied)} copied, "
        f"{len(adapted)} shape-adapted, {len(missing)} kept-random"
    )
    for k, ps, vs in adapted:
        checkpoint_logging.warning(f"  adapted {k}: {ps} -> {vs} (new in-channels zero-init)")
    if missing:
        checkpoint_logging.warning(f"  kept random (not in checkpoint): {missing}")


def load_checkpoint(
    path: str,
    model: torch.nn.Module = None,
    optimizer: Union[optimizer, None] = None,
    scheduler: Union[scheduler, None] = None,
    scaler: Union[scaler, None] = None,
    epoch: Union[int, None] = None,
    metadata_dict: Optional[Dict[str, Any]] = {},
    device: Union[str, torch.device] = "cpu",
) -> int:
    """Resume training from the newest complete save in ``path``.

    N is ``epoch`` if given, else the index of the newest training-state file checkpoint.0.N.pt.
    ``model`` is loaded from the model file <ModelClass>.0.N.pt of that same N, then the
    optimizer etc. from checkpoint.0.N.pt. Without a training-state file nothing is loaded and
    0 is returned: model files on their own are ignored (for weights only, see
    ``load_inference_weights`` and ``load_model_weights_partial``).

    Raises FileNotFoundError when checkpoint.0.N.pt exists but <ModelClass>.0.N.pt does not.

    Parameters
    ----------
    path : str
        Path to training checkpoint
    models : Union[torch.nn.Module, List[torch.nn.Module], None], optional
        A single or list of PyTorch models, by default None
    optimizer : Union[optimizer, None], optional
        Optimizer, by default None
    scheduler : Union[scheduler, None], optional
        Learning rate scheduler, by default None
    scaler : Union[scaler, None], optional
        AMP grad scaler, by default None
    epoch : Union[int, None], optional
        Epoch checkpoint to load. If none is provided this will attempt to load the
        checkpoint with the largest index, by default None
    metadata_dict: Optional[Dict[str, Any]], optional
        Dictionary to store metadata from the checkpoint, by default None
    device : Union[str, torch.device], optional
        Target device, by default "cpu"

    Returns
    -------
    int
        Loaded epoch
    """
    # Check if checkpoint directory exists
    if not Path(path).is_dir():
        checkpoint_logging.warning(
            f"Provided checkpoint directory {path} does not exist, skipping load"
        )
        return 0

    if model is not None:
        model = _unwrap_model(model)
        name = model.__class__.__name__

    checkpoint_filename = _get_checkpoint_filename(path, index=epoch, model_type="pt")
    if not Path(checkpoint_filename).is_file():
        checkpoint_logging.warning(
            f"Could not find valid checkpoint file {checkpoint_filename} skipping load"
        )
        if model is not None and Path(_get_checkpoint_filename(path, name)).is_file():
            checkpoint_logging.warning(
                f"Ignoring the model files {name}.0.*.pt in {path}: without a training-state "
                f"file there is nothing to resume, so training starts at 0"
            )
        return 0

    if model is not None:
        file_name = _get_checkpoint_filename(path, name, index=_checkpoint_index(checkpoint_filename))
        if not Path(file_name).is_file():
            raise FileNotFoundError(
                f"Training-state file {checkpoint_filename} has no matching model file {file_name}"
            )
        model.load_state_dict(
            match_group_norm_layout(torch.load(file_name, map_location=device), model)
        )
        checkpoint_logging.success(
            f"Loaded model state dictionary {file_name} to device {device}"
        )

    checkpoint_dict = torch.load(checkpoint_filename, map_location=device)
    checkpoint_logging.success(
        f"Loaded checkpoint file {checkpoint_filename} to device {device}"
    )

    # Optimizer state dict
    if optimizer and "optimizer_state_dict" in checkpoint_dict:
        optimizer.load_state_dict(checkpoint_dict["optimizer_state_dict"])
        checkpoint_logging.success("Loaded optimizer state dictionary")

    # Scheduler state dict
    if scheduler and "scheduler_state_dict" in checkpoint_dict:
        scheduler.load_state_dict(checkpoint_dict["scheduler_state_dict"])
        checkpoint_logging.success("Loaded scheduler state dictionary")

    # Scaler state dict
    if scaler and "scaler_state_dict" in checkpoint_dict:
        scaler.load_state_dict(checkpoint_dict["scaler_state_dict"])
        checkpoint_logging.success("Loaded grad scaler state dictionary")

    epoch = 0
    if "epoch" in checkpoint_dict:
        epoch = checkpoint_dict["epoch"]

    # Update metadata if exists and the dictionary object is provided
    metadata = checkpoint_dict.get("metadata", {})
    for key, value in metadata.items():
        metadata_dict[key] = value

    return epoch


def load_inference_weights(
    path: str,
    model: torch.nn.Module,
    device: Union[str, torch.device] = "cpu",
) -> None:
    """Load trained weights into ``model`` for inference (generation, or the frozen regression
    model of diffusion training).

    Loads the model file of the newest complete save (see ``_newest_model_file``); the
    training-state file is not loaded.

    Raises FileNotFoundError when ``path`` has no model file: running with the initial random
    weights instead would produce plausible-looking but meaningless output.
    """
    model = _unwrap_model(model)
    file_name = _newest_model_file(path, model.__class__.__name__)
    if not Path(file_name).is_file():
        raise FileNotFoundError(f"No model file {model.__class__.__name__}.0.*.pt in {path}")
    model.load_state_dict(
        match_group_norm_layout(torch.load(file_name, map_location=device), model)
    )
    checkpoint_logging.success(f"Loaded model state dictionary {file_name} to device {device}")


def read_model_args(path: str) -> Dict[str, Any]:
    """The constructor arguments a trained model was built with (``model_args.json`` in its
    checkpoint directory ``path``)."""
    file_name = os.path.join(path, "model_args.json")
    if not os.path.isfile(file_name):
        raise FileNotFoundError(f"Missing config file at '{file_name}'.")
    with open(file_name, "r") as f:
        return json.load(f)


def load_trained_model(
    model_class: type,
    path: str,
    model_args: Dict[str, Any],
    device: Union[str, torch.device],
) -> torch.nn.Module:
    """``model_class(**model_args)`` with the trained weights of the checkpoint directory ``path``
    (see ``load_inference_weights``), in eval mode on ``device``; channels_last when it uses apex
    GroupNorm (``model_args["use_apex_gn"]``)."""
    model = model_class(**model_args)
    load_inference_weights(path, model, device)
    model = model.eval().to(device)
    if model_args.get("use_apex_gn", False):
        model = model.to(memory_format=torch.channels_last)
    return model
