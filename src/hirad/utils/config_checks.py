"""Consistency checks between config flags that must agree, run when training or generation starts.

A mismatch used to surface only at the first training step or generated sample (after building the
dataset and model) with an error that did not name the cause, or was silently ignored. Each check
function raises ``ValueError`` listing every error it finds and returns warnings for settings that
are only ignored (the caller logs them).
"""
from typing import Dict, List, Mapping

DIFFUSION_MODELS = ("diffusion", "patched_diffusion")


def date_embedding_channels(n_month_hour_channels: int) -> int:
    """Channels of the date embedding (``make_time_grids``): sin and cos of the hour and the month at
    ``n_month_hour_channels // 2`` frequencies each."""
    return 2 * n_month_hour_channels


def network_input_channels(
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
) -> int:
    """Conditioning channels the network receives (``img_in_channels``; the noisy target's
    channels are added by the network wrapper): low-res input, static fields, date embedding,
    [regression mean], [previous-HR history], [the input and static fields again, interpolated to
    the full domain, with patching], positional grid embedding, [lead-time embedding]."""
    channels = n_input + n_static + n_date
    if hr_mean:
        channels += n_output
    if prev_hr:
        channels += n_output
    if patching:
        channels += n_input + n_static
    return channels + n_grid + n_lead_time


def _raise(errors: List[str], what: str) -> None:
    if errors:
        raise ValueError(f"Inconsistent {what} config:\n  - " + "\n  - ".join(errors))


def check_training_config(cfg: Mapping) -> List[str]:
    """Check the training entry config (dataset, model and training groups) before anything is built."""
    dataset, model, training = cfg["dataset"], cfg["model"], cfg["training"]
    model_args = model.get("model_args") or {}
    is_diffusion = model["name"] in DIFFUSION_MODELS
    lead_time_mode = bool(model_args.get("lead_time_mode", False))
    provides_lead_time = bool(dataset.get("provide_lead_time", False))
    uses_history = bool(model.get("prev_hr_conditioning", False)) and is_diffusion
    provides_history = bool(dataset.get("provide_prev_target", False))
    errors, warnings = [], []

    if lead_time_mode and not provides_lead_time:
        errors.append("model.model_args.lead_time_mode is True but dataset.provide_lead_time is False: "
                      "the model needs the lead time of every sample")
    if provides_lead_time and not lead_time_mode:
        warnings.append("dataset.provide_lead_time is True but model.model_args.lead_time_mode is False: "
                        "the lead time is read and ignored")
    if uses_history and not provides_history:
        errors.append("model.prev_hr_conditioning is True but dataset.provide_prev_target is False: "
                      "the model needs the previous high-res field of every sample")
    if provides_history and not uses_history:
        warnings.append("dataset.provide_prev_target is True but the model does not use the previous "
                        "high-res field (prev_hr_conditioning is off or the model is the regression): "
                        "it is read for every sample and thrown away")
    if is_diffusion and not training.get("io", {}).get("regression_checkpoint_path"):
        errors.append(f"model {model['name']} learns the residual of a regression model: set "
                      "training.io.regression_checkpoint_path")
    if (training.get("hp", {}).get("prev_hr_dropout_prob") or 0) > 0 and not uses_history:
        warnings.append("training.hp.prev_hr_dropout_prob is set but the model does not use the previous "
                        "high-res field: it is ignored")
    _raise(errors, "training")
    return warnings


def check_generation_config(
    generation: Mapping,
    *,
    provides_lead_time: bool,
    provides_prev_target: bool,
    checkpoints: Dict[str, Mapping] = None,
    expected_input_channels: Dict[str, int] = None,
) -> List[str]:
    """Check the generation config against the dataset and the checkpoints' ``model_args.json``.

    ``checkpoints`` and ``expected_input_channels`` are keyed by model ("regression", "diffusion");
    the expected channels are what this config and dataset produce (``network_input_channels``).
    """
    errors, warnings = [], []
    prev_hr = bool(generation.get("prev_hr_conditioning", False))
    if generation.get("rollout", False) and not prev_hr:
        errors.append("generation.rollout is True but generation.prev_hr_conditioning is False: "
                      "there is no history to roll out")
    if prev_hr and generation.get("history_source", "rollout") == "teacher_forced" and not provides_prev_target:
        errors.append("generation.history_source is 'teacher_forced' but dataset.provide_prev_target is "
                      "False: the ground-truth previous field is not available (the empty no-history "
                      "field would be used instead)")
    for name, model_args in (checkpoints or {}).items():
        lead_time_mode = bool(model_args.get("lead_time_mode", False))
        if lead_time_mode and not provides_lead_time:
            errors.append(f"the {name} checkpoint was trained with lead_time_mode but "
                          "dataset.provide_lead_time is False")
        if provides_lead_time and not lead_time_mode:
            warnings.append(f"dataset.provide_lead_time is True but the {name} checkpoint does not use "
                            "the lead time: it is ignored")
        expected = (expected_input_channels or {}).get(name)
        trained = model_args.get("img_in_channels")
        if expected is not None and trained is not None and expected != trained:
            errors.append(f"the {name} checkpoint was trained with {trained} input channels but this config "
                          f"produces {expected}: check the dataset channels (input, static, "
                          "n_month_hour_channels) and generation.hr_mean_conditioning, "
                          "prev_hr_conditioning and patching against the model's training config")
    _raise(errors, "generation")
    return warnings
