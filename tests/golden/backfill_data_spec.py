"""Backfill data_spec.json into the production checkpoint directories, from the golden registry.

The original training configs were lost, so the registry is the record of the data each production
checkpoint was trained on. For every setup and model, the data spec is built from the registry's
training stage for that model (its generation stage when the registry has none), and the setup's
generation stage must run on the same data. Setups with ``backfill_data_spec: false`` are skipped.
Then every production generation config (conf/generate_*.yaml) is checked against the data specs of
the checkpoints it loads.

    python -m tests.golden.backfill_data_spec --out DIR            # report, specs to DIR
    python -m tests.golden.backfill_data_spec --out DIR --write    # also write them

``--write`` writes a spec only into a checkpoint directory without one; an existing spec is never
overwritten, only compared. Exits non-zero when anything differs or cannot be built.
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from hirad.datasets.data_spec import build_data_spec, data_spec_differences, read_data_spec, write_data_spec
from hirad.datasets.dataset import _build_dataset

from .capture import CONFIG_DIR, DEFAULT_REGISTRY, generate_argv, load_registry, train_argv

MODELS = ("regression", "diffusion")
CHECKPOINT_KEYS = {"regression": "reg_ckpt_path", "diffusion": "res_ckpt_path"}
# Keys init_train_valid_datasets_from_config removes before building the training dataset.
VALIDATION_KEYS = ("validation", "validation_start_date", "validation_end_date")


def _data_spec(config_name, argv=()):
    """The data spec of an entry config with the Hydra overrides of an entry point's ``argv``
    (no script name, --config-*, hydra.*), and the composed config."""
    overrides = [a for a in argv[1:] if not a.startswith("--") and not a.startswith("hydra.")]
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.2"):
        cfg = compose(config_name=config_name, overrides=overrides)
    dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    for key in VALIDATION_KEYS:
        dataset_cfg.pop(key, None)
    return build_data_spec(_build_dataset(dataset_cfg), source=""), cfg


def _report(label, differences=()):
    print(f"  {label}")
    for difference in differences:
        print(f"      {difference}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--out", type=Path, required=True, help="directory for the backfilled specs")
    parser.add_argument("--write", action="store_true", help="write them into the checkpoint directories")
    args = parser.parse_args()
    registry = load_registry(args.registry)
    common = registry["common"]
    args.out.mkdir(parents=True, exist_ok=True)
    backfilled, skipped, problems = {}, set(), 0
    here = Path(".")

    for setup_name, setup in registry["setups"].items():
        print(f"== {setup_name}")
        if not setup.get("backfill_data_spec", True):
            skipped.update(os.path.normpath(path) for path in setup["checkpoints"].values())
            _report("skipped (backfill_data_spec: false in the registry)")
            continue
        generate_config = setup["generate"]["config"]
        generation, _ = _data_spec(generate_config, generate_argv(setup, common, here))
        for model in MODELS:
            path = os.path.normpath(setup["checkpoints"][model])
            train = setup.get("train", {}).get(model)
            if train:
                config, stage = train["config"], "training"
                spec, _ = _data_spec(config, train_argv(setup, common, model, here))
            else:
                config, stage, spec = generate_config, "generation", dict(generation)
            spec["source"] = (f"backfilled from tests/golden/registry.yaml: setup {setup_name}, {stage} "
                              f"config {config}, confidence {setup.get('confidence', 'unknown')}")
            differences = data_spec_differences(spec, generation)
            if path in backfilled:
                differences += [f"other setup: {d}" for d in data_spec_differences(backfilled[path], spec)]
            if differences:
                problems += 1
                _report(f"{model} {path}: the setup's stages run on different data, not written", differences)
                continue
            backfilled[path] = spec
            with open(args.out / f"{setup_name}.{model}.json", "w") as f:
                json.dump(spec, f, indent=1)
            existing = read_data_spec(path)
            if existing is not None:
                differences = data_spec_differences(existing, spec)
                problems += bool(differences)
                _report(f"{model} {path}: has a data spec, " + ("it differs" if differences else "the same data"),
                        differences)
            elif args.write:
                write_data_spec(path, spec)
                _report(f"{model} {path}: written ({stage} config {config})")
            else:
                _report(f"{model} {path}: to write ({stage} config {config})")

    print("== production generation configs")
    for config_file in sorted(CONFIG_DIR.glob("generate_*.yaml")):
        try:
            given, cfg = _data_spec(config_file.stem)
        except Exception:
            problems += 1
            _report(f"{config_file.stem}: cannot build its dataset", traceback.format_exc().splitlines()[-1:])
            continue
        for model in MODELS:
            path = os.path.normpath(cfg.generation.io[CHECKPOINT_KEYS[model]])
            trained = read_data_spec(path) or backfilled.get(path)
            if trained is None:
                problems += path not in skipped
                _report(f"{config_file.stem} {model}: no data spec ({path})")
                continue
            differences = data_spec_differences(trained, given)
            problems += bool(differences)
            _report(f"{config_file.stem} {model}: " + ("differs" if differences else "OK"), differences)

    print(f"\n{problems} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
