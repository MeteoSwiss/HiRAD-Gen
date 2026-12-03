"""data_spec.json: what it records from a dataset, how two specs are compared, the files."""

import copy
import json

import numpy as np
import pytest
import torch

from hirad.datasets.data_spec import (
    DATA_SPEC_FILE,
    build_data_spec,
    checkpoint_data_differences,
    data_spec_differences,
    raise_if_different,
    read_data_spec,
    write_data_spec,
)
from tests.datasets.test_anemoi_datasets import (  # noqa: F401 (fixtures)
    FORECAST_TARGET_HOURS,
    HOURS_DAY1,
    INPUT_NAMES,
    INPUT_VARS,
    make_analysis_dataset,
    make_forecast_dataset,
)

TP_BOX_COX = dict(
    transform_channels=["tp-box_cox_025"],
    transform_input_means={"tp-box_cox_025": -3.8}, transform_input_stdevs={"tp-box_cox_025": 0.2},
    transform_output_means={"tp-box_cox_025": -3.9}, transform_output_stdevs={"tp-box_cox_025": 0.19},
)


@pytest.fixture
def analysis(make_analysis_dataset):
    ds, _ = make_analysis_dataset(HOURS_DAY1, HOURS_DAY1, start_date="2020-01-01", end_date="2020-01-01T05:00",
                                  **TP_BOX_COX)
    return ds, build_data_spec(ds, source="test")


class TestBuild:
    def test_records_channels_normalization_and_grid(self, analysis):
        ds, spec = analysis
        assert spec["source"] == "test" and spec["real_target"] is False
        assert spec["input_channels"] == INPUT_NAMES
        assert spec["output_channels"] == spec["target_channels"] == ["2t", "tp"]
        assert spec["static_channels"] == [] and spec["static_mean"] is None
        assert spec["transforms"] == ["tp-box_cox_025"]
        # The statistics the run normalizes with: tp's are the Box-Cox ones from the config.
        assert spec["output_mean"] == [float(v) for v in ds.output_mean]
        assert spec["output_mean"][1] == pytest.approx(-3.9) and spec["output_std"][1] == pytest.approx(0.19)
        assert spec["input_mean"] == [float(v) for v in ds.input_mean]
        assert spec["image_shape"] == list(ds.image_shape())
        assert spec["trim_edge"] == 0 and spec["n_month_hour_channels"] == 4

    def test_survives_json(self, analysis):
        _, spec = analysis
        assert json.loads(json.dumps(spec)) == spec

    def test_statistics_on_the_device_give_the_same_data(self, analysis):
        ds, spec = analysis
        ds.stats_to_torch(device=torch.device("cpu"), dtype=torch.float32)
        assert data_spec_differences(spec, build_data_spec(ds, source="test")) == []

    def test_forecast_statistics_in_channel_order(self, make_forecast_dataset):
        """The trajectory store's statistics are in its native order; the spec records them in
        input channel order, as they are applied."""
        ds, stores = make_forecast_dataset(FORECAST_TARGET_HOURS, start_date="2020-01-01T00:00",
                                           end_date="2020-01-01T12:00")
        order = [INPUT_VARS.index(name) for name in INPUT_NAMES]
        spec = build_data_spec(ds, source="test")
        assert spec["input_channels"] == INPUT_NAMES
        assert spec["input_mean"] == [float(v) for v in stores["input"].statistics["mean"][order]]


class TestDifferences:
    def test_none_for_the_same_data(self, analysis):
        _, spec = analysis
        assert data_spec_differences(spec, copy.deepcopy(spec)) == []

    def test_statistic_names_the_channel_and_both_values(self, analysis):
        _, trained = analysis
        given = copy.deepcopy(trained)
        given["output_mean"][1] = -3.8121
        assert data_spec_differences(trained, given) == [
            f"output_mean of tp: trained with {trained['output_mean'][1]!r}, given -3.8121"]

    def test_recomputed_statistics_within_tolerance_are_the_same(self, analysis):
        _, trained = analysis
        given = copy.deepcopy(trained)
        given["input_std"] = [v * (1 + 1e-9) for v in given["input_std"]]
        assert data_spec_differences(trained, given) == []

    def test_other_channel_order(self, analysis):
        _, trained = analysis
        given = copy.deepcopy(trained)
        given["input_channels"] = trained["input_channels"][::-1]
        [difference] = data_spec_differences(trained, given)
        assert difference.startswith("input_channels: trained with")

    def test_other_grid_and_date_embedding(self, analysis):
        _, trained = analysis
        given = dict(trained, trim_edge=41, n_month_hour_channels=0)
        assert data_spec_differences(trained, given) == [
            "trim_edge: trained with 0, given 41", "n_month_hour_channels: trained with 4, given 0"]

    def test_source_and_format_are_not_compared(self, analysis):
        _, trained = analysis
        assert data_spec_differences(trained, dict(trained, source="other", format=2)) == []

    def test_fields_the_trained_spec_lacks_are_not_compared(self, analysis):
        _, given = analysis
        trained = {key: value for key, value in given.items() if key != "static_mean"}
        assert data_spec_differences(trained, dict(given, static_mean=[1.0])) == []


class TestFiles:
    def test_write_then_read(self, analysis, tmp_path):
        _, spec = analysis
        write_data_spec(str(tmp_path), spec)
        assert read_data_spec(str(tmp_path)) == spec
        assert [p.name for p in tmp_path.iterdir()] == [DATA_SPEC_FILE]
        assert checkpoint_data_differences(str(tmp_path), spec) == []

    def test_checkpoint_without_data_spec(self, analysis, tmp_path):
        _, spec = analysis
        assert read_data_spec(str(tmp_path)) is None
        assert checkpoint_data_differences(str(tmp_path), spec) is None

    def test_raise_if_different(self):
        raise_if_different(None, "a checkpoint")
        raise_if_different([], "a checkpoint")
        with pytest.raises(ValueError, match=r"data the regression checkpoint was trained on:\n  - a\n  - b$"):
            raise_if_different(["a", "b"], "the regression checkpoint")
