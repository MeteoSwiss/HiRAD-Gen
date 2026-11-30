import pytest

from hirad.utils.config_checks import (
    check_generation_config,
    check_training_config,
    date_embedding_channels,
    network_input_channels,
)


def _training_cfg(model="patched_diffusion", lead_time_mode=False, provide_lead_time=False,
                  prev_hr_conditioning=False, provide_prev_target=False, regression_path="/reg",
                  prev_hr_dropout_prob=None):
    return {
        "dataset": {"provide_lead_time": provide_lead_time, "provide_prev_target": provide_prev_target},
        "model": {"name": model, "prev_hr_conditioning": prev_hr_conditioning,
                  "model_args": {"lead_time_mode": lead_time_mode}},
        "training": {"io": {"regression_checkpoint_path": regression_path},
                     "hp": {"prev_hr_dropout_prob": prev_hr_dropout_prob}},
    }


class TestTrainingChecks:
    def test_consistent_configs_pass_silently(self):
        assert check_training_config(_training_cfg()) == []
        assert check_training_config(_training_cfg(model="regression", regression_path=None)) == []
        assert check_training_config(_training_cfg(lead_time_mode=True, provide_lead_time=True)) == []
        assert check_training_config(_training_cfg(prev_hr_conditioning=True, provide_prev_target=True,
                                                   prev_hr_dropout_prob=0.25)) == []

    def test_lead_time_mode_without_lead_time_in_the_dataset(self):  # 1
        with pytest.raises(ValueError, match="lead_time_mode is True but dataset.provide_lead_time is False"):
            check_training_config(_training_cfg(lead_time_mode=True))

    def test_lead_time_in_the_dataset_without_lead_time_mode(self):  # 2
        [warning] = check_training_config(_training_cfg(provide_lead_time=True))
        assert "read and ignored" in warning

    def test_history_without_previous_target_in_the_dataset(self):  # 3
        with pytest.raises(ValueError, match="prev_hr_conditioning is True but dataset.provide_prev_target"):
            check_training_config(_training_cfg(prev_hr_conditioning=True))

    @pytest.mark.parametrize("model", ["patched_diffusion", "regression"])
    def test_previous_target_in_the_dataset_without_history(self, model):  # 4
        cfg = _training_cfg(model=model, provide_prev_target=True, prev_hr_conditioning=model == "regression")
        [warning] = check_training_config(cfg)
        assert "thrown away" in warning

    @pytest.mark.parametrize("model", ["diffusion", "patched_diffusion"])
    def test_diffusion_without_regression_checkpoint(self, model):  # 5
        with pytest.raises(ValueError, match="regression_checkpoint_path"):
            check_training_config(_training_cfg(model=model, regression_path=None))

    def test_history_dropout_without_history(self):  # 6
        [warning] = check_training_config(_training_cfg(prev_hr_dropout_prob=0.25))
        assert "prev_hr_dropout_prob" in warning

    def test_every_error_is_reported_at_once(self):
        with pytest.raises(ValueError) as error:
            check_training_config(_training_cfg(lead_time_mode=True, prev_hr_conditioning=True, regression_path=None))
        assert str(error.value).count("\n  - ") == 3


def _check_generation(generation=None, provides_lead_time=False, provides_prev_target=False,
                      checkpoints=None, expected=None):
    return check_generation_config(generation or {}, provides_lead_time=provides_lead_time,
                                   provides_prev_target=provides_prev_target,
                                   checkpoints=checkpoints, expected_input_channels=expected)


class TestGenerationChecks:
    def test_consistent_config_passes_silently(self):
        checkpoints = {"regression": {"img_in_channels": 26}, "diffusion": {"img_in_channels": 140}}
        assert _check_generation(checkpoints=checkpoints, expected={"regression": 26, "diffusion": 140}) == []
        assert _check_generation({"prev_hr_conditioning": True, "rollout": True}) == []
        assert _check_generation({"prev_hr_conditioning": True, "history_source": "teacher_forced"},
                                 provides_prev_target=True) == []

    def test_channel_count_differs_from_the_checkpoint(self):  # 7
        with pytest.raises(ValueError, match="diffusion checkpoint was trained with 140 input channels but this config produces 136"):
            _check_generation(checkpoints={"diffusion": {"img_in_channels": 140}}, expected={"diffusion": 136})

    def test_lead_time_checkpoint_without_lead_time_in_the_dataset(self):  # 8
        with pytest.raises(ValueError, match="regression checkpoint was trained with lead_time_mode"):
            _check_generation(checkpoints={"regression": {"lead_time_mode": True}})
        [warning] = _check_generation(provides_lead_time=True, checkpoints={"diffusion": {}})
        assert "diffusion checkpoint does not use the lead time" in warning

    def test_teacher_forcing_without_previous_target(self):  # 9
        with pytest.raises(ValueError, match="teacher_forced"):
            _check_generation({"prev_hr_conditioning": True, "history_source": "teacher_forced"})

    def test_rollout_without_history(self):  # 10
        with pytest.raises(ValueError, match="rollout is True but generation.prev_hr_conditioning is False"):
            _check_generation({"rollout": True})


class TestChannelCount:
    def test_production_era_real(self):
        """era_real: 13 inputs, 1 static (FIS), n_month_hour_channels 4, 4 outputs. The regression
        checkpoint has 26 input channels, the patched diffusion (hr_mean, 100 grid channels) 140."""
        n_date = date_embedding_channels(4)
        common = dict(n_input=13, n_static=1, n_output=4, n_date=n_date)
        assert network_input_channels(**common, hr_mean=False, prev_hr=False, patching=False,
                                      n_grid=4, n_lead_time=0) == 26
        assert network_input_channels(**common, hr_mean=True, prev_hr=False, patching=True,
                                      n_grid=100, n_lead_time=0) == 140
        assert network_input_channels(**common, hr_mean=True, prev_hr=True, patching=True,
                                      n_grid=100, n_lead_time=0) == 144  # era_real_tc
