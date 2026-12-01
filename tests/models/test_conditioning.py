"""Conditioning assembly (hirad.models.conditioning).

The ``_old_*`` functions are the code the conditioning used to be built with in the losses, the
regression step and the sampler (commit 3129b72). The new functions must give the same tensors,
with the same memory layout (it decides which convolution kernels run).
"""
import pytest
import torch

from hirad.models.conditioning import (
    PREVIOUS_HR,
    block_offset,
    conditioning_blocks,
    date_embedding_channels,
    diffusion_conditioning,
    network_input_channels,
    regression_conditioning,
)
from hirad.utils.patching import GridPatching2D, RandomPatching2D

B, C_IN, C_STATIC, C_OUT, C_DATE, H, W = 2, 3, 1, 2, 4, 32, 48


def _date(date_embedding, like, use_apex_gn, batch):
    date_embedding = date_embedding[:, :, None, None].expand(*batch, *like.shape[2:])
    if use_apex_gn:
        return date_embedding.to(like.dtype, non_blocking=True).to(memory_format=torch.channels_last)
    return date_embedding.to(like.dtype, non_blocking=True).contiguous()


def _old_regression(y_lr, static_channels, date_embedding, use_apex_gn):
    """RegressionLoss, ResidualLoss's regression pass and regression_step."""
    if static_channels is not None:
        y_lr = torch.cat((y_lr, static_channels.expand(y_lr.shape[0], *static_channels.shape[1:])), dim=1)
    if date_embedding is not None:
        y_lr = torch.cat((y_lr, _date(date_embedding, y_lr, use_apex_gn, date_embedding.shape[:2])), dim=1)
    return y_lr


def _old_residual_loss(y_lr, img_lr, y_mean, static_channels, date_embedding, hist, patching, use_apex_gn):
    """ResidualLoss's diffusion conditioning (y_mean is None without hr_mean_conditioning)."""
    if y_mean is not None:
        y_lr = torch.cat((y_mean, y_lr), dim=1)
    if static_channels is not None:
        y_lr = torch.cat((y_lr, static_channels.expand(y_lr.shape[0], *static_channels.shape[1:])), dim=1)
    if patching:
        if static_channels is not None:
            img_lr = torch.cat((img_lr, static_channels.expand(img_lr.shape[0], *static_channels.shape[1:])), dim=1)
        if date_embedding is not None:
            img_lr = torch.cat((img_lr, _date(date_embedding, img_lr, use_apex_gn, date_embedding.shape[:2])), dim=1)
        if hist is not None:
            y_lr = torch.cat((y_lr, hist), dim=1)
        return patching.apply(input=y_lr, additional_input=img_lr)
    if date_embedding is not None:
        y_lr = torch.cat((y_lr, _date(date_embedding, y_lr, use_apex_gn, date_embedding.shape[:2])), dim=1)
    if hist is not None:
        y_lr = torch.cat((y_lr, hist), dim=1)
    return y_lr


def _old_sampler(img_lr, mean_hr, static_channels, date_embedding, prev_hr, patching, use_apex_gn):
    """stochastic_sampler's conditioning."""
    x_lr = img_lr
    if mean_hr is not None:
        x_lr = torch.cat((mean_hr.expand(x_lr.shape[0], -1, -1, -1), x_lr), dim=1)
    if static_channels is not None:
        x_lr = torch.cat((x_lr, static_channels.expand(img_lr.shape[0], -1, -1, -1)), dim=1)
    if patching:
        if static_channels is not None:
            img_lr = torch.cat((img_lr, static_channels.expand(img_lr.shape[0], *static_channels.shape[1:])), dim=1)
        if date_embedding is not None:
            batch = (img_lr.shape[0], date_embedding.shape[1])
            img_lr = torch.cat((img_lr, _date(date_embedding, img_lr, use_apex_gn, batch)), dim=1)
        if prev_hr is not None:
            x_lr = torch.cat((x_lr, prev_hr.expand(x_lr.shape[0], -1, -1, -1)), dim=1)
        return patching.apply(input=x_lr, additional_input=img_lr)
    if date_embedding is not None:
        x_lr = torch.cat((x_lr, _date(date_embedding, x_lr, use_apex_gn, (x_lr.shape[0], date_embedding.shape[1]))), dim=1)
    if prev_hr is not None:
        x_lr = torch.cat((x_lr, prev_hr.expand(x_lr.shape[0], -1, -1, -1)), dim=1)
    return x_lr


def _tensors(channels_last, batch=B, date_batch=None, mean_batch=None):
    """Inputs as the callers prepare them (img_lr, static and the HR fields channels-last with apex)."""
    g = torch.Generator().manual_seed(0)
    fmt = torch.channels_last if channels_last else torch.contiguous_format

    def field(n, c):
        return torch.randn(n, c, H, W, generator=g).to(memory_format=fmt)

    img_lr = field(batch, C_IN)
    static = field(1, C_STATIC)
    date = torch.randn(date_batch or batch, C_DATE, generator=g)
    hr_mean = field(mean_batch or batch, C_OUT)
    history = field(mean_batch or batch, C_OUT)
    return img_lr, static, date, hr_mean, history


def _assert_same(new, old):
    assert new.dtype == old.dtype and new.shape == old.shape
    assert new.stride() == old.stride()
    assert torch.equal(new, old)


OPTIONAL = [  # static, date
    (True, True), (True, False), (False, True), (False, False),
]


@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("use_static,use_date", OPTIONAL)
class TestSameAsBefore:
    def test_regression(self, channels_last, use_static, use_date):
        for batch in (B, 1):  # training, generation (regression_step)
            img_lr, static, date, _, _ = _tensors(channels_last, batch=batch)
            static, date = (static if use_static else None), (date if use_date else None)
            _assert_same(regression_conditioning(img_lr, static, date, channels_last),
                         _old_regression(img_lr, static, date, channels_last))

    @pytest.mark.parametrize("hr_mean,history", [(True, False), (False, False), (True, True)])
    @pytest.mark.parametrize("patched", [False, True])
    def test_diffusion_training(self, channels_last, use_static, use_date, hr_mean, history, patched):
        img_lr, static, date, mean, hist = _tensors(channels_last)
        static, date = (static if use_static else None), (date if use_date else None)
        mean, hist = (mean if hr_mean else None), (hist if history else None)
        # The loss slices the low-res input from the concatenation with the target.
        img_clean = torch.randn(B, C_OUT, H, W).to(
            memory_format=torch.channels_last if channels_last else torch.contiguous_format)
        y_lr = torch.cat((img_clean, img_lr), dim=1)[:, C_OUT:]
        patching = RandomPatching2D(img_shape=(H, W), patch_shape=(16, 16), patch_num=3) if patched else None
        new = diffusion_conditioning(y_lr, static, date, channels_last, hr_mean=mean, history=hist, patching=patching)
        _assert_same(new, _old_residual_loss(y_lr, img_lr, mean, static, date, hist, patching, channels_last))

    @pytest.mark.parametrize("hr_mean,history", [(True, False), (False, False), (True, True)])
    @pytest.mark.parametrize("patched", [False, True])
    def test_diffusion_generation(self, channels_last, use_static, use_date, hr_mean, history, patched):
        # The generator expands the low-res input to the seed batch; date, regression mean and
        # (without per-member history) the history have batch 1.
        img_lr, static, date, mean, hist = _tensors(channels_last, date_batch=1, mean_batch=1)
        static, date = (static if use_static else None), (date if use_date else None)
        mean, hist = (mean if hr_mean else None), (hist if history else None)
        patching = (GridPatching2D(img_shape=(H, W), patch_shape=(16, 16), overlap_pix=4, boundary_pix=2)
                    if patched else None)
        new = diffusion_conditioning(img_lr, static, date, channels_last, hr_mean=mean, history=hist, patching=patching)
        _assert_same(new, _old_sampler(img_lr, mean, static, date, hist, patching, channels_last))


class TestLayout:
    @pytest.mark.parametrize("hr_mean,prev_hr", [(False, False), (True, False), (True, True), (False, True)])
    @pytest.mark.parametrize("patched", [False, True])
    def test_blocks_describe_the_built_tensor(self, hr_mean, prev_hr, patched):
        """Each block filled with its own constant lands where conditioning_blocks says."""
        values = {"input": 1.0, "static": 2.0, "date": 3.0, "regression_mean": 4.0, PREVIOUS_HR: 5.0}

        def const(name, c):
            return torch.full((1, c, H, W), values[name])

        patching = GridPatching2D(img_shape=(H, W), patch_shape=(16, 16)) if patched else None
        built = diffusion_conditioning(
            const("input", C_IN), const("static", C_STATIC), torch.full((1, C_DATE), values["date"]),
            hr_mean=const("regression_mean", C_OUT) if hr_mean else None,
            history=const(PREVIOUS_HR, C_OUT) if prev_hr else None,
            patching=patching,
        )
        blocks = conditioning_blocks(C_IN, C_STATIC, C_OUT, C_DATE, hr_mean=hr_mean, prev_hr=prev_hr,
                                     patching=patched, n_grid=0, n_lead_time=0)
        assert built.shape[1] == sum(c for _, c in blocks)
        for name, channels in blocks:
            start = block_offset(blocks, name)
            expected = values[name.replace("_whole_domain", "")]
            torch.testing.assert_close(built[:, start:start + channels],
                                       torch.full_like(built[:, start:start + channels], expected))

    def test_regression_blocks(self):
        blocks = conditioning_blocks(C_IN, C_STATIC, C_OUT, C_DATE, hr_mean=False, prev_hr=False,
                                     patching=False, n_grid=4, n_lead_time=2)
        assert blocks == [("input", C_IN), ("static", C_STATIC), ("date", C_DATE),
                          ("positional_embedding", 4), ("lead_time_embedding", 2)]
        built = regression_conditioning(torch.zeros(1, C_IN, H, W), torch.zeros(1, C_STATIC, H, W),
                                        torch.zeros(1, C_DATE))
        assert built.shape[1] == C_IN + C_STATIC + C_DATE

    def test_missing_block(self):
        blocks = conditioning_blocks(C_IN, C_STATIC, C_OUT, C_DATE, hr_mean=False, prev_hr=False,
                                     patching=True, n_grid=4, n_lead_time=0)
        with pytest.raises(KeyError, match=PREVIOUS_HR):
            block_offset(blocks, PREVIOUS_HR)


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

    @pytest.mark.parametrize("patched", [False, True])
    def test_history_offset_as_before(self, patched):
        """create_model's former formula for the history block's offset in the conditioning."""
        n_date = date_embedding_channels(4)
        blocks = conditioning_blocks(13, 1, 4, n_date, hr_mean=True, prev_hr=True, patching=patched,
                                     n_grid=100, n_lead_time=0)
        assert block_offset(blocks, PREVIOUS_HR) == 4 + 13 + 1 + (0 if patched else n_date)


class TestGridChecks:
    def test_static_on_another_grid(self):
        """The sampler used to report this with mean_hr's shape, which failed without hr_mean."""
        img_lr = torch.zeros(1, C_IN, H, W)
        with pytest.raises(ValueError, match="static_channels and img_lr must have the same height and width"):
            diffusion_conditioning(img_lr, torch.zeros(1, C_STATIC, H, W + 1))
        with pytest.raises(ValueError, match="static_channels"):
            regression_conditioning(img_lr, torch.zeros(1, C_STATIC, H + 1, W))

    @pytest.mark.parametrize("name", ["hr_mean", "history"])
    def test_hr_fields_on_another_grid(self, name):
        img_lr = torch.zeros(1, C_IN, H, W)
        with pytest.raises(ValueError, match=f"{name} and img_lr"):
            diffusion_conditioning(img_lr, **{name: torch.zeros(1, C_OUT, H - 1, W)})
