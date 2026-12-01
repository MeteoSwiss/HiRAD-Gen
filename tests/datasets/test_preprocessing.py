"""The shared preprocessing gives the same tensors as the code it replaced in training
(TrainingManagerCorrDiff) and generation (generate.py): same values, dtype, shape and strides."""

from functools import partial
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from hirad.datasets import preprocessing
from hirad.datasets.anemoi_dataset import AnemoiDataset
from hirad.datasets.preprocessing import Preprocessor, RawBatch, dataset_to_device, unpack_batch
from hirad.training.training_manager import TrainingManagerCorrDiff
from hirad.utils.dataset_utils import GridData, regrid_icon_to_rotlatlon

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
B, C_IN, C_OUT, C_STATIC = 2, 3, 2, 2
H, W, TRIM = 12, 20, 2
N_INPUT_POINTS, N_ICON = 400, 300
DATES = ["20240101-1800", "20240702-0600"]


class _Dataset(AnemoiDataset):
    """AnemoiDataset on small synthetic grids; normalization (with a Box-Cox channel), the
    interpolator (float64 weights) and the date embedding are the real ones."""

    def __init__(self, *, real, n_month_hour=4, lead=False, prev=False, static_numpy=False):
        rng = np.random.default_rng(0)
        self.real_target = real
        self.trim_edge = TRIM if real else 0
        self._n_month_hour_channels = n_month_hour
        self.provides_lead_time = lead
        self.provides_prev_target = prev
        grid_lon, grid_lat = np.meshgrid(np.linspace(-0.8, 0.8, W), np.linspace(-0.8, 0.8, H))
        # Input points over [-1, 1]^2 with its corners, so the model grid is inside their hull.
        lon = np.concatenate([[-1, -1, 1, 1], rng.uniform(-1, 1, N_INPUT_POINTS - 4)])
        lat = np.concatenate([[-1, 1, -1, 1], rng.uniform(-1, 1, N_INPUT_POINTS - 4)])
        self.interpolator = GridData(lon, lat, grid_lon.ravel(), grid_lat.ravel())
        self.input_mean, self.input_std = rng.normal(size=C_IN), rng.uniform(0.5, 2, C_IN)
        self.output_mean, self.output_std = rng.normal(size=C_OUT), rng.uniform(0.5, 2, C_OUT)
        self.input_transforms = {0: lambda x: self.box_cox_transform(x, 0.25)}
        self.output_transforms = {1: lambda x: self.box_cox_transform(x, 0.25)}
        static = rng.normal(size=(C_STATIC, H, W))  # float64, like era_real's regridded static fields
        self.static_data_normalized = static if static_numpy else torch.from_numpy(static)
        n_grid = (H + 2 * TRIM) * (W + 2 * TRIM)
        weights = rng.uniform(size=(n_grid, 3))
        self.regrid_indices_real = torch.from_numpy(rng.integers(0, N_ICON, size=(n_grid, 3)))
        self.regrid_weights_real = torch.from_numpy(weights / weights.sum(axis=1, keepdims=True))

    def image_shape(self):
        return (H, W)


@pytest.fixture(autouse=True)
def small_regrid(monkeypatch):
    """regrid_icon_to_rotlatlon onto the small test grid (its default is the 786x1170 real grid)."""
    monkeypatch.setattr(preprocessing, "regrid_icon_to_rotlatlon",
                        partial(regrid_icon_to_rotlatlon, nx=W + 2 * TRIM, ny=H + 2 * TRIM))


def _dataset(real, dtype=torch.float32, **kwargs):
    ds = _Dataset(real=real, **kwargs)
    dataset_to_device(ds, DEVICE, dtype, real)
    return ds


def _batch(ds, seed=1):
    """A collated batch as the data loader returns it."""
    gen = torch.Generator().manual_seed(seed)
    n_target = N_ICON if ds.real_target else H * W
    batch = [torch.rand(B, C_OUT, n_target, generator=gen), torch.rand(B, C_IN, N_INPUT_POINTS, generator=gen), DATES]
    if ds.provides_lead_time:
        batch.append(torch.tensor([3, 7]))
    if ds.provides_prev_target:
        batch += [torch.rand(B, C_OUT, n_target, generator=gen), torch.tensor([1, 0])]
    return batch


def _assert_same(new, old):
    if old is None:
        assert new is None
        return
    assert (new.dtype, new.shape, new.stride(), new.device) == (old.dtype, old.shape, old.stride(), old.device)
    assert torch.equal(new, old)


# ---- The code this module replaced (38175cb), with the regrid looked up in the module --------


def _old_memory_format(x, device, dtype, use_apex_gn):
    if use_apex_gn:
        return x.to(device, dtype=dtype, non_blocking=True).to(memory_format=torch.channels_last)
    return x.to(device).to(dtype).contiguous()


def _old_training_batch(batch, ds, device, dtype, is_real_target, use_apex_gn, n_month_hour_channels):
    img_clean, img_lr, *rest = batch
    prev_target = None
    has_prev = None
    if getattr(ds, "provides_prev_target", False):
        has_prev = rest[-1].to(device)
        prev_target = rest[-2]
        rest = rest[:-2]
    lead_time_label = None
    if getattr(ds, "provides_lead_time", False):
        lead_time_label = rest[-1].to(device)
        rest = rest[:-1]
    date_str = rest

    img_lr = ds.interpolator(img_lr.to(device, dtype=dtype)).reshape(*img_lr.shape[:-1], *ds.image_shape()).flip(-2)
    img_lr = ds.normalize_input(img_lr)

    def hr_target(img):
        if is_real_target:
            img = preprocessing.regrid_icon_to_rotlatlon(
                img.to(device, dtype=dtype), ds.regrid_indices_real, ds.regrid_weights_real)
            if ds.trim_edge > 0:
                img = img[:, :, ds.trim_edge:-ds.trim_edge, ds.trim_edge:-ds.trim_edge]
            img = img.flip(-2)
        else:
            img = img.to(device, dtype=dtype)
            img = img.reshape(*img.shape[:-1], *ds.image_shape()).flip(-2)
        return ds.normalize_output(img)

    img_clean = hr_target(img_clean)
    prev_hr = hr_target(prev_target) if prev_target is not None else None
    date_embedding = None
    if n_month_hour_channels > 0:
        date_embedding = ds.make_time_grids(*date_str, device, dtype=dtype)
    img_clean = _old_memory_format(img_clean, device, dtype, use_apex_gn)
    img_lr = _old_memory_format(img_lr, device, dtype, use_apex_gn)
    if prev_hr is not None:
        prev_hr = _old_memory_format(prev_hr, device, dtype, use_apex_gn)
    return img_clean, img_lr, date_embedding, lead_time_label, prev_hr, has_prev


def _old_static(ds, device, dtype, use_apex_gn):
    static_channels = ds.get_static_data()
    if static_channels is not None:
        if isinstance(static_channels, np.ndarray):
            static_channels = torch.from_numpy(static_channels)
        static_channels = _old_memory_format(static_channels[None, ::].flip(-2), device, dtype, use_apex_gn)
    return static_channels


def _old_generation_step(batch, ds, device, is_real_target, use_apex_gn):
    """generate.py's per-step preprocessing (input_dtype is float32 there), teacher-forced history."""
    input_dtype = torch.float32
    image_tar, image_lr, *rest = batch
    prev_target_raw = None
    if getattr(ds, "provides_prev_target", False):
        prev_target_raw = rest[-2]
        rest = rest[:-2]
    if getattr(ds, "provides_lead_time", False):
        lead_time_label = rest[-1].to(device).contiguous()
        date_str = rest[:-1]
    else:
        lead_time_label = None
        date_str = rest
    if is_real_target:
        image_tar = preprocessing.regrid_icon_to_rotlatlon(
            image_tar.to(device, dtype=input_dtype), ds.regrid_indices_real, ds.regrid_weights_real)
        if ds.trim_edge > 0:
            image_tar = image_tar[:, :, ds.trim_edge:-ds.trim_edge, ds.trim_edge:-ds.trim_edge]
    else:
        image_tar = image_tar.reshape(*image_tar.shape[:-1], *ds.image_shape())
    image_lr = ds.interpolator(image_lr.to(device, dtype=input_dtype)).reshape(*image_lr.shape[:-1], *ds.image_shape()).flip(-2)
    image_lr = ds.normalize_input(image_lr)
    if use_apex_gn:
        image_lr = image_lr.to(memory_format=torch.channels_last)
    date_embedding = None
    if ds._n_month_hour_channels:
        date_embedding = ds.make_time_grids(*date_str, device, dtype=input_dtype)
    prev_hr = None
    if prev_target_raw is not None:
        if is_real_target:
            ph = preprocessing.regrid_icon_to_rotlatlon(
                prev_target_raw.to(device, dtype=input_dtype), ds.regrid_indices_real, ds.regrid_weights_real)
            if ds.trim_edge > 0:
                ph = ph[:, :, ds.trim_edge:-ds.trim_edge, ds.trim_edge:-ds.trim_edge]
            ph = ph.flip(-2)
        else:
            ph = prev_target_raw.to(device, dtype=input_dtype)
            ph = ph.reshape(*ph.shape[:-1], *ds.image_shape()).flip(-2)
        prev_hr = ds.normalize_output(ph)
        if use_apex_gn:
            prev_hr = prev_hr.to(memory_format=torch.channels_last)
    return image_tar, image_lr, date_embedding, lead_time_label, prev_hr


def _old_generation_static(ds, device, use_apex_gn):
    static_channels = ds.get_static_data()
    if static_channels is not None:
        static_channels = _old_memory_format(static_channels[None, ::].flip(-2), device, torch.float32, use_apex_gn)
    return static_channels


# ---- The new code, called as training and generate.py call it -------------------------------


def _manager(ds, dtype, real, use_apex_gn, n_month_hour_channels):
    dist = MagicMock()
    dist.device = DEVICE
    return TrainingManagerCorrDiff(
        dist=dist, logger=MagicMock(), dataset=ds, input_dtype=dtype, img_shape=ds.image_shape(),
        n_month_hour_channels=n_month_hour_channels, fp16=dtype == torch.float16, profile_mode=False,
        enable_amp=False, amp_dtype=torch.bfloat16, use_apex_gn=use_apex_gn, is_real_target=real,
        songunet_checkpoint_level=0, use_patching=False, hr_mean_conditioning=False,
        prev_hr_conditioning=False, logging_method=None,
    )


def _new_generation_step(batch, ds, real, use_apex_gn):
    prep = Preprocessor(ds, DEVICE, torch.float32, real_target=real, channels_last=use_apex_gn,
                        date_embedding=bool(ds._n_month_hour_channels))
    raw = unpack_batch(batch, ds)
    lead_time_label = raw.lead_time_label.to(DEVICE) if raw.lead_time_label is not None else None
    prev_hr = prep.target(raw.prev_target) if raw.prev_target is not None else None
    return (prep.target_on_grid(raw.target), prep.input(raw.input, cast=False),
            prep.date_embedding(raw.date_info), lead_time_label, prev_hr)


DTYPES = [torch.float32, torch.float16]


class TestSameAsTraining:
    @pytest.mark.parametrize("real", [False, True])
    @pytest.mark.parametrize("use_apex_gn", [False, True])
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("lead,prev,n_month_hour", [(False, False, 0), (True, True, 4), (False, True, 2)])
    def test_batch(self, real, use_apex_gn, dtype, lead, prev, n_month_hour):
        ds = _dataset(real, dtype, n_month_hour=n_month_hour, lead=lead, prev=prev)
        batch = _batch(ds)
        n_date = 2 * n_month_hour  # date_embedding_channels, as train.py passes it
        new = _manager(ds, dtype, real, use_apex_gn, n_date).load_and_preprocess_batch(iter([batch]))
        old = _old_training_batch(batch, ds, DEVICE, dtype, real, use_apex_gn, n_date)
        for new_field, old_field in zip(new, old, strict=True):
            _assert_same(new_field, old_field)

    @pytest.mark.parametrize("real", [False, True])
    @pytest.mark.parametrize("use_apex_gn", [False, True])
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("static_numpy", [False, True])
    def test_static(self, real, use_apex_gn, dtype, static_numpy):
        ds = _dataset(real, dtype, static_numpy=static_numpy)
        new = _manager(ds, dtype, real, use_apex_gn, 8).get_static_data()
        _assert_same(new, _old_static(ds, DEVICE, dtype, use_apex_gn))

    def test_no_static(self):
        ds = _dataset(False)
        ds.static_data_normalized = None
        assert _manager(ds, torch.float32, False, False, 8).get_static_data() is None


class TestSameAsGeneration:
    @pytest.mark.parametrize("real", [False, True])
    @pytest.mark.parametrize("use_apex_gn", [False, True])
    @pytest.mark.parametrize("lead,prev,n_month_hour", [(False, False, 0), (True, True, 4), (False, True, 2)])
    def test_step(self, real, use_apex_gn, lead, prev, n_month_hour):
        ds = _dataset(real, n_month_hour=n_month_hour, lead=lead, prev=prev)
        batch = _batch(ds)
        new = _new_generation_step(batch, ds, real, use_apex_gn)
        old = _old_generation_step(batch, ds, DEVICE, real, use_apex_gn)
        for new_field, old_field in zip(new, old, strict=True):
            _assert_same(new_field, old_field)

    def test_input_stays_float64_and_target_stays_on_the_cpu(self):
        ds = _dataset(False)
        image_tar, image_lr, *_ = _new_generation_step(_batch(ds), ds, False, False)
        assert image_lr.dtype == torch.float64  # the interpolation weights are float64
        assert image_tar.device.type == "cpu" and image_tar.dtype == torch.float32

    @pytest.mark.parametrize("real", [False, True])
    @pytest.mark.parametrize("use_apex_gn", [False, True])
    def test_static(self, real, use_apex_gn):
        ds = _dataset(real)
        prep = Preprocessor(ds, DEVICE, torch.float32, real_target=real, channels_last=use_apex_gn,
                            date_embedding=True)
        _assert_same(prep.static(), _old_generation_static(ds, DEVICE, use_apex_gn))


class TestOrder:
    """Each field's steps are not interchangeable, so the comparisons above would catch a reorder."""

    def test_interpolating_normalized_input_differs(self):
        ds = _dataset(False)
        prep = Preprocessor(ds, DEVICE, torch.float32, real_target=False, channels_last=False, date_embedding=False)
        img_lr = _batch(ds)[1].to(DEVICE)
        swapped = ds.interpolator(ds.normalize_input(img_lr)).reshape(B, C_IN, H, W).flip(-2)
        assert not torch.allclose(prep.input(img_lr), swapped.to(torch.float32))

    def test_normalizing_before_regridding_differs(self):
        ds = _dataset(True)
        prep = Preprocessor(ds, DEVICE, torch.float32, real_target=True, channels_last=False, date_embedding=False)
        target = _batch(ds)[0].to(DEVICE)
        swapped = preprocessing.regrid_icon_to_rotlatlon(
            ds.normalize_output(target), ds.regrid_indices_real, ds.regrid_weights_real)
        assert not torch.allclose(prep.target(target), swapped[..., TRIM:-TRIM, TRIM:-TRIM].flip(-2))

    @pytest.mark.parametrize("real", [False, True])
    def test_target_is_target_on_grid_with_flipped_rows(self, real):
        ds = _dataset(real)
        ds.output_mean, ds.output_std = torch.zeros_like(ds.output_mean), torch.ones_like(ds.output_std)
        ds.output_transforms = {}  # normalize_output is now the identity
        prep = Preprocessor(ds, DEVICE, torch.float32, real_target=real, channels_last=False, date_embedding=False)
        target = _batch(ds)[0]
        assert torch.equal(prep.target(target), prep.target_on_grid(target).to(DEVICE).flip(-2))


class TestUnpackBatch:
    @pytest.mark.parametrize("lead", [False, True])
    @pytest.mark.parametrize("prev", [False, True])
    def test_fields(self, lead, prev):
        ds = _Dataset(real=False, lead=lead, prev=prev)
        batch = _batch(ds)
        raw = unpack_batch(batch, ds)
        assert raw.target is batch[0] and raw.input is batch[1]
        assert raw.date_info == (DATES,)
        assert (raw.lead_time_label is batch[3]) if lead else raw.lead_time_label is None
        if prev:
            assert raw.prev_target is batch[-2] and raw.has_prev is batch[-1]
        else:
            assert raw.prev_target is None and raw.has_prev is None

    def test_date_info_with_several_fields_is_passed_on(self):
        ds = MagicMock(provides_lead_time=True, provides_prev_target=False)
        raw = unpack_batch(["target", "input", "hour", "month", "lead"], ds)
        assert raw == RawBatch("target", "input", ("hour", "month"), "lead")


class TestDatasetToDevice:
    @pytest.mark.parametrize("real", [False, True])
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_same_as_before(self, real, dtype):
        new, old = _Dataset(real=real), _Dataset(real=real)
        dataset_to_device(new, DEVICE, dtype, real)
        old.stats_to_torch(device=DEVICE, dtype=dtype)
        old.interpolator.to(device=DEVICE)
        if real:
            old.regrid_indices_real = old.regrid_indices_real.to(DEVICE)
            old.regrid_weights_real = old.regrid_weights_real.to(DEVICE, dtype=dtype)
        for name in ("input_mean", "input_std", "output_mean", "output_std", "regrid_indices_real", "regrid_weights_real"):
            _assert_same(getattr(new, name), getattr(old, name))
        for name in ("_lambda1", "_lambda2", "_lambda3", "_simplex_id"):
            _assert_same(getattr(new.interpolator, name), getattr(old.interpolator, name))
        assert new.interpolator._lambda1.dtype == torch.float64
