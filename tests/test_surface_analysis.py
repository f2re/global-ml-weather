from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from global_weather.grid import unit_xyz
from global_weather.profile_physics import RD
from global_weather.surface_analysis import update


def sample(n=1):
    xyz = unit_xyz(np.zeros(4), np.array([0., 2., 7., 14.]))
    grid = SimpleNamespace(n_cells=len(xyz), xyz=xyz, tree=cKDTree(xyz))
    p = np.array([100000., 90000., 70000., 20000.])
    raw = np.full((12, n, 6), np.nan)
    normal = np.full_like(raw, np.nan)
    raw[-1, :, 0], normal[-1, :, 0] = 284., 280.
    raw[-1, :, 4], normal[-1, :, 4] = 100000., 100000.
    delta = np.zeros((len(xyz), len(p), 5), dtype=np.float32)
    delta[..., 1:4] = .2
    return dict(grid=grid, coords=np.zeros((n, 2)), pressure=p, above=np.ones(delta.shape[:2], bool),
                delta=delta, raw=raw, mask=np.isfinite(raw), normal=normal, supported=np.isfinite(normal))


def test_dry_thickness_and_two_horizontal_scales():
    args = sample()
    previous = args['delta'].copy()
    out, stats = update(**args)
    assert stats['stations'] == 1 and stats['moist'] == 0
    assert stats['affected'] == 9
    assert stats['max_gain'] == pytest.approx(.5)
    assert out[0, 0, 0] == pytest.approx(6 * np.tanh(4 / 12))
    assert out[0, 0, 4] == 0.
    z = np.log(100000 / 90000)
    phi = RD * 4 * .2 * (1 - np.exp(-z / .2))
    assert out[0, 1, 4] == pytest.approx(.5 * (1 - (z / 1.4)**2)**2 * 2400 * np.tanh(phi / 2400))
    assert out[0, 0, 0] > out[1, 0, 0] > out[2, 0, 0] > out[3, 0, 0] == 0.
    assert out[0, 0, 0] > out[0, 1, 0] > out[0, 2, 0] > out[0, 3, 0] == 0.
    np.testing.assert_array_equal(out[..., 1:4], previous[..., 1:4])
    np.testing.assert_array_equal(args['delta'], previous)
    assert out.dtype == previous.dtype


@pytest.mark.parametrize('ps', [95000., 105000.])
def test_pressure_departure_sign_and_vertical_masks(ps):
    args = sample()
    args['raw'][-1, 0, 0] = 280.
    args['raw'][-1, 0, 4] = ps
    args['above'][0, 2] = False
    args['delta'][0, 2, 4] = np.nan
    out, _ = update(**args)
    assert np.sign(out[0, 1, 4]) == np.sign(ps - 100000.)
    assert np.isnan(out[0, 2, 4])
    assert not out[..., 0].any()
    if ps < 100000.:
        assert not out[:, 0, 4].any()
    assert not out[:, -1, 4].any()


def test_dew_point_changes_thickness_only_when_supported():
    args = sample()
    args['raw'][-1, 0, 0] = 280.
    args['raw'][-1, 0, 1] = 275.
    args['normal'][-1, 0, 1] = 260.
    args['mask'][-1, 0, 1] = True
    dry, stats = update(**args)
    assert stats['moist'] == 0
    np.testing.assert_array_equal(dry, args['delta'])
    args['supported'][-1, 0, 1] = True
    moist, stats = update(**args)
    assert stats['moist'] == 1 and moist[0, 1, 4] > 0.
    np.testing.assert_array_equal(moist[..., :4], dry[..., :4])


def test_latest_common_hour_with_masked_newer_pressure():
    args = sample()
    current, _ = update(**args)
    for key in ('raw', 'normal', 'mask', 'supported'):
        args[key][-7] = args[key][-1]
    args['raw'][-1, 0, 0] = 230.
    args['mask'][-1, 0, 4] = False
    old, stats = update(**args)
    assert stats['stations'] == 1
    np.testing.assert_allclose(old[..., 0], current[..., 0] / np.e, rtol=2e-6)
    args['supported'][-7, 0, 0] = False
    out, stats = update(**args)
    assert stats['stations'] == stats['affected'] == 0 and stats['max_gain'] == 0.
    np.testing.assert_array_equal(out, args['delta'])


def test_multiplicity_does_not_amplify_outliers_and_zero_support_has_no_effect():
    one = sample()
    many = sample(5)
    for args in (one, many):
        args['raw'][-1, :, 0] = 335.
        args['raw'][-1, :, 4] = 109000.
    single, _ = update(**one)
    repeated, stats = update(**many)
    assert 0 < stats['max_k'] <= 6 and 0 < stats['max_phi'] <= 1200
    np.testing.assert_allclose(single, repeated)
    many['above'][:] = False
    none, stats = update(**many)
    assert not stats['stations'] and not stats['affected']
    np.testing.assert_array_equal(none, many['delta'])


def test_reject_wrong_geometry_units_and_non_boolean_masks():
    args = sample()
    with pytest.raises(ValueError, match='geometry'):
        update(**{**args, 'pressure': args['pressure'][::-1]})
    with pytest.raises(ValueError, match='arrays'):
        update(**{**args, 'mask': args['mask'].astype(int)})
    args['raw'][-1, 0, 4] = 1000.
    with pytest.raises(ValueError, match='station pressure'):
        update(**args)
