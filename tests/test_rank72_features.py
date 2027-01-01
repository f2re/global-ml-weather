"""Synthetic analytic cases for the RANK72 forecast-only physical features."""
import numpy as np
import pytest

from global_weather.grid import build_grid, latlon
from global_weather.joint_forecast_physics import CP_DRY, G0
from global_weather.profile_physics import EPSILON, RD
from global_weather.vertical import PRESSURE_HPA
from scripts.high72_map_check import _interpolate
from scripts.rank72_features import NAMES, physical

P = np.asarray(PRESSURE_HPA, float)*100.


def fixture():
    grid = build_grid(0)
    x = np.zeros((25, grid.n_cells, 37, 6))
    k = np.arange(37)
    x[..., 4] = G0*1000.*k
    x[..., 1] = .02*np.exp(-k/3.)
    x[..., 0] = (300.+3.*k)*(P/1.e5)**(RD/CP_DRY)/(1.+(1./EPSILON-1.)*x[..., 1])
    x[..., 2] = k*6.
    x[..., 3] = -k*8.
    x[..., 5] = np.nan
    return grid, x, latlon(grid.xyz)[0]


def test_shear_and_virtual_temperature_sign_units_and_boundaries():
    grid, x, centre = fixture()
    indices = np.array([0, 9, 36])
    y = physical(grid, x, [[*centre, P[i], 72.] for i in indices])
    assert tuple(y) == NAMES
    assert all(v.dtype == float and v.shape == (3,) and np.isfinite(v).all() for v in y.values())
    np.testing.assert_allclose(y['du_dz'], .6)
    np.testing.assert_allclose(y['dv_dz'], -.8)
    np.testing.assert_allclose(y['ds_dz'], 1.)
    np.testing.assert_allclose(y['shear'], 1.)
    expected = G0*.003/(300.+3.*np.array([.5, 9., 35.5]))
    np.testing.assert_allclose(y['n2'], expected/1.e-4)
    np.testing.assert_allclose(y['ri'], expected/1.e-4/4.)
    np.testing.assert_array_equal(y['peak_ok'], [0., 1., 0.])
    np.testing.assert_allclose(y['peak'], 0., atol=1.e-12)
    for name in ('du0', 'dv0', 'ds0'):
        np.testing.assert_allclose(y[name], 0.)


def test_overturning_clipped_ri_and_zero_shear():
    grid, x, centre = fixture()
    x[..., 1] = 0.
    x[..., 0] = (300.-np.arange(37))*(P/1.e5)**(RD/CP_DRY)
    x[..., 2:4] *= .01
    q = [[*centre, P[20], 3.]]
    y = physical(grid, x, q)
    assert y['n2'][0] < 0 and y['ri'][0] == -1.
    x[..., 2:4] = 4.
    y = physical(grid, x, q)
    assert y['ri_ok'][0] == 0 and y['ri'][0] == 0
    assert y['shear'][0] == 0 and y['shear_ok'][0] == 1 and y['stability_ok'][0] == 1


def test_local_speed_peak_jet_and_change_since_initial_analysis():
    grid, x, centre = fixture()
    x[..., 2:4] = [20., 0.]
    x[1, 0, 20, 2] += 10.
    x[2, 0, 20, 2] += 20.
    y = physical(grid, x, [[*centre, P[20], 4.5], [*centre, P[19], 4.5]])
    np.testing.assert_allclose(y['peak'], [1.5, -.75])
    np.testing.assert_allclose(y['jet_gap'], [0., -1.5])
    np.testing.assert_allclose(y['du0'], [1.5, 0.])
    np.testing.assert_allclose(y['ds0'], [1.5, 0.])


def test_independent_masks_and_no_bridging_an_invalid_layer_or_time():
    grid, x, centre = fixture()
    x[1, 0, 18, 1] = np.nan
    x[2, 0, 19, 4] = x[2, 0, 18, 4]
    x[0, 0, 19, 2] = np.nan
    x[2, 0, 24, 3] = np.nan
    x[3, 0, 19] = np.nan
    y = physical(grid, x, [[*centre, P[19], t] for t in (3., 4.5, 6., 9.)])
    np.testing.assert_array_equal(y['stability_ok'], [0., 0., 0., 0.])
    np.testing.assert_array_equal(y['shear_ok'], [1., 0., 0., 0.])
    np.testing.assert_array_equal(y['jet_ok'], [1., 0., 0., 0.])
    np.testing.assert_array_equal(y['change_ok'], [0., 0., 0., 0.])
    assert all(np.isfinite(v).all() and v[-1] == 0. for v in y.values())


def test_scalar_interpolation_matches_independent_operator():
    grid, x, _ = fixture()
    x[..., 2] = np.random.default_rng(72).uniform(5., 20., size=x[..., 2].shape)
    points = np.array([[0., 180., 30200., 10.75], [0., -180., 30200., 10.75], [71., 45., 9110., 18.]])
    y = physical(grid, x, points)
    speed = np.hypot(x[..., 2], x[..., 3])
    # Query the independent operator at the canonical dateline. It clips
    # its final output to [0,1] and does not canonicalize longitudes.
    expected = 3.*_interpolate(grid, (speed-speed[0]+15.)/30., points[[1, 1, 2]])-1.5
    np.testing.assert_allclose(y['ds0'], expected, atol=1.e-12)
    assert points[0, 1] == 180.
    for feature in y.values():
        assert feature[0] == feature[1]


def test_masks_no_extrapolation_and_input_validation():
    grid, x, centre = fixture()
    for bad in [[*centre, 99., 6.], [*centre, 100001., 6.], [*centre, 50000., 2.99],
                [*centre, 50000., 72.1], [0., 181., 50000., 9.], [np.nan, 0., 50000., 9.]]:
        with pytest.raises(ValueError):
            physical(grid, x, [bad])
    with pytest.raises(ValueError):
        physical(grid, x[..., :4], [[*centre, 50000., 6.]])
    assert all(v.size == 0 for v in physical(grid, x, np.empty((0, 4))).values())
    x[3, 0, 2] = np.nan
    y = physical(grid, x, [[*centre, 96000., 9.]])
    assert not any(v[0] for v in y.values())
