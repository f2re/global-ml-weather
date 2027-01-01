"""Analytic and mask checks for the one-time BAL72-P analysis increment."""

import numpy as np
import pytest

from global_weather.balanced_wind import _adjust, build
from global_weather.grid import EARTH_RADIUS_M, build_grid
from global_weather.vertical import PRESSURE_HPA


@pytest.fixture
def case():
    grid = build_grid(2)
    p = np.asarray(PRESSURE_HPA) * 100
    bg = np.zeros((grid.n_cells, len(p), 5))
    bg[..., 4] = 100_000.
    return grid, p, np.zeros(grid.n_cells), bg, np.zeros_like(bg)


def test_exact_balance_and_regularization():
    f = np.array([[1.e-4]])
    g = np.array([[[3.e-4, -4.e-4]]])
    wind = np.array([[[4., 3.]]])
    np.testing.assert_allclose(_adjust(g, f, wind), 0., atol=1.e-12)
    increment = .35 * (25./29.) * (4./5.) * wind
    expected = increment / np.sqrt(1. + np.sum(increment**2) / 16.)
    np.testing.assert_allclose(_adjust(g, f, 0.*wind), expected)
    np.testing.assert_allclose(_adjust(g, -f, 0.*wind), -expected)
    assert not _adjust(g, 0.*f, wind).any()


@pytest.mark.parametrize('hemisphere', [-1, 1])
@pytest.mark.parametrize('direction', ['east', 'north'])
def test_spherical_gradient_wind_sign_and_level_isolation(case, hemisphere, direction):
    grid, _, _, _, delta = case
    # A Cartesian linear potential on a sphere has a known tangent gradient.
    i = grid.locate(45 * hemisphere, 0.)
    east = np.cross([0., 0., 1.], grid.xyz[i])
    east /= np.linalg.norm(east)
    axis = east if direction == 'east' else np.cross(grid.xyz[i], east)
    delta[:, 15, 4] = 1.e-3 * EARTH_RADIUS_M * (grid.xyz @ axis)
    original = delta.copy()
    change = build(*case)
    assert change.shape == (*delta.shape[:2], 2) and change.dtype == np.float32
    np.testing.assert_array_equal(original, delta)
    assert not np.delete(change, 15, axis=1).any()
    assert not change[grid.xyz[:, 2] == 0.].any()
    u, v = change[i, 15]
    if direction == 'east':
        assert v * hemisphere > 0.1 and abs(u) < .1 * abs(v)
    else:
        assert u * hemisphere < -0.1 and abs(v) < .1 * abs(u)


def test_zero_or_uniform_signal_does_not_erase_wind(case):
    grid, _, _, background, delta = case
    assert not build(*case).any()
    background[..., 4] += grid.xyz[:, 2:3] * 1000.
    delta[..., 2:4] = [9., -4.]
    delta[..., 4] = 187.3
    assert not build(*case).any()


def test_below_ground_and_missing_level_cannot_drive_neighbours(case):
    grid, _, terrain, background, delta = case
    i = grid.locate(45., 0.)
    ring = grid.edges[1, grid.edges[0] == i]
    delta[:, :, 4] = 1000. * grid.xyz[:, 1:2]
    assert np.linalg.norm(build(*case)[i, 15]) > 0.
    terrain[i] = 4000.
    background[i, 15, 4] = 20_000.
    delta[i, 15, 4] = 70_000.
    delta[i, 16, 4] = -80_000.
    delta[i, 17, 4] = np.nan
    delta[i, 18, 2] = np.nan
    out = build(*case)
    assert np.isfinite(out).all()
    assert not out[i, 15:19].any() and not out[ring, 15:18].any()
    delta[i, 15, 4] = -12_000.
    np.testing.assert_array_equal(build(*case), out)


def test_extreme_gradient_is_vector_bounded(case):
    grid, _, _, background, delta = case
    background[..., 4] = 1.e10
    delta[..., 4] = 1.e9 * grid.xyz[:, 0:1]
    speed = np.linalg.norm(build(*case).astype(float), axis=-1)
    assert 3.99 < speed.max() <= 4.000001


def test_wrong_units_and_shapes_fail(case):
    grid, p, terrain, bg, delta = case
    with pytest.raises(ValueError, match='pressure'):
        build(grid, p / 100., terrain, bg, delta)
    with pytest.raises(ValueError, match='layout'):
        build(grid, p, terrain[:, None], bg, delta)
    with pytest.raises(ValueError, match='layout'):
        build(grid, p, terrain, bg, delta[..., :-1])
