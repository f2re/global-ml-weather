"""Analytic checks for pressure-level horizontal momentum diagnostics."""
import numpy as np
import pytest

from global_weather.grid import EARTH_RADIUS_M, build_grid
from global_weather.profile_hydrostatic_model import EARTH_ANGULAR_VELOCITY
from global_weather.profile_momentum_diagnostics import horizontal_momentum_terms


def test_motionless_constant_geopotential_has_zero_all_terms():
    grid = build_grid(1)
    wind = np.zeros((3, grid.n_cells, 2))
    phi = np.full(grid.n_cells, 50_000.)
    result = horizontal_momentum_terms(
        grid, wind, phi, np.ones_like(wind, bool), np.ones_like(phi, bool), 10800,
    )
    assert result["support"].all()
    assert result["units"] == "m s-2"
    assert "vertical_advection" in result["omitted_terms"]
    for key in ("local_wind_change", "horizontal_wind_advection", "coriolis",
                "geopotential_gradient", "horizontal_momentum_sum"):
        np.testing.assert_array_equal(result[key], 0.)


def test_stationary_solid_rotation_matches_covariant_advection_and_geostrophic_sign():
    grid = build_grid(3)
    # A zonal solid rotation has u = a*δΩ*cos(latitude) and v = 0.
    # Its meridional acceleration is +a*δΩ²*sin(latitude)*cos(latitude).
    # The chosen geopotential gradient balances this plus +f*u.
    sin_lat = grid.xyz[:, 2]
    cos_lat = np.hypot(grid.xyz[:, 0], grid.xyz[:, 1])
    radius, spin = EARTH_RADIUS_M, EARTH_ANGULAR_VELOCITY
    rate = 3e-6
    wind = np.zeros((3, grid.n_cells, 2))
    wind[..., 0] = radius * rate * cos_lat
    phi = -0.5 * radius**2 * rate * (rate + 2 * spin) * sin_lat**2
    result = horizontal_momentum_terms(
        grid, wind, phi, np.ones_like(wind, bool), np.ones_like(phi, bool), 10800,
        edge_chunk=73,
    )
    assert result["support"].all()
    analytic_coriolis = 2 * spin * radius * rate * sin_lat * cos_lat
    analytic_advection = radius * rate**2 * sin_lat * cos_lat
    np.testing.assert_allclose(result["coriolis"][:, 1], analytic_coriolis, atol=1e-15)
    np.testing.assert_allclose(result["horizontal_wind_advection"][:, 1], analytic_advection, atol=7e-7)
    np.testing.assert_allclose(result["geopotential_gradient"][:, 1],
                               -analytic_coriolis - analytic_advection, atol=5e-5)
    assert np.max(np.linalg.norm(result["horizontal_momentum_sum"], axis=-1)) < 5e-5


def test_time_difference_sign_and_locality_of_temporal_and_spatial_masks():
    grid = build_grid(1)
    time_step = 10800
    wind = np.zeros((3, grid.n_cells, 2))
    wind[2, :, 0] = 4
    phi = np.ones(grid.n_cells)
    wm = np.ones_like(wind, bool)
    pm = np.ones_like(phi, bool)
    wm[0, 1, 0] = False
    wind[0, 1, 0] = np.nan
    pm[0] = False
    phi[0] = np.nan
    result = horizontal_momentum_terms(grid, wind, phi, wm, pm, time_step)
    expected = np.ones(grid.n_cells, bool)
    expected[:2] = False
    expected[grid.edges[0, grid.edges[1] == 0]] = False
    np.testing.assert_array_equal(result["support"], expected)
    np.testing.assert_allclose(result["local_wind_change"][expected, 0], 2 / time_step)
    np.testing.assert_allclose(result["horizontal_momentum_sum"][expected, 0], 2 / time_step)
    assert np.isnan(result["horizontal_momentum_sum"][~expected]).all()
    wm[0, 1, 0] = True
    with pytest.raises(ValueError, match="Nonfinite"):
        horizontal_momentum_terms(grid, wind, phi, wm, pm, time_step)
