from datetime import timedelta

import numpy as np
import pytest

from global_weather.grid import build_grid, latlon
from global_weather.local_wind_guard import correct
from global_weather.observations import utc


def test_causal_vector_at_mesh_point_decays_and_ignores_unsupported_levels():
    issue = utc("2025-01-15T00:00:00Z")
    grid = build_grid(1)
    lat, lon = latlon(grid.xyz)[0]
    meta = dict(latitude=lat, longitude=lon, pressure_pa=1000, units="m s-1",
                observed_at=issue-timedelta(hours=3), available_at=issue)
    pair = {"u": dict(meta, value=23), "v": dict(meta, value=-10)}
    levels = np.array([10000, 5000, 1000])
    field = np.full((25, grid.n_cells, 3), 2., dtype=np.float32)
    result, count = correct(field, levels, grid, issue, [pair])
    assert 0 < count < grid.n_cells
    np.testing.assert_allclose(result[:, 0, 2], 2 - 12*np.exp(-(3+np.arange(25)*3)/36), atol=1e-6)
    np.testing.assert_array_equal(result[..., :2], field[..., :2])
    np.testing.assert_array_equal(correct(field, levels, grid, issue, [])[0], field)
    pair["v"]["available_at"] = issue+timedelta(seconds=1)
    with pytest.raises(ValueError):
        correct(field, levels, grid, issue, [pair])
