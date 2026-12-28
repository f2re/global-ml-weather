from datetime import timedelta

import numpy as np
import pytest

from global_weather import profile_graphcast_normalization as graphcast
from global_weather.grid import build_grid, latlon
from global_weather.observations import utc
from global_weather.tail_upper_wind import _limit, correct
from global_weather.wind_readout import AXIS


ISSUE = utc("2025-01-15T00:00:00Z")


def _pair(grid, pressure, value):
    lat, lon = latlon(grid.xyz)[0]
    common = dict(latitude=lat, longitude=lon, pressure_pa=pressure, units="m s-1",
                  observed_at=ISSUE - timedelta(hours=3), available_at=ISSUE)
    return {"u": dict(common, value=0.), "v": dict(common, value=value)}


def _background(grid):
    return np.full((25, grid.n_cells, len(AXIS)), 2., dtype=np.float32)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_vertical_guard_preserves_coherent_tails_and_excludes_wide_gaps(sign):
    # 50, 30 and 20 hPa are adjacent. The 20-to-10 hPa gap exceeds 0.6 in log p.
    delta = sign * np.array([[40., 37., -40., -40.], [0., 40., 1., 0.]])
    levels = np.array([5000., 3000., 2000., 1000.])
    sigma = np.array([2., 2., 3., 4.])
    bounded = _limit(delta, levels, sigma)
    np.testing.assert_array_equal(bounded, sign * np.array([[40., 37., -9., -12.], [0., 7., 1., 0.]]))
    assert (np.abs(bounded) <= np.abs(delta)).all()


def test_small_innovation_uses_we_and_decays_from_measurement_time():
    grid = build_grid(1)
    v = _background(grid)
    original = v.copy()
    pairs = [_pair(grid, 1000, 1.)]
    result, count = correct(v, AXIS, grid, ISSUE, pairs)
    assert 0 < count < grid.n_cells
    assert result.dtype == v.dtype
    j = list(AXIS).index(1000)
    np.testing.assert_allclose(result[:, 0, j], 2. - np.exp(-(3. + np.arange(25)*3.) / 36.), atol=1e-6)
    np.testing.assert_array_equal(result[..., AXIS != 1000], v[..., AXIS != 1000])
    np.testing.assert_array_equal(v, original)
    unchanged, count = correct(v, AXIS, grid, ISSUE, [])
    assert count == 0
    np.testing.assert_array_equal(unchanged, v)


def test_masked_level_cannot_support_a_large_increment():
    grid = build_grid(1)
    v = _background(grid)
    j = list(AXIS).index(5000)
    ref = graphcast._reference()
    bound = 3 * ref["std"][j][ref["variables"].index("v")]
    amplitude = 5 * bound
    pairs = [_pair(grid, p, 2. + amplitude) for p in (5000, 3000)]
    valid = np.ones_like(v, dtype=bool)
    valid[0, 0, j+1] = False
    v[0, 0, j+1] = np.nan
    result, _ = correct(v, AXIS, grid, ISSUE, pairs, mask=valid)
    assert np.isnan(result[0, 0, j+1])
    assert result[0, 0, j] == pytest.approx(2. + bound)
    assert result[1, 0, j] == pytest.approx(2. + amplitude * np.exp(-6./36.))
    with pytest.raises(ValueError, match="nonfinite"):
        correct(v, AXIS, grid, ISSUE, pairs)


def test_reject_late_data_wrong_axis_and_changed_reference(monkeypatch):
    grid = build_grid(1)
    v = _background(grid)
    pair = _pair(grid, 1000, 1.)
    pair["v"]["available_at"] = ISSUE + timedelta(seconds=1)
    with pytest.raises(ValueError, match="Late"):
        correct(v, AXIS, grid, ISSUE, [pair])
    with pytest.raises(ValueError, match="pressure axis"):
        correct(v, AXIS[::-1], grid, ISSUE, [])
    monkeypatch.setattr(graphcast, "PINNED_HASHES", {**graphcast.PINNED_HASHES, "stddev_by_level.nc": "0"*64})
    with pytest.raises(ValueError, match="pinned experiment hashes"):
        correct(v, AXIS, grid, ISSUE, [])
