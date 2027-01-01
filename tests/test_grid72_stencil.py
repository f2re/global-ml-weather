"""Compare GRID72 donor probabilities to the independent scalar map operator."""
import numpy as np
import pytest

from global_weather.analysis.observation_operator import _horizontal, _vertical
from global_weather.grid import build_grid, latlon
from global_weather.observations import utc
from scripts.grid72_stencil import stencil
from scripts.high72_map_check import _interpolate
from scripts.issue_real_fields import LEADS, PRESSURE
from scripts.loss72_export import probabilities
from scripts.loss72_risk import EXPANDED_SCHEMA, predict


def _wind(grid):
    return np.random.default_rng(18).normal(12., 16., (25, grid.n_cells, 37, 2))


def test_grid72_matches_issued_probability_interpolation():
    grid = build_grid(1)
    uv = _wind(grid)
    centres = latlon(grid.xyz)
    point = [37.2, 179.999, 57890., 10.75]
    coords = np.array([point, [*centres[0], PRESSURE[3], 3.], [90., 75., 100000., 72.],
                       [-90., -98., 100., 6.25], [1., 180., 23000., 36.],
                       [1., -180., 23000., 36.], point])
    cells, _ = _horizontal(grid, *point[:2])
    levels, _ = _vertical(PRESSURE, point[2])
    # Different missing components and donors at the two time brackets.
    uv[3, cells[0], levels[0], 1] = np.nan
    uv[4, cells[1], levels[1], 0] = np.nan
    block = stencil(grid, uv, coords)
    assert set(block) == {"u", "v", "pa", "lat", "hours", "weight"}
    weight = block.pop("weight")
    assert weight.dtype == np.float64 and weight.shape == (len(coords), 12)
    assert np.all(weight >= 0)
    np.testing.assert_allclose(weight.sum(axis=1), 1., rtol=0., atol=1.e-15)
    assert np.count_nonzero(weight[0]) == 8
    assert np.count_nonzero(weight[1]) == 1
    assert weight[0, block["hours"][0] == 9].sum() == pytest.approx((12.-10.75)/3.)
    for feature in block.values():
        assert feature.shape == weight.shape and feature.dtype == np.float64
        assert np.isfinite(feature).all()
        np.testing.assert_array_equal(feature[0], feature[-1])
        for values, w in zip(feature, weight):
            assert np.all(values[w == 0] == values[np.argmax(w > 0)])

    issue = utc("2021-08-11T06:00:00Z")
    model = dict(schema=EXPANDED_SCHEMA, coefficients=np.linspace(-.6, .8, 49).tolist(),
                 calibration=dict(offset=.05, slope=1.1))
    raw = np.full((*uv.shape[:-1], 6), np.nan)
    raw[..., 2:4] = uv
    expected = _interpolate(grid, probabilities(raw, centres, issue, model), coords)
    x = {key: values.ravel() for key, values in block.items()}
    x["month"] = np.full(weight.size, issue.month)
    actual = (weight * predict(model, x).reshape(weight.shape)).sum(axis=1)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-15)


def test_grid72_rejects_incomplete_brackets_and_no_fallback_at_exact_cell():
    grid = build_grid(1)
    uv = _wind(grid)
    lat, lon = latlon(grid.xyz)[0]
    uv[2, 0, 1, 1] = np.nan
    for h, pa in [(6., PRESSURE[1]), (4., PRESSURE[1]), (6., np.mean(PRESSURE[:2]))]:
        with pytest.raises(ValueError, match="wind support"):
            stencil(grid, uv, [[lat, lon, pa, h]])
    # Neither neighboring times nor neighboring levels are required for an exact hit.
    single = stencil(grid, uv, [[lat, lon, PRESSURE[0], 6.], [lat, lon, PRESSURE[1], 3.]])
    np.testing.assert_array_equal(single["u"][:, 0], [uv[2, 0, 0, 0], uv[1, 0, 1, 0]])


def test_grid72_domain_and_chunk_boundary():
    grid = build_grid(0)
    uv = _wind(grid)
    for point in ([0., 0., 99., 3.], [0., 0., 100., 2.999], [0., 0., 100., 72.1],
                  [90.1, 0., 100., 6.], [0., -181., 100., 6.], [0., 0., np.nan, 3.]):
        with pytest.raises(ValueError):
            stencil(grid, uv, [point])
    with pytest.raises(ValueError):
        stencil(grid, uv[1:], [[0., 0., 100., 3.]])
    query = np.tile([12., -31., 44000., 19.], (16385, 1))
    query[-1] = [2., 19., PRESSURE[-1], LEADS[-1]]
    full = stencil(grid, uv, query)
    last = stencil(grid, uv, query[-1:])
    for key, values in full.items():
        np.testing.assert_array_equal(values[0], values[-2])
        np.testing.assert_array_equal(values[-1], last[key][0])
