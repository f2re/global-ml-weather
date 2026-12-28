from datetime import datetime, timezone

import numpy as np
import pytest

from global_weather.grid import build_grid
from scripts.score_wind_reliability import AXIS, sample, paired, records, select_v, grid_wind

DATE = datetime(2025, 1, 1, tzinfo=timezone.utc)


def test_convex_selection_never_fits_held_out():
    # y, WE, variant with K V, seasonal variant, K
    rows = np.array([[3, 0, 4, 5, 3], [1, 4, 0, 3, 2]])
    scores = select_v([rows])
    assert len(scores["grid"]) == 15
    assert scores["best"] == {"wk": .75, "ws": 0., "rmse": 0.}
    with pytest.raises(ValueError):
        select_v([])


def test_no_borrowed_heights_or_components():
    base = dict(provider="igra", observed_at=DATE, pressure_pa=1000, latitude=52., longitude=2.)
    cols = paired([dict(base, variable=k, profile_id=p, value=x)
                   for k, p, x in [("u", "a", 2.), ("v", "a", 3.), ("geopotential", "b", 3e5)]])
    rows, y, high = records(cols)
    assert len(rows) == 2 and not high[0]
    np.testing.assert_array_equal(y, [[2., 3.]])
    with pytest.raises(ValueError):
        paired(rows + rows)


def test_linear_selection_commutes_with_enu_and_does_not_change_support():
    grid = build_grid(1)
    rng = np.random.default_rng(77)
    shape = (25, grid.n_cells, len(AXIS))
    a = dict(we=rng.normal(size=shape+(2,)).astype("float32"),
             control=rng.normal(size=shape+(2,)).astype("float32"), kmask=np.ones(shape, bool))
    a["kmask"][:, ::3] = False
    m = rng.normal(size=shape[:2]).astype("float32")
    rows = [dict(variable=k, observed_at="2025-01-01T04:30:00Z", latitude=65., longitude=80.,
                 units="m s-1", pressure_pa=6100.) for k in ("u", "v")]
    def apply(wk, ws):
        values, ok = sample(grid_wind(a, m, wk, ws), np.ones(shape, bool), DATE, grid, rows)
        assert ok.all()
        return values
    np.testing.assert_allclose(apply(.25, .5), .25*apply(0, 0)+.25*apply(1, 0)+.5*apply(0, 1), atol=1e-6)
