import numpy as np
import pytest

from global_weather.pipeline.io import read_arrays
from global_weather.wind_factor_metrics import paired, reachable, summary, tables
from global_weather.wind_factors import CODES, Factors
from scripts.score_wind_factors import SURFACE_SHA, check_series, forecast


def test_reject_pilot_with_same_inputs():
    identity = dict(commit="0fdcd8c004a1f2afb614de1c19aa067176279ae0", data=SURFACE_SHA, stage="s", parent="p")
    with pytest.raises(ValueError, match="series"):
        check_series(identity, "s", dict(selection="p"))


def test_exact_boundary_and_effects():
    # Same 25 hits. WG 25/100 and candidate 25/50.
    wg = np.array([0, 75, 0, 25, 60.])
    other = np.array([50, 25, 0, 25, 35.])
    row = {k: (other if k[1]=="1" else wg) for k in CODES}
    out = summary(dict(row, wg=wg))
    assert out["effects"]["B"]["far"] == -.25
    assert out["effects"]["C"]["pod"] == 0.
    assert out["vs_wg"]["111"]["pass"]
    exact = np.array([2, 73, 0, 27, 40.])
    base = np.array([0, 75, 2, 25, 40.])
    assert summary(dict.fromkeys(CODES, exact) | {"wg":base})["vs_wg"]["111"]["pass"]
    with pytest.raises(ValueError):
        summary(dict(row, wg=exact))


def test_undefined_leads_never_pass():
    y = np.zeros((24, 3), bool)
    y[1, 1] = True
    pred = y.astype(float)
    mask = np.ones_like(y)
    a = tables(y, mask, pred, np.full((24, 1), .5))
    out = paired([dict.fromkeys((*CODES, "wg"), a)], [(pred, y, mask)])
    assert not out["passes"]["111"] and not out["confirmed"]
    assert out["leads"]["3"]["ranking_bound"] is None
    assert out["bootstrap"]["intervals"]["3"]["far"]["supported"] == 0
    pred[0, 0] = np.nan
    with pytest.raises(ValueError):
        tables(y, mask, pred, np.full((24, 1), .5))


def test_bound_respects_ties():
    base = dict(far=.5, pod=1., tp=1, fp=1)
    y = np.array([True, False])
    assert not reachable(np.ones(2), y, base)["feasible"]
    assert reachable(np.array([1., 0.]), y, base)["feasible"]


def test_forecasts_roundtrip(tmp_path):
    models = {k: Factors(3, k) for k in CODES}
    x = np.zeros((24, 2, 3))
    result = forecast(x, np.zeros((2, 25)), np.zeros((24, 2, 4, 16)), x[..., 0], models)
    path = tmp_path/"issued.npz"
    np.savez(path, **result)
    saved = read_arrays(path)
    assert saved["p000"].shape == (24, 2, 3)
    assert saved["q111"].shape == (24, 2, 3, 3)
