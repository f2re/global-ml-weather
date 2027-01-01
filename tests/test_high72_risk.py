"""Synthetic checks of HIGH72 alert aggregation over sparse common masks."""
from datetime import datetime, timezone
import json

import numpy as np
import pytest

from global_weather.high72_probability import SCHEMA
from scripts.high72_risk import evaluate, pool


def fixture():
    model = dict(schema=SCHEMA, coefficients=[0., 1.] + [0.]*23,
                 calibration=dict(offset=0., slope=1.), threshold=.5)
    t = datetime(2026, 8, 31, 18, tzinfo=timezone.utc)
    coords = np.array([[40., 20., 1000., h] for h in (2., 3., 3.01, 72.)])
    obs = np.array([[np.nan, 0.], [30., 0.], [18., 24.], [20., 0.]])
    data = dict(coords=coords, z=np.array([30000., 25000., 25001., np.nan]),
                underground=np.zeros(4, dtype=bool), cycle=np.zeros(4, dtype=int),
                base=np.array([[np.nan, 0.], [20., 0.], [30., 0.], [35., 0.]]),
                new=np.array([[np.nan, 0.], [30., 0.], [30., 0.], [21., 0.]]),
                obs=obs, gfs=obs.copy())
    return data, [t], np.array([False, True, True, True]), model


def test_paired_comparison_boundary_heights_and_exact_hours():
    row = evaluate(*fixture())
    total = row["total"]
    assert (total["n"], total["events"]) == (3, 2)
    assert total["base_brier"] == pytest.approx(2/3)
    assert total["gate"] == dict(status="pass", reduction=50., change=50.)
    assert (total["new"]["alerts"], total["new"]["hits"]) == (2, 2)
    assert row["upper"]["n"] == row["upper_by_lead"]["6"]["n"] == 1
    assert row["by_lead"]["3"]["n"] == row["by_lead"]["72"]["n"] == 1
    assert row["by_lead"]["9"]["gate"]["status"] == "undefined"
    assert row["by_lead"]["9"]["brier"] is None
    joint = pool(json.loads(json.dumps({row["issue"]: row}, allow_nan=False)))
    assert joint["seasons"]["JJA"]["total"]["n"] == 3
    assert joint["seasons"]["SON"]["total"]["n"] == 0
    assert joint["passes"] == []


def test_pool_recomputes_calibration_from_bin_masses_and_alert_denominators():
    data, dates, keep, model = fixture()
    model["coefficients"][1] = 0.
    first = evaluate(data, dates, keep, model)
    second = evaluate(data, [dates[0].replace(day=5, month=11)],
                      np.array([False, False, False, True]), model)
    joint = pool({r["issue"]: r for r in (first, second)})
    total = joint["total"]
    assert total["n"] == 4 and total["events"] == 2
    assert total["ece"] == 0.
    assert total["brier"] == .25
    assert total["logloss"] == pytest.approx(np.log(2))
    assert total["base_brier"] == .75
    assert total["new"]["far"] == .5 and total["new"]["pod"] == 1.
    assert total["base"]["far"] == pytest.approx(2/3)
    assert total["reliability"][5]["observed"] == .5
    assert joint["seasons"]["SON"]["total"]["ece"] == .5
    assert joint["seasons"]["MAM"]["upper"]["ece"] is None
    assert len(joint["by_lead"]) == len(joint["seasons"]["DJF"]["by_lead"]) == 24
    json.dumps(joint, allow_nan=False)
    second["threshold"] = .6
    with pytest.raises(ValueError, match="threshold"):
        pool({r["issue"]: r for r in (first, second)})


def test_no_implicit_mask_changes_and_no_empty_success():
    data, dates, keep, model = fixture()
    empty = evaluate(data, dates, np.zeros_like(keep), model)
    row = pool({empty["issue"]: empty})["total"]
    assert row["gate"]["status"] == "undefined"
    assert row["brier"] is row["base_brier"] is row["new"]["far"] is None
    with pytest.raises(ValueError):
        evaluate(data, dates, np.ones_like(keep), model)
    with pytest.raises(ValueError):
        evaluate(data, dates, keep.astype(int), model)
    with pytest.raises(ValueError):
        evaluate(data, dates*2, keep, model)
    data["underground"][2] = True
    with pytest.raises(ValueError):
        evaluate(data, dates, keep, model)
