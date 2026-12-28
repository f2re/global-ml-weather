"""Synthetic lead-wise regression checks for WT-20261220."""

import json

import numpy as np
import pytest

from global_weather.tail_metrics import summarize


def case(issue="2025-01-01T00:00:00Z"):
    leads = np.repeat(np.arange(3, 73, 3), 3)
    truth = np.tile([True, False, False], 24)
    base = np.tile([.05, .06, 0.], 24)
    events = dict(lead=leads, truth=truth, we=base, wg=base.copy(), persistence=truth,
                  new=truth * .6, raw=truth * .2, wg_cut=np.full(72, .05),
                  raw_cut=np.full(72, .3), new_cut=np.full(72, .6))
    wind = dict(lead=np.array([3, 6, 72]), high=np.array([True, False, True]),
                u=np.zeros(3), v=np.ones(3), control_u=np.zeros(3), control_v=np.full(3, 9.),
                old_u=np.ones(3), old_v=np.full(3, 8.), wg_u=np.ones(3), wg_v=np.full(3, 7.),
                new_u=np.array([3., 0., 0.]), new_v=np.array([5., 10., 1.]),
                noaa_u=np.array([1., 2., np.nan]), noaa_v=np.ones(3),
                persistence_u=np.ones(3), persistence_v=np.array([np.nan, 0., 1.]))
    return dict(issue=issue, wind=wind, events=events)


def test_every_lead_is_required_even_if_aggregate_improves():
    data = case()
    data["events"]["new"][3:6] = [0., .7, 0.]
    # One additional hit at +9 compensates the lost hit at +6 only in the pool.
    data["events"]["wg"][6] = 0.
    r = summarize([data])
    assert r["9"]["vs_wg"]["pod"] == 1.
    assert r["all"]["vs_wg"]["pod"] == 0.
    json.dumps(r, allow_nan=False)
    assert r["all"]["vs_wg"]["pass"]
    assert r["3"]["events"]["wg"]["far"] == .5
    assert r["3"]["events"]["new"]["tp"] == 1
    assert r["3"]["events"]["new"]["brier"] == pytest.approx(.16 / 3)
    assert r["3"]["events"]["raw"]["far"] is None
    assert r["6"]["vs_wg"]["pod"] == -1.
    assert r["6"]["vs_we"]["far"] == .5
    assert r["criteria"]["missed_leads"] == [6]
    assert not r["criteria"]["all_leads"]
    assert r["scientific_acceptance"] is False
    assert r["bootstrap"]["pod"]["6"]["upper"] == -1.


def test_wind_common_support_and_optional_masks():
    r = summarize([case()])
    upper = r["all"]["wind"]["high"]
    assert r["3"]["wind"]["all"]["common"]["new"]["rmse_vector"] == 5.
    assert upper["common"]["we"]["rmse_v"] == 7.
    assert upper["common"]["wg"]["rmse_v"] == 6.
    assert upper["common"]["new"]["rmse_v"] == pytest.approx(np.sqrt(8))
    assert upper["noaa"]["new"]["rmse_v"] == 4.
    assert upper["persistence"]["new"]["rmse_v"] == 0.
    for name, n in (("common", 2), ("noaa", 1), ("persistence", 1), ("both", 0)):
        assert {v["count"] for v in upper[name].values()} == {n}
    assert upper["both"]["new"]["rmse_v"] is None
    assert r["criteria"]["upper_v"] and r["criteria"]["all_leads"]


def test_issue_bootstrap_is_paired_deterministic_and_pools_before_rmse():
    a, b = case(), case("2025-03-01T00:00:00Z")
    b["wind"]["high"][:] = [False, True, False]
    b["events"]["truth"] = np.zeros(72, bool)
    b["events"]["new"][:] = 0.
    boot = summarize([a, b])["bootstrap"]
    assert boot == summarize([b, a])["bootstrap"]
    assert boot["comparisons"] == 49 and boot["draws"] == 10000
    assert boot["quantiles"] == [.05 / 98, 1 - .05 / 98]
    assert boot["v_high"]["delta"] == pytest.approx(np.sqrt(97 / 3) - 7)
    assert boot["v_high"]["upper"] == 2.
    assert boot["v_high"]["lower"] == pytest.approx(np.sqrt(8) - 7)
    draws = np.random.default_rng(20261207).integers(2, size=(10000, 2))
    for key in ("far", "pod"):
        assert boot[key]["3"]["supported"] == int((draws == 0).any(axis=1).sum())
    assert not boot["full_support"]


def test_no_targets_are_not_zero_errors_or_success():
    data = case()
    for key in ("events", "wind"):
        data[key] = {name: array[:0] for name, array in data[key].items()}
    r = summarize([data])
    json.dumps(r, allow_nan=False)
    assert r["bootstrap"]["v_high"]["supported"] == 0
    assert r["bootstrap"]["pod"]["72"]["delta"] is None
    assert r["all"]["vs_we"]["pod"] is None
    assert not r["criteria"]["upper_v"] and len(r["criteria"]["missed_leads"]) == 24


@pytest.mark.parametrize("group,key,value", [
    ("events", "truth", np.array([True])),
    ("events", "wg", np.full(72, -.01)),
    ("events", "new_cut", np.full(72, np.nan)),
    ("events", "raw_cut", np.full(72, 1.01)),
    ("events", "lead", np.full(72, 1)),
    ("wind", "wg_u", np.full(3, np.nan)),
    ("wind", "noaa_v", np.full(3, np.inf)),
])
def test_invalid_inputs(group, key, value):
    data = case()
    data[group][key] = value
    with pytest.raises(ValueError):
        summarize([data])


def test_empty_cohort_duplicates_and_threshold_drift():
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([case(), case("2025-01-01T03:00:00+03:00")])
    b = case("2025-03-01T00:00:00Z")
    b["events"]["raw_cut"][:3] = .2
    with pytest.raises(ValueError, match="threshold"):
        summarize([case(), b])


@pytest.mark.parametrize("name", ["wg", "wg_cut"])
def test_wg_endpoint_requires_same_forecast_and_rule_as_we(name):
    data = case()
    data["events"][name][-3:] = .25
    with pytest.raises(ValueError, match="WG"):
        summarize([data])
