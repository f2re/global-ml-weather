"""Synthetic paired warnings and sounding vectors for WR-20261215."""

import json

import numpy as np
import pytest

from global_weather.wind_reliability_metrics import report


def case(issue="2025-02-01T00:00:00Z"):
    events = dict(
        lead=np.array([3, 24, 48, 72]), truth=np.array([True, False, True, False]),
        old=np.array([.05, .1, .02, .01]), new=np.array([.5, 0., 1., .1]),
        threshold=.5, persistence=np.array([False, False, True, True]),
    )
    wind = dict(
        lead=np.array([24, 48, 72]), high=np.array([True, False, True]),
        u=np.full(3, 10.), v=np.full(3, 20.),
        old_u=np.zeros(3), old_v=np.zeros(3), control_u=np.full(3, 10.), control_v=np.full(3, 26.),
        new_u=np.array([13., 10., 10.]), new_v=np.array([24., 20., 16.]),
        noaa_u=np.array([10., 13., np.nan]), noaa_v=np.array([20., 24., 20.]),
        persistence_u=np.full(3, 10.), persistence_v=np.array([np.nan, 20., 19.]),
    )
    return dict(issue=issue, events=events, wind=wind)


def test_threshold_equality_calibration_and_exact_leads():
    data = case()
    result = report([data])
    json.dumps(result, allow_nan=False)
    assert result["issues"][data["issue"]] == result["all"]
    scores = result["all"]["events"]
    old, new = scores["old"], scores["new"]
    assert [old[k] for k in ("tn", "fp", "fn", "tp")] == [1, 1, 1, 1]
    assert old["far"] == old["pod"] == .5
    assert old["csi"] == pytest.approx(1/3)
    assert old["brier"] == pytest.approx((.95**2 + .1**2 + .98**2 + .01**2) / 4)
    assert new["count"] == 4 and new["tp"] == 2 and new["tn"] == 2
    assert new["brier"] == pytest.approx(.26 / 4)
    assert new["observed_rate"] == scores["persistence"]["brier"] == .5
    assert new["mean_probability"] == pytest.approx(.4)
    assert [b["count"] for b in new["calibration"]] == [1, 1, 0, 0, 0, 1, 0, 0, 0, 1]
    assert new["calibration"][9]["observed_rate"] == 1
    assert new["calibration"][1]["mean_probability"] == .1
    assert new["calibration"][2]["observed_rate"] is None
    assert result["24"]["events"]["old"]["fp"] == 1
    assert result["24"]["events"]["new"]["far"] is None
    assert result["48"]["events"]["old"]["fn"] == 1
    assert result["72"]["events"]["old"]["tn"] == 1


def test_pairwise_wind_uses_both_components_for_each_mask():
    result = report([case()])
    wind = result["all"]["wind"]
    assert result["24"]["wind"]["all"]["common"]["new"] == dict(
        count=1, rmse_u=3., rmse_v=4., rmse_vector=5.,
    )
    assert wind["all"]["common"]["new"]["rmse_vector"] == pytest.approx(np.sqrt(41/3))
    assert wind["high"]["common"]["new"]["rmse_v"] == 4.
    assert wind["high"]["noaa"]["new"]["rmse_vector"] == 5.
    assert wind["high"]["persistence"]["new"]["rmse_vector"] == 4.
    assert wind["all"]["both"]["noaa"]["rmse_vector"] == 5.
    for mask, count in (("common", 3), ("noaa", 2), ("persistence", 2), ("both", 1)):
        assert {row["count"] for row in wind["all"][mask].values()} == {count}
    for row in wind["high"]["both"].values():
        assert row == dict(count=0, rmse_u=None, rmse_v=None, rmse_vector=None)


def test_bootstrap_resamples_paired_issues_and_pools_counts():
    a, b = case(), case("2025-03-16")
    # A small issue with one false alarm for WR, one hit-free correct rejection for WE.
    for name, values in b["events"].items():
        if name != "threshold":
            b["events"][name] = values[-1:]
    b["events"]["new"][0] = .6
    b["wind"]["high"][:] = [False, True, False]
    result = report([a, b])
    boot = result["bootstrap"]
    assert boot == report([b, a])["bootstrap"]
    assert boot["draws"] == 10_000 and boot["seed"] == 20261207
    assert boot["issues"] == 2 and boot["scientific_acceptance"] is False
    assert boot["quantiles"] == [.005, .995]
    assert boot["far"]["delta"] == pytest.approx(1/3 - .5)
    assert boot["far"]["lower"] == -.5
    assert boot["far"]["upper"] == pytest.approx(1/3 - .5)
    assert boot["pod"]["delta"] == .5
    assert boot["csi"]["delta"] == pytest.approx(2/3 - 1/3)
    # Drawing only b leaves no observed positives, no WE alarms and no WE CSI denominator.
    rng = np.random.default_rng(20261207)
    supported = (rng.integers(2, size=(10_000, 2)) == 0).any(axis=1).sum()
    for k in ("far", "pod", "csi"):
        assert boot[k]["supported"] == supported
    assert boot["brier"]["supported"] == boot["v_high"]["supported"] == 10_000
    assert boot["v_high"]["delta"] == pytest.approx(np.sqrt(32/3) - 6)
    assert boot["v_high"]["lower"] == -6.
    assert boot["v_high"]["upper"] == -2.


@pytest.mark.parametrize("empty_list", [True, False])
def test_empty_support_is_never_scored_as_perfect(empty_list):
    data = case()
    for group in ("events", "wind"):
        for name, values in data[group].items():
            if name != "threshold":
                data[group][name] = values[:0]
    result = report([] if empty_list else [data])
    json.dumps(result, allow_nan=False)
    assert result["all"]["events"]["old"]["count"] == 0
    assert result["all"]["events"]["old"]["brier"] is None
    for name in ("far", "pod", "csi", "brier", "v_high"):
        assert result["bootstrap"][name] == dict(delta=None, lower=None, upper=None, supported=0)


@pytest.mark.parametrize("group,key,value", [
    ("events", "truth", np.array([0, np.nan, 1, 0])),
    ("events", "old", np.array([0, 1.1, 0, 0])),
    ("events", "new", np.array([np.nan, 1., 0, 0])),
    ("events", "threshold", np.nan),
    ("wind", "new_u", np.array([[0, 1, 2]])),
    ("wind", "control_v", np.array([0, np.nan, 0])),
    ("wind", "noaa_v", np.array([0, np.inf, 0])),
    ("wind", "lead", np.array([0, 24, 48])),
])
def test_invalid_pairs_fail_closed(group, key, value):
    data = case()
    data[group][key] = value
    with pytest.raises(ValueError):
        report([data])


def test_duplicate_issue_and_cutoff_drift_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        report([case(), case("2025-02-01T03:00:00+03:00")])
    other = case("2025-03-01")
    other["events"]["threshold"] = .6
    with pytest.raises(ValueError, match="threshold"):
        report([case(), other])


def test_endpoint_guard_keeps_probability_and_original_threshold():
    data = case()
    with pytest.raises(ValueError, match="Endpoint"):
        report([data], endpoint_guard=True)
    data["events"]["old"][-1] = data["events"]["new"][-1] = .06
    r = report([data], endpoint_guard=True)
    assert r["72"]["events"]["old"] == r["72"]["events"]["new"]
    assert r["all"]["events"]["new"]["fp"] == 1
    assert r["all"]["events"]["new"]["threshold_at_72h"] == .05
