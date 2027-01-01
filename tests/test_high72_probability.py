"""Synthetic regressions for the HIGH72 probability head and its alert policy."""
import json

import numpy as np
import pytest

from global_weather import high72_probability as risk


def sample(year):
    issue = np.repeat(np.arange(12), 8)
    speeds = np.tile([8., 14., 21., 26., 27., 32., 38., 43.], 12)
    return dict(u=speeds, v=np.zeros_like(speeds),
                pa=np.tile([50000., 20000., 10000., 1000.], 24),
                lat=np.where(issue % 2, 45., -32.),
                hours=np.tile([3., 3.01, 12., 72.], 24), month=issue+1,
                issue=issue, year=np.full_like(issue, year),
                event=np.tile([False, False, False, True, False, True, False, True], 12),
                base=speeds >= 30.)


def test_json_causal_prediction_and_issue_folds():
    train = sample(2024)
    validation = sample(2025)
    model = json.loads(json.dumps(risk.fit(train, validation), allow_nan=False))
    assert model["calibration"]["issues_per_fold"] == [3]*4
    assert model["calibration"]["rows_per_fold"] == [24]*4
    rows = model["validation"]["by_lead"]
    assert len(rows) == 24
    assert rows["3"]["n"] == rows["6"]["n"] == 24
    assert all(row["hits"] >= row["base_hits"] for row in rows.values())
    features = {k: validation[k] for k in risk.INPUTS}
    p = risk.predict(model, features)
    assert np.isfinite(p).all() and (0 <= p).all() and (p <= 1).all()
    assert p.std() > 0
    alert = risk.decide(model, features)
    np.testing.assert_array_equal(alert, p >= model["threshold"])
    assert int(alert.sum()) == model["validation"]["alerts"]
    np.testing.assert_allclose(risk.predict(model, {k: a[:1] for k, a in features.items()}), p[:1])
    changed = dict(validation, base=~validation["base"], event=~validation["event"])
    other = risk.fit(train, changed)
    for key in ("coefficients", "calibration", "balance"):
        assert other[key] == model[key]
    np.testing.assert_array_equal(risk.predict(model, changed), p)


def test_raking_reduces_imbalance_but_caps_rare_rows():
    year = np.repeat([2023, 2024], [1, 99])
    weights, info = risk._balance(dict(year=year))
    assert weights.min() >= .25 and weights.max() <= 4.
    assert weights.mean() == pytest.approx(1.)
    assert 1 < weights[0] <= 4
    assert info["margins"]["year"]["counts"] == [1, 99]
    assert sum(info["margins"]["year"]["mass"]) == pytest.approx(100.)
    assert info["effective_n"] < 100


def test_threshold_preserves_sparse_lead_and_whole_ties():
    lead = np.array([3, 3, 3, 6, 6, 6])
    truth = np.array([1, 1, 0, 1, 0, 0], dtype=bool)
    base = np.array([1, 0, 0, 1, 0, 0], dtype=bool)
    p = np.array([.9, .85, .8, .4, .4, .1])
    threshold, audit = risk._threshold(truth, base, lead, p)
    assert threshold == .4
    assert (audit["hits"], audit["alerts"]) == (3, 5)
    assert audit["by_lead"]["6"]["hits"] == 1
    assert audit["by_lead"]["9"]["n"] == 0
    # Equal precision prefers higher recall.
    cut, _ = risk._threshold(np.array([True, True]), np.array([False, False]),
                             np.array([3, 6]), np.array([.7, .6]))
    assert cut == .6


def test_probability_scores_reliability_and_empty_slices():
    score = risk.metrics([False, True, False, True], [0., .75, .25, 1.])
    assert score["brier"] == pytest.approx(.03125)
    assert score["logloss"] == pytest.approx(-.5*np.log(.75))
    assert score["ece"] == pytest.approx(.125)
    assert score["reliability"][-1]["count"] == 1
    assert score["reliability"][7]["observed"] == 1.
    empty = risk.metrics([], [])
    assert empty["n"] == 0 and all(empty[k] is None for k in ("brier", "logloss", "ece"))
    assert all(b["predicted"] is None and b["observed"] is None for b in empty["reliability"])
    assert np.isfinite(risk.metrics([True, False], [0., 1.])["logloss"])
    with pytest.raises(ValueError):
        risk.metrics([True], [np.nan])


@pytest.mark.parametrize(("key", "bad"), [
    ("month", 0.), ("month", 2.5), ("hours", 2.99), ("hours", 72.01),
    ("pa", 99.), ("pa", 100001.), ("lat", -91.), ("u", np.nan), ("v", np.inf),
])
def test_reject_bad_features_before_inference(key, bad):
    x = sample(2024)
    x[key] = np.full(len(x[key]), bad)
    with pytest.raises(ValueError):
        risk.predict({}, x)


def test_reject_overlapping_years_sparse_issues_and_missing_events():
    train = sample(2024)
    with pytest.raises(ValueError, match="later years"):
        risk.fit(train, train)
    with pytest.raises(ValueError, match="Insufficient training issues"):
        risk.fit(dict(train, issue=train["issue"] % 3), sample(2025))
    with pytest.raises(ValueError, match="Both wind classes"):
        risk.fit(dict(train, event=np.zeros_like(train["event"])), sample(2025))
