"""Synthetic boundary tests. None of these samples establish weather skill."""
import json

import numpy as np
import pytest

from global_weather.wind_probability import _policy, fit, predict


def sample(lead):
    # A causal feature separates the two classes even at equal wind speed.
    x = np.tile([-1., 1., -1., 1.], 10)
    speed = np.tile([29., 29., 30., 30.], 10)
    return x[:, None], speed, np.full(len(x), lead), x > 0


def test_model_round_trip_train_only_and_fallback():
    train, validation = sample(3), sample(72)
    x, speed, lead, y = validation
    model = fit(train, validation)
    assert model["calibration"]["brier"] <= model["calibration"]["raw_brier"]
    assert model["policy"]["72"]["status"] == "selected"
    assert model["policy"]["3"]["status"] == "undefined"
    assert len(model["policy"]) == 24
    loaded = json.loads(json.dumps(model, allow_nan=False))
    p, alert = predict(loaded, x, speed, lead)
    assert np.array_equal(alert, y)
    assert p[y].min() > p[~y].max()
    _, fallback = predict(loaded, *train[:3])
    assert np.array_equal(fallback, speed >= 30.)
    assert np.array_equal(x[:, 0], np.tile([-1., 1., -1., 1.], 10))

    # Neither the weights nor the train normalization depend on validation.
    changed = fit(train, (x+50., speed+1., lead, ~y))
    for field in ("mean", "std", "weights"):
        assert np.allclose(changed[field], model[field])
    assert changed["policy"]["72"]["status"] != "selected"


def test_two_points_exactly_and_tied_scores():
    y = np.arange(50) < 49
    speed = np.full(50, 30.)
    p = np.where(y, .75, .25)
    rule = _policy(p, speed, y)
    assert rule["status"] == "selected"
    assert (rule["hits"], rule["alerts"]) == (49, 49)
    assert rule["reference_alerts"] == 50
    assert .25 < rule["threshold"] <= .75
    assert _policy(np.full(50, .5), speed, y)["status"] == "infeasible"
    # One false alert out of 51 cannot improve by two percentage points.
    assert _policy(np.r_[p, .75], np.r_[speed, 30.], np.r_[y, True])["status"] == "infeasible"


def test_fewer_false_alerts_cannot_compensate_for_lost_hits():
    y = np.arange(40) < 20
    speed = np.full(40, 31.)
    p = np.where(np.arange(40) < 19, .9, .1)
    assert _policy(p, speed, y)["status"] == "infeasible"


@pytest.mark.parametrize("events,alerts,expected", [
    (0, 15, "undefined"), (15, 0, "undefined"), (9, 20, "sparse"), (12, 7, "sparse"),
])
def test_undefined_and_sparse(events, alerts, expected):
    truth = np.arange(20) < events
    speed = np.where(np.arange(20) < alerts, 30., 20.)
    rule = _policy(truth.astype(float), speed, truth)
    assert rule["status"] == expected
    assert rule["threshold"] is None
    assert rule["alerts"] == alerts


@pytest.mark.parametrize("column,bad", [(0, np.nan), (1, -1.), (2, 4), (2, 75), (3, 2)])
def test_reject_invalid_samples(column, bad):
    data = [a.astype(float) for a in sample(3)]
    data[column][0] = bad
    with pytest.raises(ValueError):
        fit(data, sample(6))


def test_reject_missing_class_and_incompatible_schema():
    train = sample(3)
    with pytest.raises(ValueError):
        fit((*train[:3], np.zeros_like(train[3])), sample(6))
    model = fit(train, sample(6))
    with pytest.raises(ValueError):
        predict(model, np.zeros((40, 3)), *train[1:3])
    model["policy"]["3"]["status"] = "selected"
    with pytest.raises(ValueError):
        predict(model, *train[:3])
