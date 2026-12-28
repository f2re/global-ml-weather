"""Synthetic checks of weighted wind classification, independent of weather archives."""
import json

import numpy as np
import pytest
from scipy.special import expit, logit

from global_weather import wind_hard as wh


def sample():
    speed = np.tile([24., 29., 30., 32., 36.], 40)
    lead = np.tile([3, 72], 100)
    x = np.zeros((len(speed), 10))
    x[:, 0] = speed
    x[:, 7] = np.log(50000.)
    y = (speed >= 32) | ((speed == 30) & (lead == 3))
    return x, speed, lead, y


def test_cost_weights_and_unshifted_population_optimum():
    y = np.array([0, 0, 0, 0, 0, 1], dtype=bool)
    speed = np.array([25., 27.5, 30., 32.5, 35., 30.])
    weights, offset = wh._weights(speed, y, True)
    np.testing.assert_allclose(weights, [1, 2, 3, 2, 1, 1])
    np.testing.assert_allclose(np.exp(offset), [1, 2, 3, 2, 1, 3])
    # At the same forecast speed, the weighted gradient vanishes at the
    # empirical event logit despite the threefold negative class penalty.
    w, shift = wh._weights(np.full(6, 30.), y, True)
    assert np.sum(w*(y-expit(logit(y.mean())-shift))) == pytest.approx(0.)
    w, shift = wh._weights(speed, y, False)
    assert np.all(w == 1.) and np.all(shift == 0.)


@pytest.mark.parametrize("hard", [False, True])
def test_deterministic_replay_and_batch_invariance(hard, monkeypatch):
    x, speed, lead, y = sample()
    monkeypatch.setattr(wh, "SAMPLE", 100)
    m = wh.fit(x, speed, lead, y, hard=hard)
    assert m == wh.fit(x, speed, lead, y, hard=hard)
    assert m["sample"] == 100 and m["train_pairs"] == 200
    assert m["upweighted"] == (60 if hard else 0)
    copy = json.loads(json.dumps(m, allow_nan=False))
    p = wh.predict(copy, x, speed, lead)
    assert np.all((0 < p) & (p < 1))
    assert p[speed == 36].min() > p[speed == 24].max()
    np.testing.assert_array_equal(wh.predict(m, x[:8], speed[:8], lead[:8]), p[:8])
    assert wh.predict(m, x[:0], speed[:0], lead[:0]).shape == (0,)


def test_constant_inputs_keep_base_rate_and_reject_corruption():
    x, speed, lead, y = sample()
    x[:] = 0.
    speed[:] = 30.
    lead[:] = 3
    m = wh.fit(x, speed, lead, y, hard=True)
    np.testing.assert_allclose(wh.predict(m, x, speed, lead), y.mean())
    with pytest.raises(ValueError):
        wh.predict(m, x[:, :-1], speed, lead)
    m["trees"][0]["values"][0] = np.nan
    with pytest.raises(ValueError):
        wh.predict(m, x, speed, lead)


def test_boundary_and_feature_guards():
    x, speed, lead, y = sample()
    cuts, bins = wh._bin(np.column_stack((speed, lead, x)))
    boundary = np.flatnonzero(cuts[0] == 30.).item()
    np.testing.assert_array_equal(bins[0] > boundary, speed >= 30)
    for invalid in (np.zeros_like(y), ~np.zeros_like(y), y.astype(float)+.5, y[:-1]):
        with pytest.raises(ValueError):
            wh.fit(x, speed, lead, invalid, hard=True)
    with pytest.raises(ValueError):
        wh.fit(x, speed, lead+1, y, hard=True)
    with pytest.raises(ValueError):
        wh.fit(x[:, :-1], speed, lead, y, hard=False)
    x[3, 2] = np.nan
    with pytest.raises(ValueError):
        wh.fit(x, speed, lead, y, hard=True)
