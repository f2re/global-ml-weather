from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from global_weather.station_tail import choose, context_for_hour, extra, hourly_context, objective, regional_weights, TailHead
from scripts.train_wind_tail import normalise


def test_tail_threshold_preserves_ties_and_falls_back():
    y = np.array([True, True, False, False])
    wg = np.array([.6, .1, .5, .1])
    p = np.array([.8, .7, .7, .1])
    result = choose(p, y, wg, .5)
    assert result["replace"] and result["raw_cut"] == .7 and result["raw_pod"] == 1.
    assert result["raw_far"] == pytest.approx(1/3)
    assert not choose(np.ones(4), y, wg, .5)["replace"]
    with pytest.raises(ValueError):
        choose(p, ~np.ones(4, bool), wg, .5)
    assert not choose(y.astype(float), y, np.ones(4), .5)["replace"]


def test_sparse_context_single_half_weight_observation():
    start = datetime(2023, 12, 31, 22, tzinfo=timezone.utc)
    data = SimpleNamespace(values=np.zeros((3, 1, 6)), mask=np.zeros((3, 1, 6), bool))
    data.values[1, 0, 2:4] = [3., 4.]
    data.mask[1, 0, 2:4] = True
    context = hourly_context(data, start, 3, np.ones((12, 1, 3)))
    assert context[0, 10, 23, 0, :2].tolist() == [5., 0.]
    assert context[1, 10, 23, 0, :2].tolist() == [0., 0.]
    after = datetime(2026, 11, 1, 23, tzinfo=timezone.utc)
    assert context_for_hour(context, after)[0, :2].tolist() == [5., 0.]


def test_tail_context_missing_single_spike_and_dateline():
    w = regional_weights(np.array([[45, 179], [45, -179], [45, 0]]))
    assert w[0, 1] > .1 and not w[2].any() and not w.diagonal().any()
    raw = np.full((12, 3, 6), np.nan)
    mask = np.zeros_like(raw, bool)
    raw[-1, 0, 2:4] = (3., 4.)
    mask[-1, 0, 2:4] = True
    climate = SimpleNamespace(monthly=np.zeros_like(raw), std=np.ones(6))
    ctx = np.zeros((2, 12, 24, 3, 4))
    ctx[0] = 2.
    def read():
        return extra(raw, mask, datetime(2023, 1, 5, tzinfo=timezone.utc), climate,
                     np.ones((12, 3, 3)), ctx, w)
    x = read()
    assert not x[..., :2].any()
    ctx[0] = 10.
    assert np.array_equal(x, read())
    raw[-2, 0, 2:4] = 0.
    mask[-2, 0, 2:4] = True
    assert read()[0, 0, 0] == pytest.approx(5/np.sqrt(2))


def test_tail_loss_has_independent_support_and_gradients():
    model = TailHead(3)
    y = torch.ones((5, 4))
    valid = torch.ones_like(y, dtype=torch.bool)
    valid[0, 1:3] = False
    p = model(torch.randn(5, 3), torch.zeros(5))
    loss = objective(p, y, valid)
    changed = y.clone()
    changed[0, 1:3] = 0.
    assert loss == objective(p, changed, valid)
    loss.backward()
    assert all(a.grad.isfinite().all() and a.grad.abs().sum() > 0 for a in model.parameters())
    assert (p[:, 3] >= 0.).all()
    x = normalise(np.array([1., 100., 1000.]), {"center": 0., "scale": 1.})
    assert (np.diff(x) > 0).all()
