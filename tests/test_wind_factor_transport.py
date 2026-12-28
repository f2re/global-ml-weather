"""Analytic direction, history masks and trainability of WF transport."""
from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from global_weather.station_climatology import StationClimatology
from global_weather.wind_factor_transport import K, WIDTH, Transport, features

ISSUE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _example(n):
    x = np.full((12, n, 6), np.nan)
    climate = StationClimatology(np.zeros_like(x), np.ones(6), monthly_counts=np.ones_like(x, dtype=int))
    return x, climate


def test_east_across_dateline_and_crosswind():
    coords = [[0., 179.5], [0., -179.5]]
    x, climate = _example(2)
    x[-1, 0, 2:4] = 10., 0.
    result = features(x, np.isfinite(x), coords, ISSUE, climate)
    assert result.shape == (24, 2, K, WIDTH)
    assert result.dtype == np.float32
    assert not result[:, 0].any() and not result[:, :, 1:].any()
    first = result[0, 1, 0]
    km = 6371*np.pi/180
    assert first[0] == 1
    assert first[1] == pytest.approx(np.exp(-km/1200 - .5*((km-108)/380)**2))
    assert first[6] == pytest.approx(10/np.sqrt(2))
    assert first[7] == 0.
    x[-1, 0, 2:4] = -10., 0.
    reverse = features(x, np.isfinite(x), coords, ISSUE, climate)
    assert (reverse[:, 1, 0, 1] < result[:, 1, 0, 1]).all()
    x[-1, 0, 2:4] = 0., 10.
    cross = features(x, np.isfinite(x), coords, ISSUE, climate)
    assert cross[0, 1, 0, 7] == pytest.approx(10/np.sqrt(2))
    assert cross[0, 1, 0, 5] == pytest.approx(np.arcsinh(-108/380))


def test_latest_pair_previous_month_and_independent_support():
    coords = [[0., 0.], [1., 0.]]
    x, climate = _example(2)
    x[-2, 0, [0, 2, 3, 4]] = 270., 0., 4., 950.
    x[0, 0, [2, 3, 4]] = 0., 3., 954.
    x[-1, 0, 2] = 20.  # no simultaneous V
    climate.monthly[11, 0, 0] = 273.
    m = np.isfinite(x)
    edge = features(x, m, coords, ISSUE, climate)[0, 1, 0]
    assert edge[3] == pytest.approx(1/12)
    assert edge[4] == pytest.approx(np.arcsinh((6371*np.pi/180 - 3.6*4*4)/390))
    np.testing.assert_allclose(edge[6:], [4/np.sqrt(2), 0., 4/np.sqrt(2), 2/12,
                                         1/np.sqrt(2), 1., -3., 1., -4., 1.])
    climate.monthly_counts[11, 0, 0] = 0
    m[0, 0, 4] = False
    edge = features(x, m, coords, ISSUE, climate)[0, 1, 0]
    assert not edge[12:].any()
    assert m[-2, 0, 0]


def test_filter_before_truncation_no_self_or_remote_sources():
    coords = [[0., lon] for lon in (0, 0, 1, 2, 3, 4, 5, 6, 30)]
    x, climate = _example(len(coords))
    x[-1, :, 2:4] = 0.
    x[-1, 2, 3] = np.nan
    result = features(x, np.isfinite(x), coords, ISSUE, climate)
    np.testing.assert_allclose(result[0, 0, :, 2], np.arange(2, 6)*6371*np.pi/180/1200)
    assert result[0, 0, :, 0].all()  # calm is available
    assert not result[:, -1].any()
    assert not features(x, np.zeros_like(x, dtype=bool), coords, ISSUE, climate).any()
    with pytest.raises(ValueError, match="Nonfinite"):
        features(x, np.ones_like(x, dtype=bool), coords, ISSUE, climate)


def test_message_gradients_mask_and_permutation():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net = Transport()
        x = torch.rand(3, K, WIDTH)
    x[..., 0] = 1.
    x[0, :, 0] = 0.
    x[1, -1, 0] = 0.
    x.requires_grad_()
    y = net(x)
    assert y.shape == (3, 8)
    assert torch.count_nonzero(y[0]) == 0
    torch.testing.assert_close(y, net(x.flip(1)))
    y.square().sum().backward()
    for p in net.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert torch.count_nonzero(x.grad[1, -1, 1:]) == 0
    assert x.grad[2, :, 6:8].abs().sum() > 0
