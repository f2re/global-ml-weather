from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from global_weather.observations import utc
from global_weather.stable_weighting import effective_size, epoch_order, weights
from global_weather.strata_extremes import prepare_pairs
from scripts.anomaly_train import segments, window
from scripts.exchange72_train import model
from test_exchange72_train import fixture


def test_every_date_present_and_each_year_season_has_equal_mass():
    dates = [datetime(year, month, day, tzinfo=timezone.utc)
             for year in range(2005, 2025) for month in (1, 4, 7, 10)
             for day in range(1, 2 if year < 2023 else 22)]
    w = weights(dates)
    assert w.shape == (240,) and w.dtype == np.float64
    assert w.mean() == pytest.approx(1.)
    np.testing.assert_allclose(w[:72], 3.)
    np.testing.assert_allclose(w[72:].reshape(8, 21).sum(1), 3.)
    assert effective_size(w) == pytest.approx(240**2 / (72 * 9 + 168 / 49))
    order = epoch_order(np.random.default_rng(5).permutation(240), len(dates))
    assert order.dtype == np.int64
    np.testing.assert_array_equal(weights([dates[i] for i in order]), w[order])


def test_fit_fold_recomputes_weights_with_only_present_years_and_utc_dates():
    dates = ['2019-02-01T00:00Z', '2019-12-31T23:00Z', '2024-03-01T01:00+02:00',
             '2024-03-01T00:00Z']
    np.testing.assert_allclose(weights(dates), [2/3, 2/3, 4/3, 4/3])
    np.testing.assert_array_equal(weights(dates[2:]), [1., 1.])
    assert effective_size([1., 1.]) == pytest.approx(2.)


@pytest.mark.parametrize('dates', [[], [None], ['2023-01-01'],
                                   ['2023-01-01T00:00Z', '2022-12-31T23:00-01:00']])
def test_invalid_issue_times(dates):
    with pytest.raises(ValueError):
        weights(dates)


@pytest.mark.parametrize('order,n', [([], 0), ([0], True), ([0, 0], 2), ([1], 2), ([0, 2], 2),
                                     ([1, -1], 2), ([0., 1.], 2), ([False, 1], 2), ([[0]], 1)])
def test_reject_incomplete_or_repeated_epoch(order, n):
    with pytest.raises(ValueError):
        epoch_order(order, n)


@pytest.mark.parametrize('bad', [0., -1., float('inf'), float('nan'), True, '1'])
def test_invalid_weights(bad):
    with pytest.raises(ValueError):
        effective_size([bad])
    with pytest.raises(ValueError):
        window(None, None, None, .2, loss_weight=bad)


@pytest.mark.parametrize('branch,factor', [('wind', .5), ('thermal', 2.)])
def test_every_segment_scales_gradients_and_preserves_raw_metrics(branch, factor):
    grid, shared, parent, a, b = fixture()
    core = model(grid, shared, parent, .04 if branch == 'wind' else 0.)
    b['rows'] += [dict(r, observed_at='2023-02-06T00:00:00Z', profile_id='last') for r in b['rows']]
    b['scales'] = torch.ones(len(b['rows']))
    groups = segments(grid, utc(a['issue']), b, 4)
    pairs = {s: prepare_pairs(rows, a['issue']) for s, _, rows, _, _ in groups}

    def gradients(**kwargs):
        core.zero_grad(set_to_none=True)
        raw, _, counts = window(core, grid, (a, b, groups), .2, specialist=branch,
                                strata=(.05, pairs), **kwargs)
        assert core.dynamic.weight.grad.norm() > 0
        return raw, counts, {k: p.grad.clone() for k, p in core.named_parameters() if p.grad is not None}

    ref, support, original = gradients()
    result, counts, changed = gradients(loss_weight=factor)
    np.testing.assert_array_equal(ref, result)
    np.testing.assert_array_equal(support, counts)
    if branch == 'wind':
        assert counts[0, 0] == counts[-1, 0] == 1
    assert original.keys() == changed.keys()
    for name, g in original.items():
        torch.testing.assert_close(changed[name], factor * g)
