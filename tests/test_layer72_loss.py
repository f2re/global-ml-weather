"""Synthetic checks of the matched false-alarm loss, independent of station data."""
import json

import numpy as np
import pytest

from scripts.layer72_loss import CAP, LAYERS, NearLoss


def test_alarms_only_inclusive_gap_and_issue_filter():
    speeds = [30., 32., np.nextafter(32., np.inf), 30., 29.99, 29.99, 34., 35.]
    loss = NearLoss([1, 0, 0, 0, 0, 1, 1, 0], [72]*8, [30000]*8, speeds, [1, 2, 2, 1, 3, 4, 2, 3])
    assert set(zip(loss._pos, loss._neg)) == {(0, 1), (6, 7)}
    row, = [r for r in loss.audit['groups'] if r['pairs']]
    assert (row['n'], row['events'], row['hits'], row['false']) == (8, 3, 2, 4)
    assert row['pairs'] == row['possible'] == 2
    assert loss.audit['active_groups'] == 1
    assert len(loss.audit['groups']) == 96
    assert len(loss.audit['sample_sha256']) == 64
    json.dumps(loss.audit, allow_nan=False)


def test_random_small_group_matches_exhaustive_pairs_including_ties():
    rng = np.random.default_rng(47)
    n = 113
    y = rng.integers(2, size=n).astype(bool)
    speed = rng.integers(28, 40, size=n)
    issue = rng.integers(4, size=n)
    loss = NearLoss(y, np.full(n, 6), np.full(n, 85000), speed, issue)
    expected = {(i, j) for i in np.flatnonzero(y) for j in np.flatnonzero(~y)
                if min(speed[i], speed[j]) >= 30 and abs(speed[i]-speed[j]) <= 2 and issue[i] != issue[j]}
    assert loss.audit['possible'] == loss.audit['pairs'] == len(expected)
    assert set(zip(loss._pos, loss._neg)) == expected


def test_layer_boundaries_equal_pair_weight_and_exact_gradient():
    p = [100, 10000, 10001, 30000, 30001, 70000, 70001, 95000, 100000]
    loss = NearLoss([1, 0]*4+[0], [3]*9, p, [30]*9, np.arange(9))
    first = loss.audit['groups'][:4]
    assert [r['layer'] for r in first] == list(LAYERS)
    assert [r['pairs'] for r in first] == [1, 1, 1, 2]
    value, grad = loss(np.zeros(9))
    assert value == pytest.approx(np.log(2.))
    np.testing.assert_allclose(grad, [-.1, .1]*3+[-.2, .1, .1])
    z = np.linspace(-1.5, 4., 9)
    eps = 1.e-6
    numeric = [(loss(z+d)[0]-loss(z-d)[0])/(2*eps) for d in eps*np.eye(9)]
    np.testing.assert_allclose(loss(z)[1], numeric, rtol=1.e-6, atol=1.e-9)
    assert loss(z+40.)[0] == pytest.approx(loss(z)[0])


def test_no_cross_lead_or_layer_no_penalty_for_empty_match():
    loss = NearLoss([1, 0, 0, 0], [3, 6, 3, 3], [10000, 10000, 10001, 10000], [30]*4, [7, 2, 3, 7])
    assert loss.audit['active_groups'] == loss.audit['possible'] == loss.audit['pairs'] == 0
    value, grad = loss([0., -1., 2., 3.])
    assert value == 0.
    np.testing.assert_array_equal(grad, np.zeros(4))


def test_reproducible_unique_bounded_sample_with_many_same_issue_exclusions():
    n = 10000
    ids = np.arange(2*n) % 10
    y = np.arange(2*n) < n
    args = y, np.full(2*n, 36), np.full(2*n, 30000.), np.full(2*n, 31.), ids
    loss = NearLoss(*args)
    assert loss.audit == NearLoss(*args).audit
    assert loss.audit['possible'] == n*(n-n//10)
    assert loss.audit['pairs'] == len(set(zip(loss._pos, loss._neg))) == CAP
    assert np.all(ids[loss._pos] != ids[loss._neg])
    assert np.all(y[loss._pos] & ~y[loss._neg])


@pytest.mark.parametrize('index,bad', [
    (0, [1, .5]), (0, np.ma.array([1, 0], mask=[False, True])),
    (1, [0, 3]), (1, [3, 75]), (1, [6, 4]), (2, [99, 100]), (2, [100001, 100]),
    (3, [np.inf, 30.]), (3, [-1., 30.]), (4, [0, .5]), (4, [0]), (4, [-1, 0]),
])
def test_bad_inputs(index, bad):
    args = [[1, 0], [6, 6], [10000]*2, [30.]*2, [0, 1]]
    args[index] = bad
    with pytest.raises(ValueError):
        NearLoss(*args)
