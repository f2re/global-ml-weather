"""Synthetic ranking objective, coverage, sampling and numerical checks."""
import json

import numpy as np
import pytest

from scripts.rank72_loss import CAP, LAYERS, LEADS, RankLoss


def test_analytic_gradient_and_invariance_to_group_offset():
    loss = RankLoss([1, 1, 0, 0, 1, 0, 1], [3]*4+[72]*3,
                    [25000]*4+[10000]*2+[50000], [28., 40., 30., 9., 35., 20., 35.],
                    [1, 2, 2, 3, 0, 1, 2])
    z = np.array([.7, -1.4, -.5, .1, 1.6, -2., .1])
    value, grad = loss(z)
    eps = 1.e-6
    approx = [(loss(z+d)[0]-loss(z-d)[0])/(2*eps) for d in eps*np.eye(len(z))]
    np.testing.assert_allclose(grad, approx, rtol=1.e-6, atol=1.e-9)
    assert grad[-1] == 0.
    assert grad.sum() == pytest.approx(0.)
    assert loss(z+[1., 1., 1., 1., 4., 4., 7.])[0] == pytest.approx(value)
    assert loss.audit['active_groups'] == 2
    assert loss.audit['pairs'] == 5
    assert len(loss.audit['groups']) == 96
    json.dumps(loss.audit, allow_nan=False)


def test_exact_boundary_ownership_and_equal_group_weights():
    # The final group contains six pairs and the other groups one each.
    p = [100, 10000, 10001, 30000, 30001, 70000, 70001, 90000, 95000, 99000, 100000]
    loss = RankLoss([1, 0]*4+[1, 0, 0], [3]*len(p), p, [30]*len(p), [1]*len(p))
    rows = loss.audit['groups'][:4]
    assert [r['layer'] for r in rows] == list(LAYERS)
    assert [r['pairs'] for r in rows] == [1, 1, 1, 6]
    assert sum(r['n'] for r in loss.audit['groups']) == len(p)
    value, grad = loss(np.zeros(len(p)))
    assert value == pytest.approx(np.log(2))
    for sel in ([0, 1], [2, 3], [4, 5], [6, 7, 8, 9, 10]):
        assert np.abs(grad[sel]).sum() == pytest.approx(.25)


def test_empty_and_single_class_groups_are_excluded_without_crossing_strata():
    loss = RankLoss([1, 0, 0], [3, 6, 3], [50000, 50000, 80000], [20., 40., 30.], [1, 2, 3])
    assert loss.audit['pairs'] == loss.audit['active_groups'] == 0
    assert {r['lead'] for r in loss.audit['groups']} == set(LEADS)
    assert sum(r['n'] == 0 for r in loss.audit['groups']) == 93
    value, grad = loss([0., 2., -3.])
    assert value == 0.
    np.testing.assert_array_equal(grad, np.zeros(3))


def test_control_errors_near_threshold_and_different_issues_get_higher_weight():
    # At tied logits, gradient magnitudes reflect endpoint weights exactly.
    loss = RankLoss([1, 0, 0, 0, 0], [6]*5, [40000]*5, [30., 25., 35., 30., 30.], [0, 0, 0, 0, 1])
    _, grad = loss([0.]*5)
    np.testing.assert_allclose(grad[1:]/grad[1], [1., 2., 6., 12.])
    row, = [r for r in loss.audit['groups'] if r['pairs']]
    assert row['cross_issue'] == 1 and row['with_false'] == 3
    misses = RankLoss([1, 1, 0], [6]*3, [40000]*3, [25., 35., 30.], [1, 1, 1])
    _, g = misses([0., 0., 0.])
    assert g[0] == pytest.approx(2*g[1])
    assert g[0] < g[1] < 0 < g[2]


def test_stable_extreme_logit_differences():
    loss = RankLoss([1, 0], [72, 72], [25000, 25000], [0, 50], [0, 1])
    value, grad = loss([-1000., 1000.])
    assert value == pytest.approx(2000.)
    np.testing.assert_array_equal(grad, [-1., 1.])
    assert loss([1000., -1000.])[0] == 0.


def test_seeded_bounded_sample_keeps_singleton_miss_and_false_alarm():
    n = 1000
    y = np.arange(n) < n//2
    speed = np.where(y, 35., 20.)
    speed[[0, n-1]] = [29., 30.]
    args = y, np.full(n, 12), np.full(n, 30000.), speed, np.arange(n)
    first, second = RankLoss(*args), RankLoss(*args)
    assert first.audit == second.audit
    row, = [r for r in first.audit['groups'] if r['pairs']]
    assert row['joint_errors'] == 1
    assert row['cross_issue'] == row['pairs'] == CAP
    assert len(set(zip(first._pos, first._neg))) == CAP
    z = np.linspace(-.4, 1., n)
    np.testing.assert_array_equal(first(z)[1], second(z)[1])


@pytest.mark.parametrize('index,bad', [
    (0, []), (0, [.5, 0]), (0, [1, np.nan]), (0, np.ma.array([1, 0], mask=[True, False])),
    (1, [0, 3]), (1, [72, 75]), (1, [3.5, 3]), (2, [99, 30000]), (2, [100001, 30000]),
    (3, [np.inf, 0]), (3, [-.1, 2.]), (3, [[0., 40.]]), (4, [-1, 0]), (4, [1.5, 2]),
    (4, [0]), (4, [0, np.nan]),
])
def test_bad_inputs(index, bad):
    args = [[1, 0], [3, 3], [50000, 50000], [33., 25.], [1, 2]]
    args[index] = bad
    with pytest.raises(ValueError):
        RankLoss(*args)


@pytest.mark.parametrize('z', [[0.], [[0., 1.]], [np.nan, 2.], [0., np.inf]])
def test_bad_logits(z):
    loss = RankLoss([1, 0], [3, 3], [90000, 90000], [40., 15.], [1, 2])
    with pytest.raises(ValueError):
        loss(z)
