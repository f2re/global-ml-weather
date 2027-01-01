"""GUARD72 objectives and hard, integer-count lead gates."""
import json

import numpy as np
import pytest
from scipy.special import expit

from scripts.guard72_loss import LEADS, LeadLoss


@pytest.mark.parametrize('far,recall', [(0, 0), (1.5, 0), (0, 2.), (1.5, 2.)])
def test_gradient_matches_finite_differences(far, recall):
    # At +3 h soft alerts sum to <1. At +6 h the regular FAR applies.
    loss = LeadLoss([1, 0, 1, 0, 0, 1, 0], [3, 3, 6, 6, 6, 9, 72],
                    [1, 0, 1, 1, 0, 0, 1], threshold=.4, temperature=.7,
                    far_weight=far, recall_weight=recall)
    z = np.array([-1., -1.2, -.6, .5, .9, .2, -.1])
    value, grad = loss(z)
    eps = 1e-6
    approx = [(loss(z+d)[0]-loss(z-d)[0])/(2*eps) for d in eps*np.eye(len(z))]
    np.testing.assert_allclose(grad, approx, atol=1e-8, rtol=1e-6)
    audit = loss.summary(z)
    assert value == pytest.approx(audit['bce']+audit['far_penalty']+audit['recall_penalty'])
    for lead in ('3', '6'):
        assert audit['by_lead'][lead]['soft_far_excess'] > 0
        assert audit['by_lead'][lead]['soft_pod_deficit'] > 0


def test_increasing_false_alarm_cannot_reduce_penalty_at_sparse_lead():
    loss = LeadLoss([1, 0], [3, 3], [1, 0], temperature=1.)
    costs = [loss.summary([-3., z])['far_penalty'] for z in [-6., -5., -4., -3., -2.]]
    assert np.all(np.diff(costs) > 0)


def test_plain_bce_stable_with_extreme_logits():
    event = np.array([0, 1, 1, 0])
    loss = LeadLoss(event, [3]*4, event, far_weight=0, recall_weight=0)
    z = np.array([1000., -1000., .3, -.7])
    value, grad = loss(z)
    assert value == pytest.approx((2000.+np.log1p(np.exp(-.3))+np.log1p(np.exp(-.7)))/4)
    np.testing.assert_allclose(grad, (expit(z)-event)/4)


def test_macro_penalties_keep_the_rare_lead():
    # Only the rare +72 h lead violates either constraint. FAR = POD = .5.
    y = [1, 0]*50 + [1, 0]
    loss = LeadLoss(y, [3]*100+[72]*2, [1]*100+[1, 0])
    z = [10., -10.]*50 + [0., 0.]
    audit = loss.summary(z)
    assert audit['far_penalty'] == pytest.approx(.55**2/2)
    assert audit['recall_penalty'] == pytest.approx(.5**2/2)
    assert audit['impossible'] == [72]


def test_no_alerts_no_events_no_control_and_absent_leads():
    loss = LeadLoss([1, 0, 1, 0], [3, 3, 6, 9], [1, 1, 0, 1])
    z = [-1000., -1000., 1., 1.]
    audit = loss.summary(z)
    assert audit['undefined'] == list(LEADS)
    assert audit['lost_hits'] == [3]
    assert not audit['all_pass']
    row = audit['by_lead']['3']
    assert row['new']['far'] is None and row['new']['pod'] == 0
    assert row['soft_far_excess'] == pytest.approx(.55)
    assert row['soft_pod_deficit'] == 1.
    assert audit['by_lead']['6']['base']['far'] is None
    assert audit['by_lead']['6']['soft_far_excess'] is None
    assert audit['by_lead']['9']['base']['pod'] is None
    assert audit['by_lead']['9']['soft_pod_deficit'] is None
    assert audit['by_lead']['72']['n'] == 0
    assert loss(z)[1][0] < 0
    json.dumps(audit, allow_nan=False)


def test_exact_five_points_and_threshold_ties_on_every_lead():
    y = np.tile([1]*19+[0], 24)
    loss = LeadLoss(y, np.repeat(LEADS, 20), np.ones_like(y))
    z = np.where(y, 0., -1.)
    audit = loss.summary(z)
    assert audit['all_pass'] and audit['pass'] == list(LEADS)
    assert audit['impossible'] == []
    assert audit['by_lead']['72']['gate'] == dict(status='pass', reduction=5., change=0.)
    z[0] = -1.
    worse = loss.summary(z)
    assert not worse['all_pass'] and worse['fail'] == worse['lost_hits'] == [3]
    assert worse['by_lead']['3']['gate']['reduction'] == 5.


def test_paired_hits_and_insufficient_far_change():
    loss = LeadLoss([1, 1, 0], [3]*3, [1, 0, 1])
    row = loss.summary([-1., 1., 1.])['by_lead']['3']
    assert row['lost'] == row['gained'] == 1
    assert row['base'] == row['new']
    assert row['gate'] == dict(status='fail', reduction=0., change=0.)


@pytest.mark.parametrize('args', [
    ([], [], []), ([1], [3, 3], [0]), ([1], [4], [0]), ([1], [3.1], [0]),
    ([1], [0], [0]), ([1], [75], [0]), ([1], [3], [.1]), ([np.nan], [3], [0]),
    ([[1]], [3], [0]), (np.ma.array([1], mask=True), [3], [0]),
])
def test_reject_bad_or_unpaired_data(args):
    with pytest.raises(ValueError):
        LeadLoss(*args)


@pytest.mark.parametrize('params', [
    dict(temperature=0), dict(temperature=np.nan), dict(threshold=0), dict(threshold=True),
    dict(reduction=-.01), dict(far_weight=-1), dict(recall_weight=np.inf),
])
def test_reject_bad_parameters(params):
    with pytest.raises(ValueError):
        LeadLoss([1], [3], [1], **params)


@pytest.mark.parametrize('bad', [[1., 2.], [[1.]], [np.nan], [np.inf]])
def test_reject_invalid_logits(bad):
    loss = LeadLoss([1], [3], [1])
    with pytest.raises(ValueError):
        loss(bad)
    with pytest.raises(ValueError):
        loss.summary(bad)
