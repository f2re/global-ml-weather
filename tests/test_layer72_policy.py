import numpy as np
import pytest

from scripts.layer72_policy import ARMS, apply, calibrate, threshold


def sample():
    y = np.arange(15) < 10
    base = np.arange(15) < 13
    p = np.array([.7]*10+[.5]*5)
    return dict(event=y, base=base, lead=np.full(15, 3), pa=np.full(15, 10000.), **{k: p for k in ARMS})


def complete():
    rows = {k: np.tile(v, 24) for k, v in sample().items()}
    rows['lead'] = np.repeat(np.arange(3, 73, 3), 15)
    return rows


def test_zero_event_lead_keeps_speed_control():
    x = complete()
    x['event'][:15] = False
    for policy in calibrate(x).values():
        assert policy['3/p_le_100']['cut'] is None
        assert policy['6/p_le_100']['cut'] == .7


def test_ties_and_insufficient_information():
    x = sample()
    y, b = x['event'], x['base']
    assert threshold(y, b, np.full(15, .9))['reason'] == 'no_safe_cut'
    assert threshold(y, b, x['layer_near'])['cut'] == .7
    assert threshold(y[:9], b[:9], np.full(9, .5))['cut'] is None
    with pytest.raises(ValueError):
        threshold(y, b, np.full(15, np.nan))
    with pytest.raises(ValueError):
        calibrate(dict(x, lead=np.full(15, 6)))


def test_apply_only_on_qualified_groups():
    x = complete()
    x['event'][15:30] = False
    policy = calibrate(x)
    assert len(policy['layer_near']) == 96
    new = {k: np.array([.69, .7, .69, .9]) for k in ARMS}
    args = (np.array([3, 3, 3, 6]), np.array([9900., 10000., 10001., 9000.]),
            np.array([True, False, True, False]), new)
    for a in apply(policy, *args).values():
        assert a.tolist() == [False, True, True, False]
    del policy['layer_near']['6/p_gt_700']
    with pytest.raises(ValueError):
        apply(policy, *args)
