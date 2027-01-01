import json

import numpy as np
import pytest

from scripts.dual72_policy import apply, calibrate

CELL = '3/p_le_100'


def sample():
    # Eight hits, two misses, two false alarms and two correct rejections.
    # Both false alarms tie with one hit. Only one miss is recoverable.
    i = np.arange(14)
    x = dict(lead=np.full(14, 3), pa=np.full(14, 10000.), year=np.full(14, 2014),
             month=np.full(14, 12), event=i < 10, base=(i < 8) | ((10 <= i) & (i < 12)))
    p = np.array([.99]*7+[.25, .75, .01, .25, .25, .01, .01])
    return x, p


def test_joint_grid_keeps_ties_and_single_action_ablations():
    x, p = sample()
    cuts = json.loads(json.dumps(calibrate(x, p), allow_nan=False))
    row = cuts[CELL]
    assert len(cuts) == 96 and cuts['3/p_100_300']['reason'] == 'insufficient_support'
    assert row['detect'] == row['cancel'] == .75 and row['changed'] == 4
    assert row['selected']['false'] == 0 and row['selected']['hits'] == row['control']['hits'] == 8
    assert row['delta_hits'] == {k: 0 for k in ('DJF', 'MAM', 'JJA', 'SON', '2013-14', '2015-16')}
    before = x['base'].copy()
    out = apply(cuts, x['lead'], x['pa'], x['base'], p)
    assert np.flatnonzero(out['dual'] ^ before).tolist() == [7, 8, 10, 11]
    assert np.flatnonzero(out['detect'] ^ before).tolist() == [8]
    assert np.flatnonzero(out['cancel'] ^ before).tolist() == [7, 10, 11]
    np.testing.assert_array_equal(x['base'], before)
    # The same values on another pressure layer or lead must retain control.
    out = apply(cuts, np.array([3, 6]), np.array([10001., 9999.]),
                np.array([True, False]), np.array([.01, .99]))
    assert all(a.tolist() == [True, False] for a in out.values())


@pytest.mark.parametrize('key,value', [('year', 2015), ('month', 3)])
def test_no_offset_between_disjoint_blocks_or_seasons(key, value):
    x, p = sample()
    x[key][8] = value
    row = calibrate(x, p)[CELL]
    assert row['reason'] == 'no_safe_cut'
    assert row['detect'] is row['cancel'] is None
    assert row['selected'] == row['control']


def test_prefer_more_hits_then_fewer_changes_at_equal_far():
    x, p = sample()
    p[7] = .6  # A less aggressive cancellation keeps the eighth hit.
    row = calibrate(x, p)[CELL]
    assert row['selected']['hits'] == 9 and row['changed'] == 3
    p[8] = .01
    row = calibrate(x, p)[CELL]
    assert row['detect'] is None and row['cancel'] == .75
    assert row['selected']['hits'] == 8 and row['changed'] == 2


@pytest.mark.parametrize('key,index', [('event', 9), ('base', 0), ('base', 10)])
def test_support_floor_retains_base(key, index):
    x, p = sample()
    x[key][index] = False
    row = calibrate(x, p)[CELL]
    assert row['reason'] == 'insufficient_support'
    assert row['changed'] == 0 and row['control'] == row['selected']


@pytest.mark.parametrize('key,value', [('year', 2012), ('year', 2017), ('month', 13),
                                       ('lead', 4), ('pa', 99.)])
def test_reject_contaminated_or_invalid_validation(key, value):
    x, p = sample()
    x[key][2] = value
    with pytest.raises(ValueError):
        calibrate(x, p)


def test_invalid_decisions_and_probabilities():
    x, p = sample()
    cuts = calibrate(x, p)
    args = x['lead'], x['pa'], x['base']
    for invalid in (p[:-1], p*2, p*np.nan, np.ma.array(p, mask=x['event'])):
        with pytest.raises(ValueError):
            apply(cuts, *args, invalid)
    for change in (dict(reason='no_safe_cut'), dict(cancel=.751), dict(detect=None, cancel=None)):
        with pytest.raises(ValueError):
            apply({**cuts, CELL: dict(cuts[CELL], **change)}, *args, p)
    del cuts['72/p_gt_700']
    with pytest.raises(ValueError):
        apply(cuts, *args, p)
