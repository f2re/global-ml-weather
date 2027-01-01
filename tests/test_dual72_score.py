import numpy as np
import pytest

from scripts.dual72_controls import report
from scripts.dual72_policy import calibrate
from scripts.dual72_score import actions, conditional


def panel():
    base = np.array([True, False, False, True])
    x = dict(issue=np.arange(4), pa=np.full(4, 85000.), month=np.array([1, 4, 7, 10]),
             year=np.full(4, 2016), lead=np.array([3, 6, 9, 12]), exact3=np.zeros(4, bool),
             event=np.array([True, True, False, False]), base=base,
             truth=np.array([[32., 0.], [30., 0.], [15., 0.], [20., 0.]]))
    x['prefix'] = x['expanded'] = np.array([.9, .7, .6, .1])
    policy = {k: dict(groups=calibrate(x, x[k]), lower=dict(boundary=.6)) for k in ('prefix', 'expanded')}
    return actions(x, policy), policy


def test_diagnostic_strict_cut_does_not_change_gate():
    x, policy = panel()
    assert np.array_equal(x['base'], x['alerts']['dual'])
    rows = conditional(x, policy)
    low, = [r for r in rows if r['model'] == 'expanded' and r['rule'] == 'lower_budget']
    assert low['n'] == 2 and low['hits'] == 1 and low['false'] == 0
    cancel, = [r for r in rows if r['task'] == 'cancel' and r['axis'] == 'total'
               and r['model'] == 'expanded' and r['rule'] == 'raw']
    assert cancel['n'] == 2 and cancel['hits'] == 1 and cancel['false'] == 0


def test_three_control_support_and_alert_head_has_no_vector_error():
    x, _ = panel()
    core = np.array([[30., 0.], [23., 0.], [15., 0.], [40., 0.]])
    external = x['truth'].copy()
    external[1] = np.nan
    winds = dict(base=core, noaa=external, gfs=external, persistence=core)
    mask = np.array([True, False, True, True])
    rows = report(x, winds, mask)
    summary = {r['model']: r for r in rows if r['axis'] == 'total'}
    assert all(row['n'] == 3 and row['events'] == 1 for row in summary.values())
    assert summary['base']['bias_u'] == 6.
    assert summary['gfs']['rmse_u'] == 0.
    assert summary['dual']['rmse_v'] is None
    assert all(row['pod'] is None for row in rows if not row['events'])
    with pytest.raises(ValueError):
        report(x, winds, ~mask)
    with pytest.raises(ValueError):
        report(x, winds, mask & ~mask)


def test_fifty_percent_event_probability_keeps_existing_raw_alarm():
    x, policy = panel()
    x['expanded'][-1] = .5
    rows = conditional(actions(x, policy), policy)
    cancel, = [r for r in rows if r['task'] == 'cancel' and r['axis'] == 'total'
               and r['model'] == 'expanded' and r['rule'] == 'raw']
    assert cancel['hits'] == cancel['false'] == 0
