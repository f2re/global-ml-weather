"""Acceptance, tie and time-basis diagnostics on synthetic inputs."""
import numpy as np
import pytest

from scripts.guard72_features import level_times
from scripts.guard72_fit import ARMS
from scripts.guard72_score import LEADS, eligibility, panel


def test_retain_undefined_and_infeasible_leads():
    yes = np.ones(2, bool)
    no = ~yes
    assert eligibility(no[:0], no[:0]) == 'no_pairs'
    assert eligibility(no, yes) == 'no_events'
    assert eligibility(yes, no) == 'no_control_alerts'
    assert eligibility(yes, yes) == 'control_far_below_5pp'
    y = np.tile([True]*19+[False], 23)
    models = {k: y.astype(float) for k in ('stable', *ARMS)}
    x = dict(issue=np.arange(len(y))//20, season=np.full(len(y), 'DJF'),
             event=y, tie_event=y, base=np.ones_like(y), lead=np.repeat(LEADS[1:], 20), **models)
    rows, result = panel(x, dict.fromkeys(models, .5), 'high')
    assert result['eligible'] == result['passed'] == list(LEADS[1:])
    assert result['undefined'] == [3] and not result['success']
    assert result['bootstrap']['far_gain_pp'] == pytest.approx([5., 5.])
    assert sum(r['n'] for r in rows if r['axis'] == 'lead' and r['model'] == 'base') == len(y)


def test_fallback_not_a_measured_level_time():
    r = dict(observed_at='2011-09-21T12:00:00Z', latitude=0., longitude=0., pressure_pa=50000)
    rows = [dict(**r, time_basis=kind, value=v)
            for kind, values in [('launch_plus_elapsed_seconds', (3., 4.)), ('nominal_time_fallback', (4., 3.))]
            for v in values]
    block = dict(hours=np.array([3., 3., 6.]), lat=[0.]*3, lon=[0.]*3, pa=[50000]*3,
                 truth=[[4., 3.], [3., 4.], [3., 4.]])
    exact, counts = level_times('2011-09-21T09:00:00Z', rows, block)
    assert exact.tolist() == [False, True, False]
    assert counts == dict(launch_plus_elapsed_seconds=1, nominal_time_fallback=1)
    with pytest.raises(ValueError):
        level_times('2011-09-21T09:00:00Z', rows[:2], block)
