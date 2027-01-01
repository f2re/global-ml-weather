"""Synthetic RANK72 scoring checks on row-aligned arrays and frozen thresholds."""
import csv

import numpy as np
import pytest

from global_weather.pipeline.io import atomic_json, read_json, sha256, write_arrays
from scripts import rank72_score as s


def batch(cohort):
    dates = s.times() if cohort == 'fresh' else s.previous_times(cohort)
    issue = np.repeat(np.arange(len(dates)), 20)
    month = np.array([t.month for t in dates])[issue]
    lead = (issue % 24 + 1)*3
    event = np.tile(np.arange(20) < 19, len(dates))
    x = dict(event=event, base=np.ones_like(event), issue=issue, month=month,
             lead=lead, pa=np.full(len(event), 30000.))
    for key in s.ARMS:
        x[key] = np.full(len(issue), .6)
    if cohort == 'fresh':
        x['exact3'] = (lead == 3) & (issue == 0)
        x[s.PRIMARY] = np.where(event, .5, .1)
    else:
        x['stable'] = event.copy()
    return x


def test_tie_aware_auc_and_exact_block_resampling():
    y = np.array([True, False, True, False, True, False])
    p = np.array([1., 1., .6, .1, 0., .6])
    issue = np.array([0, 0, 0, 1, 2, 2])
    assert s.auc(y, p) == pytest.approx(4./9)
    assert s.auc(y[:1], p[:1]) is None
    assert s.auc(y[:0], p[:0]) is None
    assert s.auc(y, np.zeros_like(p)) == .5
    draws = np.array([[1, 1, 1], [1, 2, 0], [2, 0, 1], [0, 3, 0]])
    result = s.release_auc(y, p, issue, draws)
    for i, weights in enumerate(draws[:3]):
        ix = np.repeat(np.arange(len(y)), weights[issue])
        assert result[i] == pytest.approx(s.auc(y[ix], p[ix]))
    assert np.isnan(result[3])


def test_release_intervals_preserve_pair_correlations_and_direction():
    x = batch('fresh')
    rows = s.bootstrap('fresh', x, dict.fromkeys(s.ARMS, .5))
    row, = (r for r in rows if r['reference'] == 'base' and r['candidate'] == s.PRIMARY and r['gain'] == 'far')
    assert row['valid'] == 2000
    assert [row['low'], row['high']] == pytest.approx([5., 5.])
    gain = {r['gain']: r['low'] for r in rows if r['reference'] == 'point_bce' and r['candidate'] == s.PRIMARY}
    assert gain['auc'] == pytest.approx(.5)
    # Perfect ordering need not improve probabilistic calibration.
    assert gain['brier'] < 0
    assert gain['pod'] == 0.


def test_pooled_issue_offsets_and_duplicate_rejection():
    panels = {c: s.validate(batch(c), c) for c in s.COUNTS}
    assert len(np.unique(s.pooled(panels)['issue'])) == 22
    panels['late']['issue'][:] = 0
    with pytest.raises(ValueError):
        s.pooled(panels)


@pytest.mark.parametrize('key,value', [
    ('point_bce', np.inf), ('physical_rank', -1.), ('physical_bce', 1.01),
    ('month', 13), ('lead', 4), ('pa', 99), ('pa', 100001), ('issue', -1),
])
def test_reject_bad_inputs(key, value):
    x = batch('fresh')
    x[key][0] = value
    with pytest.raises(ValueError):
        s.validate(x, 'fresh')


def test_reject_changes_to_pairing_calendar_and_time_quality():
    x = batch('fresh')
    for change in (dict(event=x['event'].astype(int)), dict(base=x['base'][:-1]),
                   dict(month=np.ones_like(x['month'])), dict(exact3=np.ones_like(x['event'])),
                   dict(pa=np.ma.array(x['pa'], mask=x['event']))):
        with pytest.raises(ValueError):
            s.validate(dict(x, **change), 'fresh')
    del x['exact3']
    with pytest.raises(ValueError):
        s.validate(x, 'fresh')


def test_full_run_preserves_undefined_ties_and_predeclared_acceptance(tmp_path):
    root = tmp_path
    files = {}
    for c in s.COHORTS:
        x = batch(c)
        if c == 'fresh':
            # Strictly improve Brier and preserve threshold ties on the positives.
            x['point_bce'][:] = .3
        path = root/(c+'.npz')
        write_arrays(path, **x)
        files[c] = sha256(path)
    heads = dict(plan=sha256(s.PLAN), primary=s.PRIMARY, test_read=False,
                 models={name: dict(threshold=.5) for name in s.ARMS})
    atomic_json(root/'heads.json', heads)
    h = sha256(root/'heads.json')
    atomic_json(root/'forecasts.json', dict(plan=heads['plan'], heads=h, files=files))
    f = sha256(root/'forecasts.json')
    with pytest.raises(ValueError):
        s.run(root, '0'*64, f)
    assert not (root/'tables').exists()
    s.run(root, h, f)
    folder = root/'tables'
    decision = read_json(folder/'decision.json')
    assert decision['target_met'] and not decision['scientific_acceptance']
    fresh = decision['groups']['fresh']['models'][s.PRIMARY]
    assert fresh['passed'] == fresh['possible'] == list(s.LEADS)
    assert fresh['macro_auc'] == 1. and fresh['auc_groups'] == 24
    assert not decision['groups']['pooled']['success']
    assert 72 in decision['groups']['exchange']['models'][s.PRIMARY]['undefined']
    with (folder/'metrics.csv').open() as fobj:
        rows = list(csv.DictReader(fobj))
    exact, = [r for r in rows if r['axis'] == 'level_time' and r['model'] == s.PRIMARY]
    assert int(exact['n']) == 20 and float(exact['reduction']) == pytest.approx(5.)
    with (folder/'lead_layer.csv').open() as fobj:
        strata = [r for r in csv.DictReader(fobj) if r['cohort'] == 'fresh' and r['model'] == s.PRIMARY]
    assert len(strata) == 96 and sum(r['auc'] == '' for r in strata) == 72
    assert all(b'\r' not in path.read_bytes() for path in folder.glob('*.csv'))
    with pytest.raises(FileExistsError):
        s.run(root, h, f)
