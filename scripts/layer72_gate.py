"""Paired LAYER72 evaluation of frozen alerts, without fitting or choosing cuts.

The caller verifies model identities, hashes and dates. One row is one matched
wind vector. Net recall is checked even in layers with no issued warnings.
The 5 pp FAR gate applies at each forecast lead, not to the individual cells.
"""
from pathlib import Path

import numpy as np

from global_weather.high72_probability import metrics
from scripts.alert_metrics import counts
from scripts.gs5_score import gate
from scripts.guard72_score import eligibility, write_csv
from scripts.rank72_loss import LAYERS, LEADS
from scripts.rank72_score import REPEATS, SEED, auc, slices


def _validate(data, primary):
    flags = ('event', 'base', 'exact3')
    keys = (*flags, 'lead', 'month', 'issue', 'pa')
    if not {*keys, 'scores', 'alerts'}.issubset(data):
        raise ValueError('Missing paired input')
    x = {k: np.asanyarray(data[k]) for k in keys}
    y = x['event']
    if (not y.size or y.ndim != 1 or any(np.ma.is_masked(a) or a.shape != y.shape for a in x.values())
            or any(x[k].dtype != bool for k in flags) or x['issue'].dtype.kind not in 'iu'
            or any(x[k].dtype.kind not in 'iuf' or not np.isfinite(x[k]).all() for k in ('lead', 'month', 'pa'))
            or not np.isin(x['lead'], LEADS).all() or not np.isin(x['month'], np.arange(1, 13)).all()
            or np.any((x['pa'] < 100) | (x['pa'] > 100000)) or np.any(x['exact3'] & (x['lead'] != 3))):
        raise ValueError('Invalid paired support')
    ids, first = np.unique(x['issue'], return_index=True)
    if not np.array_equal(ids, np.arange(len(ids))) or not np.array_equal(x['month'][first][x['issue']], x['month']):
        raise ValueError('Missing or inconsistent issue')
    x = {k: np.asarray(a) for k, a in x.items()}
    x['issue'] = x['issue'].astype(np.intp, copy=False)
    scores, alerts = data['scores'], data['alerts']
    if (not isinstance(scores, dict) or not isinstance(alerts, dict)
            or primary not in scores or scores.keys() != alerts.keys() or 'base' in scores
            or any(not isinstance(k, str) or not k.isidentifier() for k in scores)):
        raise ValueError('Inconsistent model names')
    x['scores'], x['alerts'] = {}, {'base': x['base']}
    for name in scores:
        p, a = np.asanyarray(scores[name]), np.asanyarray(alerts[name])
        if (np.ma.is_masked(p) or np.ma.is_masked(a) or p.shape != y.shape or a.shape != y.shape
                or a.dtype != bool or p.dtype.kind != 'f' or not np.isfinite(p).all()
                or np.any((p < 0) | (p > 1))):
            raise ValueError('Invalid probability or warning mask')
        x['scores'][name], x['alerts'][name] = np.asarray(p), np.asarray(a)
    return x


def _bootstrap(x):
    """Whole-release draws shared between control and all arms. Positive gain is better."""
    ids, event = x['issue'], x['event']
    n = int(ids.max()) + 1
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1./n), REPEATS)

    def total(mask):
        return weights @ np.bincount(ids[mask], minlength=n)

    events = total(event)
    rows = []
    control, found = total(x['base']), total(x['base'] & event)
    for name in x['scores']:
        alarm = x['alerts'][name]
        issued, hits = total(alarm), total(alarm & event)
        with np.errstate(invalid='ignore'):
            gains = dict(far=100*(hits/issued - found/control), pod=100*(hits-found)/events)
        for key, delta in gains.items():
            valid = delta[np.isfinite(delta)]
            low, high = np.percentile(valid, [2.5, 97.5]).tolist() if n > 1 and len(valid) else (None, None)
            rows.append(dict(reference='base', candidate=name, gain=key, unit='pp', issues=n,
                             valid=len(valid), low=low, high=high))
    return rows


def _panel(x):
    rows, calibration = [], []
    for axis, label, ix in slices(x):
        y, base = x['event'][ix], x['base'][ix]
        control = counts(y, base)
        meta = dict(axis=axis, label=label, n=len(y), events=int(y.sum()),
                    issues=len(np.unique(x['issue'][ix])), eligibility=eligibility(y, base))
        for name, alerts in x['alerts'].items():
            stats = dict(brier=None, logloss=None, ece=None, auc=None)
            if name != 'base':
                p = x['scores'][name][ix]
                values = metrics(y, p)
                stats.update({k: values[k] for k in ('brier', 'logloss', 'ece')}, auc=auc(y, p))
                if axis in ('total', 'layer'):
                    calibration.extend(dict(axis=axis, label=label, model=name, **r) for r in values['reliability'])
            alarm = alerts[ix]
            tally = counts(y, alarm)
            contrast = gate(control, tally)
            # A missing FAR does not make the recall change unknowable.
            if meta['events']:
                contrast['change'] = 100*(tally['hits'] - control['hits'])/meta['events']
            if name == 'base':
                contrast['status'] = 'reference'
            rows.append(dict(**meta, model=name, **tally, **stats, **contrast,
                             lost=int((y & base & ~alarm).sum()), gained=int((y & ~base & alarm).sum()),
                             recall_ok=contrast['change'] >= 0 if meta['events'] else None))
    return rows, calibration


def _decision(rows, name):
    by_axis = {}
    for row in rows:
        if row['model'] == name:
            by_axis.setdefault(row['axis'], []).append(row)
    total, = by_axis['total']
    for key, size in [('lead', len(LEADS)), ('layer', len(LAYERS)), ('lead_layer', len(LEADS)*len(LAYERS)),
                      ('season', 4)]:
        group = by_axis[key]
        if (len({r['label'] for r in group}) != size
                or any(sum(r[f] for r in group) != total[f] for f in ('n', 'events', 'alerts', 'hits'))):
            raise ValueError('Incomplete verification slices')
    leads, layers, cells = (by_axis[k] for k in ('lead', 'layer', 'lead_layer'))
    passed = [int(r['label']) for r in leads if r['status'] == 'pass']
    lost_layers = [r['label'] for r in layers if r['recall_ok'] is False]
    missing_layers = [r['label'] for r in layers if not r['events']]
    lost_cells = [r['label'] for r in cells if r['recall_ok'] is False]
    undefined = [int(r['label']) for r in leads if r['status'] == 'undefined']
    success = len(passed) == len(LEADS) and not (lost_layers or missing_layers or lost_cells)
    verdict = 'unverified' if missing_layers or undefined else ('pass' if success else 'fail')
    return dict(total=total, passed=passed, success=success, verdict=verdict, undefined=undefined,
                lost_hits=[int(r['label']) for r in leads if r['recall_ok'] is False],
                missing_layers=missing_layers, lost_layers=lost_layers, lost_cells=lost_cells,
                cells_with_events=sum(r['events'] > 0 for r in cells))


def evaluate(folder, data, primary='layer_near'):
    """Evaluate pre-issued decisions on a common mask in an existing empty directory."""
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir() or any(folder.iterdir()):
        raise FileExistsError('Require an empty LAYER72 output directory')
    x = _validate(data, primary)
    rows, calibration = _panel(x)
    models = {name: _decision(rows, name) for name in x['scores']}
    intervals = _bootstrap(x)
    summary = [r for r in rows if r['axis'] == 'total']
    write_csv(folder/'summary.csv', summary)
    write_csv(folder/'metrics.csv', [r for r in rows if r['axis'] != 'lead_layer'])
    write_csv(folder/'lead_layer.csv', [r for r in rows if r['axis'] == 'lead_layer'])
    write_csv(folder/'calibration.csv', calibration)
    write_csv(folder/'intervals.csv', intervals)
    return dict(primary=primary, target_met=models[primary]['success'], models=models, control=summary[0],
                bootstrap=dict(unit='whole issue', draws=REPEATS, seed=SEED, positive_gain='improvement',
                               intervals=intervals))
