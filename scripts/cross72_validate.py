"""Freeze seasonal cuts using only the archived 2025 validation forecasts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.high72_probability import metrics
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.alert_metrics import counts
from scripts.cross72_metrics import PLAN, SEASONS
from scripts.flow72_validate import revision
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_validate import mapped
from scripts.score_wind_extremes import verified


def choose(y, p, alert):
    """Check every distinct set of alerts, keeping equal probabilities together."""
    if (y.dtype != bool or alert.dtype != bool or y.ndim != 1 or y.shape != p.shape
            or alert.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError('Invalid threshold inputs')
    if not y.any() or y.all() or not alert.any():
        return None
    base = counts(y, alert)
    order = np.argsort(-p)
    ranked = p[order]
    hits = np.cumsum(y[order])
    false = np.arange(1, len(y)+1)-hits
    feasible = np.flatnonzero(np.r_[np.diff(ranked) != 0, True]
                              & (hits >= base['hits']) & (false <= base['false']))
    if not len(feasible):
        return None
    i = max(feasible, key=lambda j: (hits[j], -false[j]))
    lower = ranked[i+1] if i+1 < len(y) else 0.
    cut = (lower + ranked[i])/2
    if i+1 < len(y) and cut <= lower:
        cut = ranked[i]
    if int((p >= cut).sum()) != i+1:
        raise ValueError('Invalid tied threshold')
    return float(cut)


def assess(y, stable, seasonal, original, issue):
    alert = stable >= original
    cut = choose(y, seasonal, alert)
    chosen = alert if cut is None else seasonal >= cut
    baseline = counts(y, alert)
    actual = counts(y, chosen)
    if any(actual[k] > baseline[k] for k in ('misses', 'false')):
        raise ValueError('Seasonal error budget exceeded')
    cross = np.zeros_like(alert)
    folds = []
    for i in np.unique(issue):
        test = issue == i
        train = ~test
        value = choose(y[train], seasonal[train], alert[train])
        cross[test] = alert[test] if value is None else seasonal[test] >= value
        folds.append(dict(issue=int(i), threshold=value, reference=counts(y[test], alert[test]),
                          candidate=counts(y[test], cross[test])))
    return dict(n=len(y), events=int(y.sum()), stable=baseline, seasonal=counts(y, seasonal >= original),
                safe=actual, cut=cut, leave_one_out=counts(y, cross), folds=folds)


def inputs(recal, stable):
    plan = read_json(PLAN)
    model = pinned(stable/'probability.json', plan['probability'])
    cal = pinned(recal/'calibration.json', plan['calibration'])
    cuts = pinned(recal/'thresholds.json', plan['recal_thresholds'])
    if (any(r['test_read'] is not False for r in (model, cal, cuts))
            or cal['validation_targets_read'] is not False or model['plan'] != plan['stable_plan']
            or cal['probability'] != plan['probability'] or cuts['calibration'] != plan['calibration']
            or cuts['thresholds']['stable'] != model['model']['threshold']):
        raise ValueError('Different trained model')
    return model, cal, cuts['thresholds']['seasonal']


def run(root, recal, stable, archive):
    output = root/'thresholds.json'
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    prob, cal, recal_cut = inputs(recal, stable)
    model = prob['model']
    meta = pinned(archive/'inputs/index.json', cal['receipt'])
    receipt = meta['files']['validation']
    x = read_arrays(verified(archive/'inputs/validation.npz', receipt['sha256']), limit=64*1024**2)
    y = x['event']
    if len(y) != 7547 or y.sum() != 1284 or not np.array_equal(np.unique(x['issue']), np.arange(16)):
        raise ValueError('Unexpected validation data')
    p = {k: np.full(len(y), np.nan) for k in ('raw', 'global', 'seasonal')}
    dates = prob['forecasts']['validation']
    for i, item in enumerate(dates):
        t = utc(item['issue'])
        m = x['issue'] == i
        if (t.year != 2025 or not np.all(x['month'][m] == t.month) or m.sum() != item['pairs']
                or y[m].sum() != item['events'] or not np.all(x['year'][m] == t.year)):
            raise ValueError('Inconsistent issue clock or event counts')
        links = {k[5:]: v[m] for k, v in x.items() if k.startswith('grid_')}
        for k, values in mapped(model, cal, t, links).items():
            p[k][m] = values
    original = model['threshold']
    ref = counts(y, p['raw'] >= original)
    if (ref['hits'], ref['false']) != (612, 191):
        raise ValueError('STABLE72 mismatch')
    seasons = {}
    for i, name in enumerate(SEASONS):
        m = (x['month'] % 12)//3 == i
        if len(np.unique(x['issue'][m])) < 2:
            raise ValueError('No cross-validation support')
        r = assess(y[m], p['raw'][m], p['seasonal'][m], original, x['issue'][m])
        seasons[name] = r
        print(name, r['cut'], r['stable'], r['safe'], r['leave_one_out'], flush=True)
    safe = {k: v['cut'] for k, v in seasons.items()}
    thresholds = dict(stable=original, recal=recal_cut, safe=safe)
    passed = all(c is not None for c in safe.values()) and any(
        r['safe'][k] < r['stable'][k] for r in seasons.values() for k in ('misses', 'false'))
    atomic_json(output, dict(plan=sha256(PLAN), commit=revision(), test_read=False, thresholds=thresholds,
                             validation_guard=passed, seasons=seasons, validation=receipt,
                             metrics={k: metrics(y, v) for k, v in p.items()}))
    print('Frozen', sha256(output), passed)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'recal', 'stable', 'archive'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
