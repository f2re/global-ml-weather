"""RANK72 verification from sealed forecast vectors. Never refit a score or cut."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.high72_probability import metrics
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from scripts.alert_metrics import counts
from scripts.cross72_audit import MONTHS
from scripts.cross72_pairs import times as previous_times
from scripts.cross72_rollback import COUNTS
from scripts.flow72_validate import revision
from scripts.gs5_score import gate
from scripts.guard72_diagnose import attainable
from scripts.guard72_score import eligibility, write_csv
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_calendar import PLAN, times
from scripts.rank72_loss import LAYERS, LEADS
from scripts.score_wind_extremes import verified

ARMS = ('point_bce', 'point_rank', 'physical_bce', 'physical_rank')
PRIMARY = 'physical_rank'
COHORTS = dict(fresh=72, **COUNTS)
REPEATS, SEED = 2000, 461


def validate(data, cohort):
    """Validate every row. Use issue identity local to each original series."""
    flags = ('event', 'base', 'exact3' if cohort == 'fresh' else 'stable')
    columns = (*flags, 'lead', 'month', 'issue', 'pa', *ARMS)
    if not set(columns).issubset(data):
        raise ValueError('Missing paired RANK72 vectors')
    x = {k: np.asarray(data[k]) for k in columns}
    y = x['event']
    if (not y.size or y.ndim != 1
            or any(x[k].shape != y.shape or np.ma.is_masked(data[k]) for k in columns)
            or any(x[k].dtype != np.bool_ for k in flags)
            or any(a.dtype.kind not in 'iuf' or not np.isfinite(a).all() for k, a in x.items() if k not in flags)):
        raise ValueError('Unpaired, invalid or masked forecasts')
    if (any(np.any((x[k] < 0.) | (x[k] > 1.)) for k in ARMS)
            or np.any((x['pa'] < 100.) | (x['pa'] > 100000.))
            or not np.isin(x['lead'], LEADS).all() or not np.isin(x['month'], np.arange(1, 13)).all()
            or x['issue'].dtype.kind not in 'iu' or (x['issue'] < 0).any()
            or (cohort == 'fresh' and (x['exact3'] & (x['lead'] != 3)).any())):
        raise ValueError('Invalid forecast support or timing')
    ids, first, inverse = np.unique(x['issue'], return_index=True, return_inverse=True)
    month = x['month'][first]
    dates = times() if cohort == 'fresh' else previous_times(cohort)
    if (len(ids) != COHORTS[cohort] or not np.array_equal(month[inverse], x['month'])
            or sorted(month.tolist()) != sorted(t.month for t in dates)):
        raise ValueError('Incomplete or shifted issue calendar')
    return dict(x, issue=inverse)


def pooled(panels):
    parts = []
    offset = 0
    for cohort, count in COUNTS.items():
        data = panels[cohort]
        parts.append(dict(data, issue=data['issue']+offset))
        offset += count
    out = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    if not np.array_equal(np.unique(out['issue']), np.arange(offset)):
        raise ValueError('Pooled release identifiers collide')
    return out


def wins(positive, negative):
    """Number of negatives ranked below each positive, with half credit for ties."""
    ordered = np.sort(negative)
    return .5*(np.searchsorted(ordered, positive, side='left') + np.searchsorted(ordered, positive, side='right'))


def auc(y, p):
    if not y.any() or y.all():
        return None
    return float(wins(p[y], p[~y]).mean() / (~y).sum())


def release_auc(y, p, issue, weights):
    """Resample whole issues exactly using the positive-by-negative issue win matrix."""
    n = weights.shape[1]
    events = np.bincount(issue[y], minlength=n)
    quiet = np.bincount(issue[~y], minlength=n)
    matrix = np.zeros((n, n))
    pos, pos_id = p[y], issue[y]
    for j in np.flatnonzero(quiet):
        values = wins(pos, p[(issue == j) & ~y])
        matrix[:, j] = np.bincount(pos_id, weights=values, minlength=n)
    denom = (weights @ events)*(weights @ quiet)
    total = ((weights @ matrix)*weights).sum(1)
    return np.divide(total, denom, out=np.full(len(total), np.nan), where=denom > 0)


def bootstrap(cohort, data, cuts):
    """Use paired draws for control comparisons and both factorial contrasts."""
    y, ids = data['event'], data['issue']
    n = len(np.unique(ids))
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1./n), REPEATS)
    size = weights @ np.bincount(ids, minlength=n)
    events = weights @ np.bincount(ids[y], minlength=n)
    scores = {}
    for name in ('base', *ARMS, *(['stable'] if 'stable' in data else [])):
        alarm = data[name] >= cuts[name] if name in ARMS else data[name]
        alerts = weights @ np.bincount(ids[alarm], minlength=n)
        hits = weights @ np.bincount(ids[alarm & y], minlength=n)
        with np.errstate(invalid='ignore'):
            scores[name] = dict(far=(alerts-hits)/alerts, pod=hits/events)
        if name in ARMS:
            p = data[name].astype(float, copy=False)
            sse = np.bincount(ids, weights=(p-y)**2, minlength=n)
            scores[name].update(brier=(weights @ sse)/size, auc=release_auc(y, p, ids, weights))
    comparisons = [('base', name) for name in scores if name != 'base']
    comparisons.extend([('point_bce', 'point_rank'), ('point_bce', 'physical_bce'), ('point_bce', PRIMARY),
                        ('physical_bce', PRIMARY), ('point_rank', PRIMARY)])
    if 'stable' in scores:
        comparisons.append(('stable', PRIMARY))
    rows = []
    for old, new in comparisons:
        for key, scale in [('far', -100.), ('pod', 100.), ('brier', -1.), ('auc', 1.)]:
            if key not in scores[old] or key not in scores[new]:
                continue
            delta = scale*(scores[new][key]-scores[old][key])
            ok = np.isfinite(delta)
            left, right = np.percentile(delta[ok], [2.5, 97.5]).tolist() if ok.any() else (None, None)
            rows.append(dict(cohort=cohort, reference=old, candidate=new, gain=key,
                             unit='pp' if abs(scale) == 100 else '1', valid=int(ok.sum()), low=left, high=right))
    return rows


def slices(x):
    yield 'total', 'all', slice(None)
    layer = np.searchsorted([10000., 30000., 70000.], x['pa'], side='left')
    for k, name in enumerate(LAYERS):
        yield 'layer', name, np.flatnonzero(layer == k)
    season = np.array(MONTHS)[x['month'].astype(int)-1]
    for label in ('DJF', 'MAM', 'JJA', 'SON'):
        yield 'season', label, np.flatnonzero(season == label)
    for h in LEADS:
        rows = np.flatnonzero(x['lead'] == h)
        yield 'lead', str(h), rows
        for k, name in enumerate(LAYERS):
            yield 'lead_layer', f'{h}/{name}', rows[layer[rows] == k]
    if 'exact3' in x:
        yield 'level_time', '3', np.flatnonzero(x['exact3'])


def summarize(rows, name):
    subset = [r for r in rows if r['model'] == name]
    leads = [r for r in subset if r['axis'] == 'lead']
    total, = (r for r in subset if r['axis'] == 'total')
    layers = [r for r in subset if r['axis'] == 'lead_layer']
    if (len(leads) != 24 or len(layers) != 96
            or any(sum(r['n'] for r in section) != total['n'] for section in (leads, layers))):
        raise ValueError('Lost or duplicated verification rows')
    areas = [r['auc'] for r in layers if r['auc'] is not None]
    return dict(passed=[int(r['label']) for r in leads if r['status'] == 'pass'],
                eligible=[int(r['label']) for r in leads if r['eligibility'] == 'eligible'],
                possible=[int(r['label']) for r in leads if r['attainable']],
                undefined=[int(r['label']) for r in leads if r['status'] == 'undefined'],
                lost_hits=[int(r['label']) for r in leads if r['lost'] > r['gained']],
                macro_auc=float(np.mean(areas)) if areas else None, auc_groups=len(areas),
                brier=total['brier'], auc=total['auc'])


def panel(cohort, x, cuts):
    rows, calibration = [], []
    for axis, label, ix in slices(x):
        y, base = x['event'][ix], x['base'][ix]
        control = counts(y, base)
        meta = dict(cohort=cohort, axis=axis, label=label, n=len(y), events=int(y.sum()),
                    issues=len(np.unique(x['issue'][ix])), eligibility=eligibility(y, base))
        for name in ('base', *(['stable'] if 'stable' in x else []), *ARMS):
            score = x[name][ix]
            stats = dict(brier=None, logloss=None, ece=None, auc=None, attainable=None)
            if name in ARMS:
                values = metrics(y, score)
                stats.update({k: values[k] for k in ('brier', 'logloss', 'ece')}, auc=auc(y, score))
                if axis == 'lead':
                    stats['attainable'] = attainable(y, base, score.astype(float, copy=False))
                if axis == 'total':
                    calibration.extend(dict(cohort=cohort, model=name, **b) for b in values['reliability'])
                alarm = score >= cuts[name]
            else:
                alarm = score
            alarms = counts(y, alarm)
            result = gate(control, alarms)
            if axis == 'lead' and name in ARMS and result['status'] == 'pass' and not stats['attainable']:
                raise ValueError('Successful lead exceeds the ranking bound')
            rows.append(dict(**meta, model=name, threshold=cuts.get(name), **alarms, **stats,
                             lost=int((base & ~alarm & y).sum()), gained=int((~base & alarm & y).sum()),
                             **result))
    models = {name: summarize(rows, name) for name in ARMS}
    lower_brier = models[PRIMARY]['brier'] < models['point_bce']['brier']
    summary = dict(control='aux' if cohort == 'fresh' else 'FLOW72', models=models, lower_brier=lower_brier,
                   success=lower_brier and len(models[PRIMARY]['passed']) == len(LEADS))
    return rows, calibration, summary


def run(root, heads_sha, forecast_sha):
    dest = root/'tables'
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    heads = pinned(root/'heads.json', heads_sha)
    seal = pinned(root/'forecasts.json', forecast_sha)
    if (heads['test_read'] is not False or heads['plan'] != sha256(PLAN) or heads['primary'] != PRIMARY
            or set(heads['models']) != set(ARMS) or seal['heads'] != heads_sha
            or seal['plan'] != heads['plan'] or set(seal['files']) != set(COHORTS)):
        raise ValueError('Changed RANK72 protocol or model')
    cuts = {name: m['threshold'] for name, m in heads['models'].items()}
    if any(type(t) not in (float, int) or not 0 <= t <= 1 for t in cuts.values()):
        raise ValueError('Invalid frozen thresholds')
    batches = {}
    for name in COHORTS:
        path = verified(root/(name+'.npz'), seal['files'][name])
        batches[name] = validate(read_arrays(path, limit=256*1024**2), name)
    batches['pooled'] = pooled(batches)
    rows, bins, intervals, groups = [], [], [], {}
    for name, x in batches.items():
        scores, calibration, groups[name] = panel(name, x, cuts)
        rows.extend(scores)
        bins.extend(calibration)
        intervals.extend(bootstrap(name, x, cuts))
        print(name, groups[name]['models'][PRIMARY], flush=True)
    dest.mkdir()
    write_csv(dest/'summary.csv', [r for r in rows if r['axis'] == 'total'])
    write_csv(dest/'metrics.csv', [r for r in rows if r['axis'] != 'lead_layer'])
    write_csv(dest/'lead_layer.csv', [r for r in rows if r['axis'] == 'lead_layer'])
    write_csv(dest/'calibration.csv', bins)
    write_csv(dest/'intervals.csv', intervals)
    atomic_json(dest/'decision.json', dict(commit=revision(), plan=sha256(PLAN), heads=heads_sha,
                forecasts=forecast_sha, primary=PRIMARY, groups=groups,
                bootstrap=dict(seed=SEED, draws=REPEATS, unit='whole issue', positive_gain='improvement'),
                diagnostic_2026=True, scientific_acceptance=False, target_met=groups['fresh']['success']))
    print('Decision', sha256(dest/'decision.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('heads_sha')
    parser.add_argument('forecast_sha')
    run(**vars(parser.parse_args()))
