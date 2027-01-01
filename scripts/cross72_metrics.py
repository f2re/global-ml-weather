"""Compare STABLE72 probability maps on identical, archived wind observations."""
from argparse import ArgumentParser
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import artifact, atomic_json, read_arrays, read_json, sha256
from global_weather.vertical import PRESSURE_HPA
from scripts.alert_metrics import counts
from scripts.flow72_validate import revision
from scripts.recal72_metrics import BASE, CALENDAR, LEADS, PROB_METRICS, REPEATS, SEASONS, SEED, draws, gate

PLAN = BASE/'cross72.json'
ARCHIVE = BASE/'recal72'
PROBS = ('stable', 'global', 'seasonal', 'recal')
METHODS = (*PROBS, 'seasonal_recal_cut', 'safe')
DELTAS = ('misses', 'false', 'far', 'pod')
FIELDS = ('sample', 'axis', 'slice', 'method', 'threshold', 'n', 'events', 'alerts', 'misses',
          'hits', 'false', 'far', 'pod', *PROB_METRICS, *('d_'+k for k in DELTAS), 'guard')


def checked(block, season, cuts):
    keys = (*PROBS, 'flow_u', 'flow_v', 'u', 'v', 'lat', 'pressure', 'lead')
    if not set(keys).issubset(block) or not block['u'].size or season not in SEASONS:
        raise ValueError('Missing CROSS72 data')
    x = {}
    for k in keys:
        a = block[k]
        if (a.ndim != 1 or a.shape != block['u'].shape or a.dtype.kind not in 'iuf'
                or not np.isfinite(a).all()):
            raise ValueError('Inconsistent pairs or nonfinite forecasts')
        x[k] = np.asarray(a, dtype=float)
    if (np.any(np.abs(x['lat']) > 90) or not np.isin(x['lead'], list(LEADS)).all()
            or np.any((x['pressure'] < 10) | (x['pressure'] > 1000))
            or any(np.any((x[k] < 0) | (x[k] > 1)) for k in PROBS)):
        raise ValueError('Invalid wind support or probability')
    # Fallback changes both the alert and the underlying probability, only by issue season.
    cut = cuts['safe'][season]
    x['safe'] = x['stable'] if cut is None else x['seasonal']
    x['cut'] = np.full(len(x['u']), cuts['stable'] if cut is None else cut)
    return x


def guard(reference, candidate):
    if not all(r['events'] and r['alerts'] for r in (reference, candidate)):
        return 'undefined'
    if any(reference[k] != candidate[k] for k in ('n', 'events')):
        raise ValueError('Unpaired warning support')
    far_ok = candidate['false']*reference['alerts'] <= reference['false']*candidate['alerts']
    ok = far_ok and all(candidate[k] <= reference[k] for k in ('misses', 'false'))
    return 'pass' if ok else 'fail'


def scores(x, cuts, mask=slice(None)):
    y = np.hypot(x['u'][mask], x['v'][mask]) >= 30.
    n = len(y)
    common = dict(n=n, events=int(y.sum()))
    flow = np.hypot(x['flow_u'][mask], x['flow_v'][mask]) >= 30.
    rows = {'flow': dict(**common, **counts(y, flow), threshold=30.)}
    for name in METHODS:
        p = x['seasonal' if name == 'seasonal_recal_cut' else name][mask]
        threshold = cuts['recal' if name in ('seasonal_recal_cut', 'recal') else 'stable']
        cut = threshold
        if name == 'safe':
            cut = x['cut'][mask]
            threshold = float(cut[0]) if n and np.all(cut == cut[0]) else None
        bins = np.minimum((10*p).astype(int), 9)
        residuals = np.bincount(bins, weights=p-y, minlength=10)
        q = np.clip(p, 1.e-12, 1.-1.e-12)
        rows[name] = dict(**common, **counts(y, p >= cut), threshold=threshold,
                          brier=float(np.mean((p-y)**2)) if n else None,
                          logloss=float(-np.mean(np.where(y, np.log(q), np.log1p(-q)))) if n else None,
                          ece=float(np.abs(residuals).sum()/n) if n else None, residuals=residuals)
    return rows


def rowset(sample, axis, label, rows):
    ref = rows['stable']
    for name, values in rows.items():
        delta = {'d_'+k: None if ref[k] is None or values[k] is None else values[k]-ref[k] for k in DELTAS}
        yield dict(sample=sample, axis=axis, slice=label, method=name, guard=guard(ref, values),
                   **delta, **{k: v for k, v in values.items() if k != 'residuals'})


def decision(total, seasons, leads, name='safe'):
    ref, new = total['stable'], total[name]
    checks = {s: guard(rows['stable'], rows[name]) for s, rows in {'all': total, **seasons}.items()}
    reduction = any(new[k] < ref[k] for k in ('misses', 'false'))
    calibration = {k: new[k] < ref[k] for k in PROB_METRICS}
    strict = {str(h): gate(leads[h]['flow'], leads[h][name], strict=True) for h in LEADS}
    passed = all(v == 'pass' for v in checks.values()) and reduction and all(calibration.values())
    return dict(warnings=checks, strict_reduction=reduction, calibration=calibration, research_pass=passed,
                flow_by_lead=strict, strict_pass=all(v == 'pass' for v in strict.values()))


def bootstrap(rows, indices):
    """Pool sufficient statistics for each issue draw, including signed calibration bins."""
    samples = {}
    for name in METHODS:
        def take(key):
            return np.asarray([r[name][key] for r in rows])[indices]
        n = take('n')
        total = n.sum(1)
        misses, false, hits = [take(k).sum(1) for k in ('misses', 'false', 'hits')]
        with np.errstate(divide='ignore', invalid='ignore'):
            samples[name] = dict(
                misses=misses, false=false, far=false/(false+hits), pod=hits/(hits+misses),
                brier=(take('brier')*n).sum(1)/total, logloss=(take('logloss')*n).sum(1)/total,
                ece=np.abs(take('residuals').sum(1)).sum(1)/total)
    return samples


def intervals(sample, label, rows, total, indices):
    reps = bootstrap(rows, indices)
    for name in METHODS[1:]:
        for k, values in reps[name].items():
            delta = values-reps['stable'][k]
            valid = np.isfinite(delta)
            a, b = total[name][k], total['stable'][k]
            # A single release cannot give an empirical between-release interval.
            bounds = np.percentile(delta, [2.5, 97.5]) if len(rows) > 1 and valid.all() else (None, None)
            yield dict(sample=sample, season=label, releases=len(rows), method=name, reference='stable',
                       metric=k, delta=None if a is None or b is None else a-b,
                       valid=int(valid.sum()), low=bounds[0], high=bounds[1])


def controls(archive, sample, issue, rows):
    for name, old in [('stable', 'stable'), ('recal', 'seasonal'), ('flow', 'flow')]:
        ref, row = archive[sample, issue, old], rows[name]
        if (any(row[k] != int(ref[k]) for k in ('n', 'events', 'hits', 'false', 'misses', 'alerts'))
                or (name != 'flow' and any(abs(row[k]-float(ref[k])) > 1.e-10 for k in PROB_METRICS))):
            raise ValueError(f'Changed {old} control for {sample}/{issue}')


def cohort(sample, paths, cuts, archive):
    blocks, labels, rows, strata = [], [], [], []
    for path in paths:
        issue = datetime.strptime(path.stem, '%Y%m%dT%H')
        season = SEASONS[(issue.month % 12)//3]
        block = checked(read_arrays(path, limit=64*1024**2), season, cuts)
        blocks.append(block)
        labels.append(season)
        rows.append(scores(block, cuts))
        controls(archive, sample, path.stem, rows[-1])
        strata.extend(rowset(sample, 'issue', path.stem, rows[-1]))
    x = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    seasons = np.repeat(labels, [len(b['u']) for b in blocks])
    total = scores(x, cuts)

    def group(axis, masks):
        table = {}
        for label, mask in masks.items():
            table[label] = scores(x, cuts, mask)
            strata.extend(rowset(sample, axis, label, table[label]))
        if sum(r['stable']['n'] for r in table.values()) != len(seasons):
            raise ValueError('Missing or duplicate evaluation rows')
        return table

    by_season = group('season', {s: seasons == s for s in SEASONS if s in labels})
    leads = group('lead_h', {h: x['lead'] == h for h in LEADS})
    group('latitude', {'arctic': x['lat'] >= 66.5, 'other': x['lat'] < 66.5})
    p = x['pressure']
    group('layer_hpa', {'10-100': p <= 100, '100-300': (100 < p) & (p <= 300), '300-1000': p > 300})
    group('pressure_hpa', {**{str(h): p == h for h in PRESSURE_HPA if h >= 10},
                           'off_level': ~np.isin(p, PRESSURE_HPA)})
    bounds = list(intervals(sample, 'all', rows, total, draws(labels, sample == 'late')))
    rng = np.random.default_rng(SEED)
    for s, pooled in by_season.items():
        subset = [r for r, label in zip(rows, labels, strict=True) if label == s]
        n = len(subset)
        bounds.extend(intervals(sample, s, subset, pooled, rng.integers(n, size=(REPEATS, n))))
    results = {name: decision(total, by_season, leads, name) for name in METHODS[1:]}
    return list(rowset(sample, 'total', 'all', total)), strata, bounds, results


def verify_issued(root, index):
    """Require the original issuance, thresholds and pairs even in a standalone replay."""
    for name in ('issued.json', 'thresholds.json', 'pairs/index.json'):
        if sha256(root/name) != sha256(BASE/'cross72'/name):
            raise ValueError('CROSS72 receipt differs from Git')
    seal = read_json(root/'issued.json')
    if (index['issued'] != sha256(root/'issued.json') or seal['test_read'] is not False
            or seal['plan'] != index['plan'] or seal['thresholds'] != index['thresholds']
            or len(seal['cases']) != 22):
        raise ValueError('Invalid CROSS72 issuance')


def inputs(root):
    config = read_json(root/'thresholds.json')
    index = read_json(root/'pairs/index.json')
    verify_issued(root, index)
    if (index['plan'] != sha256(PLAN) or config['plan'] != index['plan']
            or index['thresholds'] != sha256(root/'thresholds.json')
            or config['test_read'] is not False or type(config['validation_guard']) is not bool):
        raise ValueError('Changed CROSS72 receipts')
    cuts = config['thresholds']
    previous = read_json(ARCHIVE/'thresholds.json')['thresholds']
    if (cuts['stable'] != previous['stable'] or cuts['recal'] != previous['seasonal']
            or set(cuts['safe']) != set(SEASONS)
            or any(v is not None and (type(v) not in (int, float) or not 0 <= v <= 1)
                   for v in cuts['safe'].values())):
        raise ValueError('Incorrect thresholds or missing season')
    files = {}
    for sample, calendar in CALENDAR.items():
        dates = [datetime.strptime(t, '%Y-%m-%dT%H:%M:%SZ') for t in read_json(BASE/(calendar+'.json'))['issues']]
        names = [f'{sample}/{d:%Y%m%dT%H}.npz' for d in dates]
        files[sample] = [artifact(root/'pairs', dict(path=k, sha256=index['files'][k]), limit=64*1024**2)
                         for k in names]
    if (len(index['files']) != 22 or len({p.stem for paths in files.values() for p in paths}) != 22):
        raise ValueError('Incomplete or ambiguous issue calendar')
    return config, files


def plot(out, cuts):
    """Signed count changes, with the fallback policy distinct from an unchanged count."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    with (out/'strata.csv').open(encoding='utf8') as stream:
        rows = {(r['sample'], r['slice'], r['method']): r for r in csv.DictReader(stream)
                if r['axis'] == 'season'}
    samples = {'exchange': 'Exchange', 'high': 'High', 'late': 'Late'}
    keys = [(s, k) for s in samples for k in SEASONS if (s, k, 'stable') in rows]
    if len(keys) != 10:
        raise ValueError('Unexpected seasonal coverage')
    # Late shows November and December in chronological order.
    keys[-2:] = keys[-2:][::-1]
    fig, ax = plt.subplots(figsize=(11.8, 8.1))
    fig.subplots_adjust(left=.04, right=.96, bottom=.15, top=.78)
    ax.set_xlim(-2.9, 6.05)
    ax.set_ylim(len(keys)-.5, -.5)
    ax.set_axis_off()
    ink, green, red = '#183550', '#006552', '#a43318'
    fig.text(.04, .935, 'CROSS72   /   Изменение числа ошибок за сезон', color=ink,
             weight='bold', fontsize=20)
    fig.text(.04, .89, 'Разность со STABLE72   •   Общие пары IGRA за 2026 год   •   +3…+72 ч   •   Ветер от 30 м/с',
             color=ink, fontsize=11)
    headings = [('seasonal', 'Исходный порог'), ('seasonal_recal_cut', 'Порог RECAL72'), ('safe', 'Сезонное правило')]
    for j, (_, title) in enumerate(headings):
        ax.text(2*j+1, -1.33, title, ha='center', color=ink, weight='bold', fontsize=12)
        for i, label in enumerate(('Пропуски', 'Ложные')):
            ax.text(2*j+i+.5, -.74, label, ha='center', color=ink, fontsize=10)
    for pos, title in [(-2.8, 'Группа'), (-1.74, 'Сезон'), (-.97, 'События')]:
        ax.text(pos, -.74, title, color=ink, fontsize=10)
    for i, (sample, season) in enumerate(keys):
        if i == 0 or keys[i-1][0] != sample:
            ax.text(-2.8, i, samples[sample], va='center', color=ink, weight='bold', fontsize=11)
            ax.axhline(i-.5, color='#c6d3dd', lw=1)
        ax.text(-1.74, i, season, va='center', color=ink)
        ax.text(-.27, i, f"{int(rows[sample, season, 'stable']['events']):,}".replace(',', ' '),
                va='center', ha='right', color=ink)
        for j, (method, _) in enumerate(headings):
            fallback = method == 'safe' and cuts['safe'][season] is None
            for k, metric in enumerate(('d_misses', 'd_false')):
                v = int(rows[sample, season, method][metric])
                text = 'база' if fallback else (f'{v:+d}' if v else '0')
                bg, fg = (('#dbf2ec', green) if v < 0 else ('#fce6de', red)) if v else ('#f0f4f7', ink)
                x = 2*j+k
                ax.add_patch(Rectangle((x+.023, i-.455), .954, .91, color=bg))
                ax.text(x+.5, i, text, color=fg, ha='center', va='center', fontsize=11,
                        weight='bold' if v else 'normal')
    fig.text(.04, .083, 'Зелёный — меньше ошибок. Рыжий — больше. «База» означает возврат к карте и порогу STABLE72.',
             color=ink, fontsize=10)
    fig.text(.04, .045, 'Сезон определяется месяцем старта в UTC. В группе Late есть только ноябрь и декабрь.',
             color=ink, fontsize=10)
    fig.savefig(out/'comparison.png', dpi=160)
    plt.close(fig)


def run(root):
    refs = {k: sha256(root/k) for k in ('pairs/index.json', 'thresholds.json')}
    config, files = inputs(root)
    archive_path = ARCHIVE/'tables/strata.csv'
    if sha256(archive_path) != read_json(ARCHIVE/'tables/decision.json')['files']['strata.csv']:
        raise ValueError('Changed RECAL72 reference')
    with archive_path.open(encoding='utf8') as stream:
        archive = {(r['sample'], r['slice'], r['method']): r for r in csv.DictReader(stream)
                   if r['axis'] == 'issue'}
    cuts = config['thresholds']
    summary, strata, bounds, decisions = [], [], [], {}
    for sample, paths in files.items():
        totals, groups, intervals_, decisions[sample] = cohort(sample, paths, cuts, archive)
        summary.extend(totals)
        strata.extend(groups)
        bounds.extend(intervals_)
    inputs(root)
    if any(sha256(root/k) != h for k, h in refs.items()):
        raise ValueError('Inputs changed during evaluation')
    out = root/'tables'
    out.mkdir()
    for name, rows, columns in [('summary', summary, FIELDS), ('strata', strata, FIELDS),
                                ('intervals', bounds, list(bounds[0]))]:
        with (out/(name+'.csv')).open('x', newline='', encoding='utf8') as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    plot(out, cuts)
    verdict = dict(plan=sha256(PLAN), commit=revision(), inputs=refs, archive=sha256(archive_path),
                   files={p.name: sha256(p) for p in sorted(out.iterdir())}, cohorts=decisions,
                   seed=SEED, repeats=REPEATS, resampling='paired issues, seasonal except pooled late',
                   unit='IGRA profile-level wind pair, speed >= 30 m/s, lead in h, pressure in hPa',
                   primary='safe', fallback=[s for s in SEASONS if cuts['safe'][s] is None],
                   validation_guard=config['validation_guard'],
                   research_pass=config['validation_guard'] and all(v['safe']['research_pass']
                                                                   for v in decisions.values()),
                   strict_pass=all(v['safe']['strict_pass'] for v in decisions.values()),
                   prospective=False, scientific_acceptance=False)
    atomic_json(out/'decision.json', verdict)
    print('Seasonal evaluation', sha256(out/'decision.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
