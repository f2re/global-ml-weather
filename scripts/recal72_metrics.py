"""Paired RECAL72 evaluation on fixed observation-level wind samples."""
from argparse import ArgumentParser
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import artifact, atomic_json, local_path, read_arrays, read_json, sha256
from global_weather.vertical import PRESSURE_HPA

BASE = Path(__file__).resolve().parents[1] / 'experiments/measured-profile-scale'
CALENDAR = {'exchange': 'exchange72', 'high': 'high72', 'late': 'grid72_fresh'}
PREVIOUS = {'exchange': 'grid72', 'late': 'grid72/late', 'high': 'loss72/paired'}
SEASONS = ('DJF', 'MAM', 'JJA', 'SON')
LEADS = range(3, 73, 3)
WINDS = ('stable', 'new', 'flow', 'persistence', 'noaa')
PROBS = ('stable', 'raw', 'global', 'seasonal')
PROB_METRICS = ('brier', 'logloss', 'ece')
WIND_METRICS = ('rmse_u', 'rmse_v', 'mae_u', 'mae_v', 'bias_u', 'bias_v')
EVENT_METRICS = ('hits', 'false', 'far', 'pod')
FIELDS = ('sample', 'axis', 'slice', 'method', 'threshold', 'n', 'events', 'alerts', 'misses',
          *EVENT_METRICS, *WIND_METRICS, *PROB_METRICS)
SEED, REPEATS = 461, 2000


def validate(x, gfs=False):
    required = {'u', 'v', 'lat', 'pressure', 'lead', *PROBS}
    required.update(f'{name}_{c}' for name in WINDS for c in 'uv')
    if gfs:
        required.update(('gfs_u', 'gfs_v'))
    elif 'gfs_u' in x or 'gfs_v' in x:
        raise ValueError('Unexpected GFS reference')
    if not required.issubset(x) or not x['u'].size:
        raise ValueError('Incomplete wind sample')
    for k in required:
        a = x[k]
        if (a.ndim != 1 or a.shape != x['u'].shape or a.dtype.kind not in 'fiu'
                or not np.isfinite(a).all()):
            raise ValueError(f'Inconsistent paired support: {k}')
    if (not np.isin(x['lead'], list(LEADS)).all() or np.any(np.abs(x['lat']) > 90)
            or np.any((x['pressure'] < 1) | (x['pressure'] > 1000))
            or any(np.any((x[k] < 0) | (x[k] > 1)) for k in PROBS)):
        raise ValueError('Invalid lead, latitude, pressure (hPa) or probability')
    return {k: np.asarray(x[k], dtype=float) for k in sorted(required)}


def scores(x, cuts, mask=slice(None)):
    """Common support, one vote per measured vector. No imputation or model-specific filtering."""
    u, v = x['u'][mask], x['v'][mask]
    truth = np.hypot(u, v) >= 30.
    n, events = len(u), int(truth.sum())

    def alarms(alert, threshold):
        issued, hits = int(alert.sum()), int((alert & truth).sum())
        return dict(n=n, events=events, threshold=threshold, alerts=issued, hits=hits, false=issued-hits,
                    misses=events-hits, far=(issued-hits)/issued if issued else None,
                    pod=hits/events if events else None)

    rows = {}
    winds = (*WINDS, 'gfs') if 'gfs_u' in x else WINDS
    for name in winds:
        a, b = x[name+'_u'][mask], x[name+'_v'][mask]
        row = alarms(np.hypot(a, b) >= 30., 30.)
        for c, e in (('u', a-u), ('v', b-v)):
            row['rmse_'+c] = float(np.sqrt(np.mean(e**2))) if n else None
            row['bias_'+c] = float(e.mean()) if n else None
            row['mae_'+c] = float(np.abs(e).mean()) if n else None
        rows['stable_wind' if name == 'stable' else name] = row
    for name in PROBS:
        p = x[name][mask]
        q = np.clip(p, 1e-12, 1.-1e-12)
        bins = np.minimum((10*p).astype(int), 9)
        residuals = np.bincount(bins, weights=p-truth, minlength=10)
        rows[name] = dict(**alarms(p >= cuts[name], cuts[name]),
                          brier=float(np.square(p-truth).mean()) if n else None,
                          logloss=float(-np.where(truth, np.log(q), np.log1p(-q)).mean()) if n else None,
                          ece=float(np.abs(residuals).sum()/n) if n else None, residuals=residuals)
    return rows


def draws(seasons, late):
    """Keep all leads, panels, levels and forecasts of each issue together."""
    rng = np.random.default_rng(SEED)
    if late:
        if len(seasons) != 6:
            raise ValueError('Incomplete late cohort')
        return rng.integers(6, size=(REPEATS, 6))
    blocks = [np.flatnonzero(np.asarray(seasons) == s) for s in SEASONS]
    if len(seasons) != 8 or any(len(b) != 2 for b in blocks):
        raise ValueError('Two issues per season required')
    return np.hstack([rng.choice(b, (REPEATS, 2)) for b in blocks])


def resampled(rows, indices):
    """Recompute all nonlinear scores from pooled sufficient statistics per replicate."""
    result = {}
    for name in rows[0]:
        values = [r[name] for r in rows]

        def take(key):
            return np.asarray([v[key] for v in values])[indices]

        n = take('n')
        weights = n/n.sum(1, keepdims=True)
        alerts, hits, events = (take(k).sum(1) for k in ('alerts', 'hits', 'events'))
        with np.errstate(invalid='ignore', divide='ignore'):
            stats = dict(hits=hits, false=alerts-hits, far=(alerts-hits)/alerts, pod=hits/events)
        if name in PROBS:
            stats['ece'] = np.abs(take('residuals').sum(1)).sum(1)/n.sum(1)
            for k in ('brier', 'logloss'):
                stats[k] = (weights*take(k)).sum(1)
        else:
            for k in WIND_METRICS:
                stats[k] = (np.sqrt((weights*take(k)**2).sum(1)) if k.startswith('rmse')
                            else (weights*take(k)).sum(1))
        result[name] = stats
    return result


def intervals(cohort, seasons, rows, total):
    samples = resampled(rows, draws(seasons, cohort == 'late'))
    wind_refs = ['stable_wind', 'flow', 'noaa', 'persistence']
    if 'gfs' in samples:
        wind_refs.append('gfs')
    for method, references in [('new', wind_refs),
                               ('seasonal', ['stable', 'raw', 'global']),
                               ('global', ['stable', 'raw']), ('raw', ['stable'])]:
        for ref in references:
            for k, values in samples[method].items():
                delta = values - samples[ref][k]
                valid = np.isfinite(delta)
                a, b = total[method][k], total[ref][k]
                bounds = np.percentile(delta, [2.5, 97.5]) if valid.all() else (None, None)
                yield dict(sample=cohort, method=method, reference=ref, metric=k,
                           delta=None if a is None or b is None else a-b,
                           valid=int(valid.sum()), low=bounds[0], high=bounds[1])


def gate(ref, candidate, strict=False):
    """Exact FAR difference in proportions, including the 5 percentage point boundary."""
    a, b = ref['alerts'], candidate['alerts']
    if not a or not b or not ref['events'] or not candidate['events']:
        return 'undefined'
    gain = candidate['hits']*a-ref['hits']*b
    better = 20*gain >= a*b if strict else gain > 0
    return 'pass' if better and candidate['hits'] >= ref['hits'] else 'fail'


def decision(total, seasons, leads):
    wind = {k: total['new'][k] < total['stable_wind'][k] for k in ('rmse_u', 'rmse_v')}
    calibration = {ref: {k: total['seasonal'][k] < total[ref][k] for k in PROB_METRICS}
                   for ref in ('stable', 'raw', 'global')}
    alerts = {s: gate(r['stable'], r['seasonal']) for s, r in {'all': total, **seasons}.items()}
    strict = {str(h): gate(leads[h]['flow'], leads[h]['seasonal'], strict=True) for h in LEADS}
    return dict(wind=wind, calibration=calibration, warnings=alerts, flow_by_lead=strict,
                strict_pass=all(r == 'pass' for r in strict.values()),
                research_pass=all(wind.values()) and all(calibration['stable'].values())
                and all(r == 'pass' for r in alerts.values()))


def rowset(sample, axis, label, rows):
    for name, values in rows.items():
        yield dict(sample=sample, axis=axis, slice=label, method=name,
                   **{k: v for k, v in values.items() if k != 'residuals'})


def controls(sample, old, rows):
    """Fail if an archived reference changed, even if pooled skill still looks plausible."""
    if sample == 'high':
        old = old['total']
    names = {'stable_wind': 'new' if sample == 'high' else 'stable', 'flow': 'base',
             'noaa': 'noaa', 'persistence': 'persistence'}
    if sample != 'late':
        names['gfs'] = 'gfs'
    for name, key in names.items():
        r = rows[name]
        if (any(r[k] != old[k] for k in ('n', 'events'))
                or any(r[k] != old[key][k] for k in ('alerts', 'hits'))
                or any(abs(r[k]-old[key][k]) > 1e-10 for k in WIND_METRICS)):
            raise ValueError(f'Changed {sample} physical control: {name}')
    if sample != 'high':
        r, ref = rows['stable'], old['stable_map']
        if (any(r[k] != ref[k] for k in ('alerts', 'hits'))
                or any(abs(r[k]-ref[k]) > 1e-10 for k in PROB_METRICS)):
            raise ValueError(f'Changed {sample} STABLE72 map')


def cohort_tables(sample, files, cuts):
    blocks, rows, labels, strata = [], [], [], []
    previous = read_json(BASE/PREVIOUS[sample]/'results.json')['by_issue']
    for path in files:
        x = validate(read_arrays(path, limit=64*1024**2), gfs=sample != 'late')
        blocks.append(x)
        issue = datetime.strptime(path.stem, '%Y%m%dT%H')
        labels.append(SEASONS[(issue.month % 12)//3])
        rows.append(scores(x, cuts))
        controls(sample, previous[issue.isoformat()+'+00:00'], rows[-1])
        strata.extend(rowset(sample, 'issue', path.stem, rows[-1]))
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    total = scores(data, cuts)
    season = np.repeat(labels, [len(b['u']) for b in blocks])

    def group(axis, masks):
        table = {}
        for label, mask in masks.items():
            table[label] = scores(data, cuts, mask)
            strata.extend(rowset(sample, axis, label, table[label]))
        if sum(r['stable']['n'] for r in table.values()) != len(season):
            raise ValueError('Non-exhaustive partition')
        return table

    seasons = group('season', {s: season == s for s in SEASONS if s in labels})
    leads = group('lead_h', {h: data['lead'] == h for h in LEADS})
    group('latitude', {'arctic': data['lat'] >= 66.5, 'other': data['lat'] < 66.5})
    p = data['pressure']
    group('pressure_hpa', {**{str(h): p == h for h in PRESSURE_HPA}, 'off_level': ~np.isin(p, PRESSURE_HPA)})
    group('layer_hpa', {'1-100': p <= 100, '100-300': (100 < p) & (p <= 300), '300-1000': p > 300})
    return (list(rowset(sample, 'total', 'all', total)), strata,
            list(intervals(sample, labels, rows, total)), decision(total, seasons, leads))


def plot(out):
    """Render matched candidate minus baseline contrasts using the saved CSV."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    with (out/'intervals.csv').open(encoding='utf8') as stream:
        data = {(r['sample'], r['metric']): r for r in csv.DictReader(stream)
                if (r['method'] == 'new' and r['reference'] == 'stable_wind' and r['metric'] in WIND_METRICS)
                or (r['method'] == 'seasonal' and r['reference'] == 'stable')}
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 8.2))
    fig.subplots_adjust(left=.14, right=.96, top=.83, bottom=.135, wspace=.22, hspace=.72)
    ink = '#183550'
    fig.text(.04, .94, 'Ветер   /   RECAL72 минус STABLE72', fontsize=20, color=ink, weight='bold')
    fig.text(.04, .895, 'Общие измерения IGRA за 2026 год  •  Сроки от +3 до +72 ч  •  Порог события 30 м/с',
             fontsize=11, color=ink)
    metrics = [('rmse_u', 'Ошибка U (RMSE), м/с', 1), ('rmse_v', 'Ошибка V (RMSE), м/с', 1),
               ('brier', 'Оценка Брайера × 10⁴', 10000), ('ece', 'Ошибка калибровки, п.п.', 100),
               ('far', 'Доля ложных тревог, п.п.', 100), ('pod', 'Полнота обнаружения, п.п.', 100)]
    for j, (ax, (name, title, scale)) in enumerate(zip(axes.flat, metrics, strict=True)):
        ax.set_title(title, loc='left', weight='bold', color=ink, fontsize=12, pad=8)
        ax.set_yticks(range(3), ['EXCHANGE72', 'HIGH72', 'Поздние'] if j % 2 == 0 else ['']*3)
        ax.set_ylim(2.6, -.6)
        ax.tick_params(colors=ink, length=0, pad=6, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e2e9ee')
        ax.axvline(0, lw=1, color=ink)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, sample in enumerate(CALENDAR):
            row = data[sample, name]
            if not row['delta']:
                ax.text(0, i, '  нет оценки', va='center', color=ink)
                continue
            value = float(row['delta'])*scale
            improved = value > 0 if name == 'pod' else value < 0
            color = '#06786c' if improved else '#b6471a'
            if row['low']:
                ax.plot([float(row[k])*scale for k in ('low', 'high')], [i, i],
                        lw=2.6, solid_capstyle='round', color=color)
            ax.scatter(value, i, color=color, s=60, edgecolor='white', zorder=5)
    fig.text(.04, .055, 'Точки — разности по всем парам. Отрезки — 95% парные интервалы по выпускам (2 000 повторов).',
             color=ink, fontsize=10)
    fig.text(.04, .029, 'Зелёный цвет означает улучшение. Для полноты лучше рост, для остальных показателей — снижение.',
             color=ink, fontsize=10)
    fig.savefig(out/'comparison.png', dpi=165)
    plt.close(fig)


def inputs(root):
    index = read_json(root/'pairs/index.json')
    config = read_json(root/'thresholds.json')
    if (index['plan'] != sha256(BASE/'recal72.json') or index['thresholds'] != sha256(root/'thresholds.json')
            or config['test_read'] is not False or config['plan'] != index['plan']
            or config['selection'] != sha256(root/'fit/selected.json')
            or config['calibration'] != sha256(root/'calibration.json')
            or index['issued'] != sha256(root/'issued/issued.json')
            or not isinstance(config['validation_guard'], bool)):
        raise ValueError('Changed RECAL72 inputs')
    scores = config['validation']
    if (gate(scores['stable'], scores['seasonal']) == 'pass') != config['validation_guard']:
        raise ValueError('Invalid validation guard')
    for name in ('global', 'raw', 'seasonal'):
        for axis in ('season', 'lead'):
            for key, ref in scores['stable'][axis].items():
                if scores[name][axis][key]['hits'] < ref['hits']:
                    raise ValueError('Lost STABLE72 validation hits')
    cuts = config['thresholds']
    control = read_json(BASE/'grid72/heads.json')['models']['stable_map']['threshold']
    if (set(cuts) != set(PROBS) or cuts['stable'] != control
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in cuts.values())):
        raise ValueError('Invalid warning threshold')
    paths = {}
    for sample, plan in CALENDAR.items():
        dates = [datetime.strptime(t, '%Y-%m-%dT%H:%M:%SZ') for t in read_json(BASE/(plan+'.json'))['issues']]
        paths[sample] = [f'{sample}/{t:%Y%m%dT%H}.npz' for t in dates]
    expected = [name for names in paths.values() for name in names]
    if len(set(expected)) != 22 or set(index['files']) != set(expected):
        raise ValueError('Changed RECAL72 calendar')
    files = {sample: [artifact(root/'pairs', dict(path=name, sha256=index['files'][name]), limit=64*1024**2)
                      for name in names] for sample, names in paths.items()}
    return config, files


def write_csv(path, rows, fields):
    with path.open('x', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(root):
    from scripts.flow72_validate import revision

    receipts = ['pairs/index.json', 'thresholds.json', 'issued/issued.json']
    checks = {k: sha256(local_path(root, k)) for k in receipts}
    config, files = inputs(root)
    summary, strata, contrasts, decisions = [], [], [], {}
    for sample, paths in files.items():
        totals, groups, bounds, decisions[sample] = cohort_tables(sample, paths, config['thresholds'])
        summary.extend(totals)
        strata.extend(groups)
        contrasts.extend(bounds)
    if any(sha256(root/k) != h for k, h in checks.items()):
        raise ValueError('Changed receipts while evaluating')
    inputs(root)  # Revalidate file hashes before publishing a result.
    out = root/'tables'
    out.mkdir()
    write_csv(out/'summary.csv', summary, FIELDS)
    write_csv(out/'strata.csv', strata, FIELDS)
    write_csv(out/'intervals.csv', contrasts, list(contrasts[0]))
    plot(out)
    result = dict(commit=revision(), plan=sha256(BASE/'recal72.json'), inputs=checks,
                  files={p.name: sha256(p) for p in sorted(out.iterdir())},
                  seed=SEED, repeats=REPEATS, unit='paired IGRA wind observation, m/s',
                  probability='P(speed >= 30 m/s), 10 equal-width ECE bins, natural log loss clipped at 1e-12',
                  validation_guard=config['validation_guard'], cohorts=decisions,
                  research_pass=config['validation_guard'] and all(v['research_pass'] for v in decisions.values()),
                  strict_pass=all(v['strict_pass'] for v in decisions.values()),
                  prospective=False, scientific_acceptance=False)
    atomic_json(out/'decision.json', result)
    print('Paired results', sha256(out/'decision.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(**vars(parser.parse_args()))
