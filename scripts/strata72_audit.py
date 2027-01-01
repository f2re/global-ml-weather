"""Rebuild STRATA72 scores and warning decisions from disjoint published subsets."""
from argparse import ArgumentParser
from fractions import Fraction
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_metrics import SEASONS
from scripts.bal72_report import stats
from scripts.energy_issuance import stamp
from scripts.flow72_energy_report import summarize
from scripts.flow72_report import STAGES, gates
from scripts.net72_report import WIND, SCALAR
from scripts.prepare_qc_retraining import pinned
from scripts.strata72_calendar import PLAN, schedule
from scripts.strata72_issue import METHODS, VARIANTS
from scripts.strata72_report import STRATA
from scripts.strata72_verify import FRESH

MODELS = (*METHODS, 'gfs')
LEADS = tuple(map(str, range(3, 73, 3)))


def reconcile(rows, total, metric, *, scalar=False, models=MODELS):
    """Weight squared errors by pairs. An empty group has no score."""
    n = sum(row['n'] for row in rows)
    if n != total['n'] or any(type(r['n']) is not int or r['n'] < 0 for r in [*rows, total]):
        raise ValueError('Inconsistent pair count')

    def value(row, name):
        x = row['rmse'][name] if scalar else row[name]['rmse_'+metric]
        if not row['n'] and x is None:
            return 0.
        if not row['n'] or x is None or not isfinite(x) or x < 0:
            raise ValueError('Invalid RMSE support')
        return x

    for name in models:
        sse = fsum(r['n']*value(r, name)**2 for r in rows)
        if not isclose(sse, n*value(total, name)**2, rel_tol=1e-10):
            raise ValueError('Inconsistent RMSE for '+metric+' '+name)


def check_alerts(row, *, models=MODELS):
    n, events = row['n'], row['events']
    if type(events) is not int or not 0 <= events <= n:
        raise ValueError('Invalid event count')
    for name in models:
        m = row[name]
        hits, false = m['hits'], m['false']
        if (type(hits) is not int or type(false) is not int
                or not 0 <= hits <= events or not 0 <= false <= n-events
                or m['alerts'] != hits+false or m['misses'] != events-hits
                or m['far'] != (false/(hits+false) if hits+false else None)
                or m['pod'] != (hits/events if events else None)):
            raise ValueError('Invalid contingency table for '+name)
    old, new = row['base'], row['new']
    status = 'undefined'
    if events and old['alerts'] and new['alerts']:
        gain = Fraction(old['false'], old['alerts']) - Fraction(new['false'], new['alerts'])
        status = 'pass' if gain >= Fraction(1, 20) and new['hits'] >= old['hits'] else 'fail'
    if status != row['vs']['base']['status']:
        raise ValueError('Incorrect FAR or recall decision')
    return status


def wind_partition(rows, total, *, models=MODELS):
    for metric in WIND:
        reconcile(rows, total, metric, models=models)
    for row in [*rows, total]:
        check_alerts(row, models=models)
    if total['events'] != sum(r['events'] for r in rows):
        raise ValueError('Incomplete events')
    for name in models:
        for field in ('hits', 'false'):
            if total[name][field] != sum(r[name][field] for r in rows):
                raise ValueError('Inconsistent warning counts')


def verify_wind(wind, coverage, dates, report, *, timed, models=MODELS):
    issues = wind['by_issue']
    if (set(issues) != {t.isoformat() for t in dates} or set(wind['upper_by_lead']) != set(LEADS)
            or set(wind['by_lead']) != set(LEADS) or set(wind['seasons']) != set(SEASONS)):
        raise ValueError('Incomplete calendar or leads')
    for t in dates:
        group, r = issues[t.isoformat()], coverage[stamp(t, 'both')]
        if (group['n'], group['observed']) != (r['wind_common'], r['wind_observed']):
            raise ValueError('Inconsistent sounding coverage')
    total = wind['total']
    if total['observed'] != total['n'] + sum(wind['excluded_observations'].values()):
        raise ValueError('Incomplete observation exclusions')
    for axis in ('by_issue', 'by_height_m', 'by_lead'):
        wind_partition(list(wind[axis].values()), total, models=models)
    wind_partition(list(wind['upper_by_lead'].values()), wind['upper'], models=models)
    wind_partition([s['upper'] for s in wind['seasons'].values()], wind['upper'], models=models)
    for season, months in SEASONS.items():
        sub = wind['seasons'][season]
        keys = [t.isoformat() for t in dates if t.month in months]
        wind_partition([issues[k] for k in keys], sub['total'], models=models)
        wind_partition(list(sub['by_lead'].values()), sub['total'], models=models)
        if not timed:
            entry = report['seasons'][season]
            if (entry['wind'] != sub['total'] or entry['upper'] != sub['upper']
                    or entry['issues'] != keys):
                raise ValueError('Changed seasonal decision')
    entry = report['timed'] if timed else report
    for h, row in wind['by_lead'].items():
        wind_partition([s['by_lead'][h] for s in wind['seasons'].values()], row, models=models)
        if any(row[k] != entry['by_lead'][h][k] for k in ('n', 'events', 'new', 'base', 'standard', 'vs')):
            raise ValueError('Changed lead decision')
    alerts = {k: [] for k in ('pass', 'fail', 'undefined')}
    for h in LEADS:
        alerts[check_alerts(wind['by_lead'][h], models=models)].append(int(h))
    if (entry['wind'] != total or entry['upper'] != wind['upper'] or wind['scientific_acceptance'] is not False
            or entry['decisions'] != gates(wind) or alerts != entry['decisions']['alerts']):
        raise ValueError('Changed wind decision')
    return dict(n=total['n'], upper=wind['upper']['n'], alerts=alerts,
                lost_hits=[int(h) for h in LEADS if wind['by_lead'][h]['new']['hits']
                           < wind['by_lead'][h]['base']['hits']])


def verify_scalars(base, coverage, dates, report, *, models=MODELS):
    for season, months in {'all': range(1, 13), **SEASONS}.items():
        name = 'thermo.json' if season == 'all' else 'thermo_'+season+'.json'
        data = read_json(base/name)
        entry = report if season == 'all' else report['seasons'][season]
        if data['total'] != entry['thermo']:
            raise ValueError('Changed thermodynamic scores')
        for k, total in data['total'].items():
            rows = [coverage[stamp(t, 'both')]['total'][k] for t in dates if t.month in months]
            reconcile(rows, total, k, scalar=True, models=models)
            for axis in ('by_lead', 'by_height_m', 'nearest_hpa'):
                reconcile([r[k] for r in data[axis].values()], total, k, scalar=True, models=models)


def interval(values, a, b):
    """Rebuild the paired percentile limits from whole-issue squared errors."""
    if len(values) < 2:
        return None
    count = len(values)
    draw = np.random.default_rng(461).integers(0, count, (2000, count))
    weights = np.asarray([n for n, _ in values])[draw]

    def pooled(model):
        errors = np.asarray([v[model] for _, v in values])[draw]
        return np.sqrt(np.average(errors**2, weights=weights, axis=1))

    return np.quantile(pooled(a)-pooled(b), [.025, .975]).tolist()


def verify_differences(paired, wind, scalar, dates, *, spec=STRATA):
    """Use each period's own support, including missing issue blocks."""
    models = (*spec.methods, 'gfs')
    if set(paired) != {a+'_minus_'+b for a, b in spec.contrasts}:
        raise ValueError('Incorrect paired difference inventory')
    for k in (*WIND, *SCALAR):
        if k in WIND:
            rows = [wind[t.isoformat()] for t in dates]
            values = [(r['n'], {m: r[m]['rmse_'+k] for m in models}) for r in rows if r['n']]
        else:
            rows = [scalar[stamp(t, 'both')]['total'][k] for t in dates]
            values = [(r['n'], r['rmse']) for r in rows if r['n']]
        n = sum(count for count, _ in values)
        rmse = {m: sqrt(fsum(count*x[m]**2 for count, x in values)/n) for m in models} if n else {}
        for a, b in spec.contrasts:
            x = paired[a+'_minus_'+b][k]
            if not n and x is None:
                continue
            if (not n or x is None or x['n'] != n or x['releases'] != len(values)
                    or x['wins'] != sum(y[a] < y[b] for _, y in values)
                    or not isclose(x['delta'], rmse[a]-rmse[b], abs_tol=1e-10, rel_tol=1e-10)):
                raise ValueError('Incorrect paired difference')
            limits = interval(values, a, b)
            actual = x['interval95']
            if (limits is None and actual is not None) or (limits is not None and (
                    not isinstance(actual, list) or len(actual) != 2
                    or not np.allclose(limits, actual, atol=1e-10, rtol=1e-10))):
                raise ValueError('Incorrect paired interval')


def audit(dest, issued, seal, dates, panel, *, spec=STRATA, season_check=None):
    models = (*spec.methods, 'gfs')
    decision = dest/'report/decision.json'
    report = read_json(decision)
    lock = pinned(dest.parent/'fit/selected.json', seal['choice'])
    if report['selected_epochs'] != spec.epoch_check(lock, read_json(spec.plan)):
        raise ValueError('Incorrect selected epochs')
    refs = report['receipts']
    if (refs['issued'] != issued or refs['holdout'] != panel or refs['choice'] != seal['choice']
            or refs['plan'] != sha256(spec.plan) or report['scientific_acceptance'] is not False
            or report['prospective'] is not False or report['son'] != report['seasons']['SON']
            or report['best'] != 'new' or report['panel'] != dest.name):
        raise ValueError('Unexpected decision')
    results = {}
    for folder in STAGES:
        base = dest/folder
        meta = stats(dest, folder, issued, seal, plan=spec.plan)
        if (sha256(base/'summary.json') != refs['verification'][folder] or meta['holdout'] != panel
                or meta['gfs'] != spec.vectors or meta['thermo'] != spec.scalars
                or meta['scientific_acceptance'] is not False or meta['prospective'] is not False):
            raise ValueError('Unverified source')
        files = meta['files']
        if folder == 'scalars':
            if not {'thermo.json', 'thermo.csv', *(f'thermo_{k}.json' for k in SEASONS)}.issubset(files):
                raise ValueError('Incomplete thermodynamic scores')
            verify_scalars(base, meta['coverage'], dates, report, models=models)
            scalar = meta['coverage']
        else:
            wind = read_json(base/'wind.json')
            if 'wind.json' not in files or wind['csv_sha256'] != files['wind.csv']:
                raise ValueError('Incomplete wind scores')
            timed = folder == 'wind_timed'
            results[folder] = verify_wind(wind, meta['coverage'], dates, report, timed=timed, models=models)
            if season_check is not None:
                season_check(wind, report['timed'] if timed else report)
            if folder == 'wind':
                issues = wind['by_issue']
    for key, window in [('paired', dates), ('paired_exposed', dates[:6]), ('paired_son', dates[6:])]:
        verify_differences(report[key], issues, scalar, window, spec=spec)
    return dict(decision=sha256(decision), figure=sha256(dest/'report/season.png'), **results)


def run(root, issued):
    out = root/'audit.json'
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    cfg = read_json(PLAN)
    dates, _ = schedule(cfg)
    seal = pinned(root/'issued/issued.json', issued)
    energy = pinned(root/'issued/energy.json', seal['energy'])
    if (set(energy) != {stamp(t, 'both') for t in dates} or set(energy) != set(seal['cases'])
            or seal['plan'] != sha256(PLAN) or seal['test_read'] is not False or seal['best'] != 'new'
            or seal['choice'] != sha256(root/'fit/selected.json')):
        raise ValueError('Invalid issuance')
    totals, _ = summarize(energy, VARIANTS)
    panels = {k: audit(root/k, issued, seal, dates, digest)
              for k, digest in [('main', cfg['panel']), ('external', cfg['external']), ('fresh', FRESH)]}
    atomic_json(out, dict(issued=issued, plan=seal['plan'], panels=panels, scientific_acceptance=False,
                          energy=totals, posthoc=True, selection_changed=False))
    print('Audit', sha256(out))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    run(**vars(parser.parse_args()))
