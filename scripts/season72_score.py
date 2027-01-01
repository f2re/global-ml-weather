"""Score sealed wind forecasts on a common set of IGRA observations.

Run offline in a dedicated process. ecCodes' multi-field switch is global.
Callers are responsible for locking the dates, sites, targets and forecasts
before scoring. This comparison alone cannot certify an independent test.
"""
import csv
from datetime import datetime, timedelta
from hashlib import sha256 as array_digest
from pathlib import Path
import re

import numpy as np

from global_weather.pipeline.io import atomic_json, sha256
from global_weather.vertical import PRESSURE_HPA
from scripts import gfs_match
from scripts.alert_metrics import SEASONS, bootstrap, counts
from scripts.gs5_score import gate

COMPONENTS = ('u', 'v', 'speed')
METRICS = tuple(f'{m}_{c}' for m in ('rmse', 'mae', 'bias') for c in COMPONENTS)
EVENTS = ('hits', 'false', 'misses', 'alerts', 'far', 'pod')
REFERENCES = ('base', 'noaa', 'gfs')
STABLE_METHODS = ('base', 'high', 'wide', 'fixed', 'standard', 'new', 'persistence', 'noaa')
HIGH_METHODS = ('base', 'full', 'upper', 'wide', 'standard', 'new', 'persistence', 'noaa')
EXCHANGE_METHODS = ('base', 'flux', 'wind', 'thermal', 'standard', 'new', 'persistence', 'noaa')
STRATA_METHODS = ('base', 'height', 'moving', 'joint', 'standard', 'new', 'persistence', 'noaa')
FLOW_METHODS = ('base', 'fixed', 'decay', 'tendency', 'transport', 'full', 'new', 'persistence', 'noaa')


def _check(query, names):
    coords, obs, predictions, *height = query
    coords = np.asarray(coords, dtype=float)
    if (coords.ndim != 2 or coords.shape[1] != 4 or not np.isfinite(coords).all()
            or (np.abs(coords[:, 0]) > 90).any() or (coords[:, 1] < -180).any()
            or (coords[:, 1] > 360).any() or (coords[:, 2:] <= 0).any()
            or (coords[:, 3] > 72).any() or len(height) > 1 or set(predictions) != set(names)):
        raise ValueError('Invalid coordinates, lead or prediction set')
    n = len(coords)
    z = np.asarray(height[0], dtype=float) if height else np.full(n, np.nan)
    if z.shape != (n,) or np.isinf(z).any():
        raise ValueError('Expected measured geopotential heights in metres, NaN for unknown')

    def pair(x):
        x = np.asarray(x, dtype=float)
        if x.shape != (n, 2) or np.isinf(x).any():
            raise ValueError('Expected U,V pairs, NaN for missing values')
        return x

    return coords, pair(obs), {k: pair(predictions[k]) for k in names}, z


def _sample(ec, dates, queries, gfs, names):
    blocks, sources = [], {}
    for i, issue in enumerate(dates):
        coords, truth, methods, height = _check(queries[issue], names)
        path, digest = gfs[issue]
        # _cycle verifies every message and file hash, even for unused leads.
        uv, underground, grid = gfs_match._cycle(ec, Path(path), digest, issue, coords)
        if tuple(grid) != (360, 181) or np.isinf(uv).any():
            raise ValueError('Expected finite or masked 1-degree GFS forecasts')
        methods['gfs'] = uv
        blocks.append(dict(coords=coords, obs=truth, z=height, underground=underground,
                           cycle=np.full(len(coords), i), **methods))
        sources[issue.isoformat()] = dict(
            manifest_sha256=digest, grid=list(grid),
            arrays_sha256={k: array_digest(np.ascontiguousarray(x).tobytes()).hexdigest()
                           for k, x in blocks[-1].items() if k != 'cycle'})
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}, sources


def _stats(observed, predicted):
    target = np.hypot(*observed.T)
    speed = np.hypot(*predicted.T)
    out = counts(target >= 30., speed >= 30.)
    if not len(target):
        return dict(out, **dict.fromkeys(METRICS))
    for name, delta in zip(COMPONENTS, [*(predicted - observed).T, speed - target], strict=True):
        out['rmse_' + name] = float(np.sqrt(np.mean(delta**2)))
        out['mae_' + name] = float(np.mean(np.abs(delta)))
        out['bias_' + name] = float(np.mean(delta))
    return out


def _uncertainty(rows):
    """Descriptive paired intervals resampling whole issues, not vertical levels."""
    rows = [x for x in rows if x['n']]
    if len(rows) < 2:
        return None
    sample = np.random.default_rng(461).integers(0, len(rows), size=(2000, len(rows)))
    n = np.array([r['n'] for r in rows])
    weights = n[sample] / n[sample].sum(axis=1, keepdims=True)

    def rmse(k, name):
        mse = np.array([r[k]['rmse_' + name]**2 for r in rows])
        return np.sqrt((mse[sample] * weights).sum(axis=1))

    result = {}
    for ref in REFERENCES:
        paired = [dict(pairs=r['n'], events=r['events'], new=r['new'], interface=r[ref]) for r in rows]
        result[ref] = dict(
            rmse_new_minus_reference={c: np.percentile(rmse('new', c) - rmse(ref, c),
                                                       [2.5, 97.5]).tolist() for c in COMPONENTS},
            alerts=bootstrap(paired))
    return result


def _compare(data, dates, names, *, risk=None):
    lat, _, p, hour = data['coords'].T
    cycle, z = data['cycle'], data['z']
    lead = 3 * np.ceil(hour / 3)
    observed = np.isfinite(data['obs']).all(axis=1)
    scheduled = hour >= 3
    inside = (p >= gfs_match.LEVELS_PA[0]) & (p <= gfs_match.LEVELS_PA[-1])
    usable = {k: np.isfinite(data[k]).all(axis=1) for k in names}
    keep = observed & scheduled & inside & ~data['underground'] & np.logical_and.reduce(list(usable.values()))
    if risk is not None:
        keep.setflags(write=False)
        risk(data, dates, keep)
    upper = z > 25000
    months = np.array([t.month for t in dates])[cycle]

    def group(mask):
        common = mask & keep
        truth = data['obs'][common]
        result = dict(rows=int(mask.sum()), observed=int((mask & observed).sum()),
                      n=len(truth), issues=len(np.unique(cycle[common])),
                      events=int((np.hypot(*truth.T) >= 30.).sum()))
        for k in names:
            result[k] = _stats(truth, data[k][common])
        result['vs'] = {k: gate(result[k], result['new']) for k in REFERENCES}
        return result

    def panel(mask):
        leads = {str(h): group(mask & (lead == h)) for h in gfs_match.LEADS}
        passes = {k: [int(h) for h, r in leads.items() if r['vs'][k]['status'] == 'pass']
                  for k in REFERENCES}
        return dict(total=group(mask), upper=group(mask & upper), by_lead=leads, passes=passes)

    # Exclusive attrition counts, plus availability per arm before common intersection.
    pending = observed.copy()
    lost = {}
    for reason, valid in [('before_3h', scheduled), ('outside_gfs_pressure', inside),
                          ('below_gfs_surface', ~data['underground']), ('gfs_missing', usable['gfs'])]:
        lost[reason] = int((pending & ~valid).sum())
        pending &= valid
    lost['other_forecast_missing'] = int((pending & ~keep).sum())
    issues = {t.isoformat(): group(cycle == j) for j, t in enumerate(dates)}
    bounds = (2000, 5000, 10000, 15000, 20000, 25000)
    height_bin = np.searchsorted(bounds, z, side='left')
    heights = {str(end): group(np.isfinite(z) & (height_bin == i))
               for i, end in enumerate((*bounds, 'gt25'))}
    heights['unknown'] = group(~np.isfinite(z))
    return dict(
        **panel(np.ones(len(hour), dtype=bool)), by_issue=issues, by_height_m=heights,
        seasons={k: panel(np.isin(months, season)) for k, season in SEASONS.items()},
        upper_by_lead={str(h): group(upper & (lead == h)) for h in gfs_match.LEADS},
        exact_hpa={str(h): group(p == h * 100) for h in PRESSURE_HPA},
        arctic=group(lat >= 66.5), unknown_height=group(~np.isfinite(z)),
        excluded_observations=lost,
        available={k: int((observed & scheduled & inside & ok).sum()) for k, ok in usable.items()},
        bootstrap_95=_uncertainty(list(issues.values())))


def _csv(path, report, names):
    with path.open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        fields = ('rows', 'observed', 'issues', 'n', 'events')
        writer.writerow(['axis', 'slice', 'method', *fields, *METRICS, *EVENTS])

        def save(axis, key, row):
            for k in names:
                writer.writerow([axis, key, k, *(row[f] for f in fields),
                                 *(row[k][f] for f in (*METRICS, *EVENTS))])

        for name in ('total', 'upper', 'arctic', 'unknown_height'):
            save(name, 'all', report[name])
        for axis in ('by_issue', 'by_lead', 'upper_by_lead', 'exact_hpa', 'by_height_m'):
            for key, row in report[axis].items():
                save(axis, key, row)
        for season, sub in report['seasons'].items():
            save('season', season, sub['total'])
            save('season_upper', season, sub['upper'])
            for h, row in sub['by_lead'].items():
                save(season, h, row)


def score(root: Path, queries: dict, gfs: dict, *, risk=None):
    """Compare wind pairs at [lat°, lon°, Pa, h] with optional measured heights in m."""
    if not queries or queries.keys() != gfs.keys():
        raise ValueError('Expected identical nonempty IGRA and GFS cycle sets')
    for issue in (*queries, *gfs):
        if (not isinstance(issue, datetime) or issue.utcoffset() != timedelta(0)
                or issue.hour % 6 or issue.minute or issue.second or issue.microsecond):
            raise ValueError('Expected UTC synoptic issue times')
    dest, table = root/'wind.json', root/'wind.csv'
    if any(p.exists() or p.is_symlink() for p in (dest, table)):
        raise FileExistsError('Existing wind scores')
    dates = sorted(queries)
    names = sorted(queries[dates[0]][2])
    reserved = {'coords', 'obs', 'z', 'underground', 'cycle', 'gfs',
                'rows', 'observed', 'n', 'issues', 'events', 'vs'}
    # The named experiments have fixed inventories with no cold-start run.
    complete = ({'new', 'base', 'cold', 'noaa'}.issubset(names)
                or set(names) in (set(FLOW_METHODS), set(STRATA_METHODS), set(EXCHANGE_METHODS),
                                  set(HIGH_METHODS), set(STABLE_METHODS)))
    if (not complete or reserved.intersection(names)
            or not all(re.fullmatch('[A-Za-z][A-Za-z0-9_-]*', k) for k in names)):
        raise ValueError('Unexpected forecast keys')
    import eccodes as ec
    ec.codes_grib_multi_support_on()
    try:
        data, sources = _sample(ec, dates, queries, gfs, names)
    finally:
        ec.codes_grib_multi_support_off()
    names.append('gfs')
    report = _compare(data, dates, names, risk=risk)
    report.update(
        sources=sources, units='m s-1', mask='finite observed U,V and every forecast, GFS terrain supported',
        seasons_by='UTC issue month', upper_basis='observed geopotential height strictly >25000 m',
        arctic_basis='latitude >= 66.5 N', lead_basis='(h-3,h] intersect [3,72] hours, no analysis',
        events_basis='speed >=30 m/s, FAR and POD fractions, gate 5 pp FAR reduction without fewer hits',
        interval='paired UTC issue bootstrap, 2000 draws, seed 461, descriptive only',
        scientific_acceptance=False)
    _csv(table, report, names)
    report['csv_sha256'] = sha256(table)
    atomic_json(dest, report)
    return report
