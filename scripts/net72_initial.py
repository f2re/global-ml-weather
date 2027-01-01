"""NET72 offline t0 diagnostics. Older levels measure asynchronous mismatch only."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from global_weather.grid import build_grid
from global_weather.joint_forecast_physics import G0
from global_weather.joint_observation_data import admitted_profiles
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.profile_physics import parse_policy
from global_weather.providers import igra
from global_weather.vertical import PRESSURE_HPA, PROFILE_UNITS, PROFILE_VARIABLES
from scripts import season72_verify as sv
from scripts.alert_metrics import SEASONS
from scripts.aviation_archive import FORMAT, HOUR, _blocks
from scripts.energy_issuance import PRESSURE, stamp
from scripts.meteo_verify import collocate, sample
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified

PLAN = sv.PLAN.with_name('net72.json')
METHODS = ('base', 'dense', 'wide', 'new', 'cold', 'noaa')
UNITS = dict(zip(PROFILE_VARIABLES[:5], PROFILE_UNITS[:5], strict=True), height='m', wind_speed='m s-1')


def validate(cfg, dates, seal, holdout, grid, *, panel=sv.PLAN):
    sites = set(read_json(panel)['holdout'])
    if (not dates or any(t.year != 2026 or t.hour % 6 or t.minute or t.second or t.microsecond
                         for t in dates) or any(b-a <= 84*HOUR for a, b in zip(dates, dates[1:]))
            or set(seal['cases']) != {stamp(t, 'both') for t in dates}
            or seal['grid'] != grid.fingerprint or seal['plan'] != sha256(PLAN)
            or seal['test_read'] is not False):
        raise ValueError('Invalid issuance or calendar')
    if (holdout['plan'] != sha256(panel) or holdout['format']['sha256'] != FORMAT
            or not holdout['sources'] or set(holdout['sources']) & set(holdout['absent'])
            or set(holdout['sources']) | set(holdout['absent']) != sites
            or sites != set(cfg['holdout']) or sites.intersection(cfg['new_sites'])):
        raise ValueError('Unexpected IGRA cohort')
    for case in seal['cases'].values():
        if (not set(METHODS).issubset(case['files']) or not isinstance(case['input_sites'], list)
                or sites.intersection(case['input_sites'])
                or any(sites.intersection(v.get('sites', [])) for v in case.get('stats', {}).values())):
            raise ValueError('Missing analysis or holdout leakage')


def stage(folder, holdout, dates, work):
    verified(local_path(folder, 'format.txt'), FORMAT)
    unknown_launches = Counter()
    for t in dates:
        (work/stamp(t, 'both')).mkdir()
    for site, entry in holdout['sources'].items():
        path = verified(local_path(folder, site+'.zip'), entry['sha256'])
        if (entry['url'] != igra.BASE+'data/data-y2d/'+site+'-data-beg2026.txt.zip'
                or path.stat().st_size != entry['bytes']):
            raise ValueError('Unexpected holdout archive')
        with igra._stream(path) as stream:
            for year, block in _blocks(stream, site):
                if year != 2026:
                    continue
                profile, _ = igra._header(block.split(b'\n', 1)[0].decode('ascii'))
                if not profile['launch_time']:
                    unknown_launches[site] += 1
                    continue
                launch = utc(profile['launch_time'])
                for t in dates:
                    # The provider reader bounds elapsed time by 24 h.
                    if t-33*HOUR < launch <= t:
                        with (work/stamp(t, 'both')/(site+'.txt')).open('ab') as dest:
                            dest.write(block)
        verified(path, entry['sha256'])
    return dict(unknown_launches)


def recent(records, t, report):
    """A single sounding. Never use forecast pressure to decide target admission."""
    window = [r for r in records if r['valid'] and t-9*HOUR < utc(r['observed_at']) <= t]
    # Pinned IGRA specification LVLTYP2=1 denotes surface.
    surface = {r['pressure_pa'] for r in records if r['valid'] and r['provider_qc']['LVLTYP2'] == '1'
               and utc(r['observed_at']) <= t}
    if len(surface) > 1:
        report['conflicting_surface_pressure'] += len(window)
        return []
    rows = []
    for r in window:
        if r['time_basis'] not in ('launch_plus_elapsed_seconds', 'reported_level_time'):
            report['no_level_time'] += 1
        elif surface and r['pressure_pa'] > next(iter(surface)):
            report['below_observed_surface'] += 1
        elif r['variable'] == 'specific_humidity' and r['pressure_pa'] < 30000:
            report['humidity_above_300hpa'] += 1
        else:
            report['with_surface' if surface else 'unknown_surface'] += 1
            rows.append(dict({k: r[k] for k in sv.COLUMNS}, surface_known=bool(surface)))
    return rows


def read_levels(folder, t, holdout, policy):
    rows, counts = [], Counter()
    for site, entry in holdout['sources'].items():
        path = folder/(site+'.txt')
        if not path.exists():
            continue
        for profile in igra.iter_profiles(path, years=(2026,), expected_station=site, report=counts):
            try:
                records = igra.normalized_records(profile, acquired_at=entry['acquired_at'],
                                                  archive_sha256=entry['sha256'], format_sha256=FORMAT)
            except ValueError as exc:
                counts['excluded: '+str(exc)[:90]] += 1
                continue
            rows.extend(recent(records, t, counts))
            if len(rows) > 500000:
                raise MemoryError('Initial comparison exceeds one-cycle observation budget')
    qc = {}
    kept = admitted_profiles(rows, len(rows), policy=policy, report=qc) if rows else []
    qc.pop('examples', None)
    return kept, dict(raw=len(rows), admitted=len(kept), counts=dict(counts), qc=qc)


def match(grid, t, fields, rows):
    if not rows:
        return np.empty((0, 6)), np.empty((0, 1+len(METHODS), 5)), []
    if any(not t-9*HOUR < utc(r['observed_at']) <= t for r in rows):
        raise ValueError('Observation outside the pre-issue interval')
    # Use actual level time for uniqueness. Only space and pressure come from a
    # measurement when querying the fixed analysis. No later frames are passed.
    coords, truth, pos, unique = collocate(rows, t-9*HOUR)
    query = [dict(observed_at=t, **{k: r[k] for k in ('latitude', 'longitude', 'pressure_pa',
                                                      'variable', 'units')}) for r in unique]
    age = np.empty(len(truth))
    known = np.empty(len(truth), bool)
    age[pos[0]] = [(t-utc(r['observed_at'])).total_seconds()/3600 for r in unique]
    known[pos[0]] = [r['surface_known'] for r in unique]
    values = [truth]
    for method in METHODS:
        x = np.full_like(truth, np.nan)
        x[pos] = sample(grid, t, {method: fields[method][:1]}, query)[method]
        values.append(x)
    return np.column_stack((coords[:, :3], age, known, truth[:, 4]/G0)), np.stack(values, axis=1), unique


def scores(data):
    """One common mask per variable. Both wind components must be available."""
    values = data.copy()
    values[~np.isfinite(values[:, :, 2:4]).all(2), 2:4] = np.nan
    channels = [*values.transpose(2, 0, 1), values[:, :, 4]/G0, np.hypot(values[:, :, 2], values[:, :, 3])]
    result = {}
    for key, x in zip(UNITS, channels, strict=True):
        valid = np.isfinite(x)
        supported = valid[:, :1] & valid[:, 1:]
        common = x[valid.all(1)]
        delta = common[:, 1:] - common[:, :1]
        row = dict(observed=int(valid[:, 0].sum()), n=len(delta),
                   available=dict(zip(METHODS, supported.sum(0).tolist(), strict=True)))
        for name, transform in [('rmse', np.square), ('mae', np.abs), ('bias', np.asarray)]:
            means = transform(delta).mean(0) if len(delta) else None
            if means is not None and name == 'rmse':
                means = np.sqrt(means)
            row[name] = dict(zip(METHODS, means.tolist(), strict=True)) if len(delta) else dict.fromkeys(METHODS)
        result[key] = row
    return result


def intervals(by_issue):
    """Descriptive paired intervals. Resample whole releases, retaining pair weights."""
    rng = np.random.default_rng(461)
    result = {}
    for key in UNITS:
        rows = [block[key] for block in by_issue.values() if block[key]['n']]
        if len(rows) < 2:
            result[key] = None
            continue
        sample = rng.integers(0, len(rows), size=(2000, len(rows)))
        n = np.array([row['n'] for row in rows])[sample]
        rmse = {}
        for method in METHODS:
            mse = np.array([row['rmse'][method]**2 for row in rows])[sample]
            rmse[method] = np.sqrt((n*mse).sum(axis=1)/n.sum(axis=1))
        result[key] = {a+'_minus_'+b: np.percentile(rmse[a]-rmse[b], [2.5, 97.5]).tolist()
                       for a, b in [('dense', 'base'), ('wide', 'dense'), ('new', 'wide'),
                                    ('new', 'base'), ('new', 'noaa')]}
    return result


def summarize(coords, data, cycles, dates):
    lat, _, p, age, known, height = coords.T
    months = np.array([t.month for t in dates])[cycles]
    nearest = np.searchsorted(-np.sqrt(PRESSURE[1:].astype(float)*PRESSURE[:-1]), -p)
    return dict(
        total=scores(data), exact_t0=scores(data[age == 0]), with_surface=scores(data[known == 1]),
        exact_with_surface=scores(data[(age == 0) & (known == 1)]),
        within_30min_with_surface=scores(data[(age <= .5) & (known == 1)]),
        by_age_with_surface={f'{h}-{h+3}': scores(data[(age >= h) & (age < h+3) & (known == 1)])
                             for h in (0, 3, 6)},
        above_25km=scores(data[height > 25000]), arctic=scores(data[lat >= 66.5]),
        by_age={f'{h}-{h+3}': scores(data[(age >= h) & (age < h+3)]) for h in (0, 3, 6)},
        by_issue={stamp(t, 'both'): scores(data[cycles == j]) for j, t in enumerate(dates)},
        seasons={s: scores(data[np.isin(months, m)]) for s, m in SEASONS.items()},
        exact_hpa={str(h): scores(data[p == h*100]) for h in PRESSURE_HPA},
        nearest_hpa={str(h): scores(data[nearest == j]) for j, h in enumerate(PRESSURE_HPA)})


def write_csv(path, tables):
    with path.open('x', newline='') as stream:
        w = csv.writer(stream, lineterminator='\n')
        w.writerow(['axis', 'slice', 'variable', 'unit', 'observed', 'pairs', 'method', 'available',
                    'rmse', 'mae', 'bias'])
        for axis, panel in tables.items():
            if 'temperature' in panel:
                panel = {'all': panel}
            for key, block in panel.items():
                for channel, row in block.items():
                    for method in METHODS:
                        w.writerow([axis, key, channel, UNITS[channel], row['observed'], row['n'], method,
                                    *(row[k][method] for k in ('available', 'rmse', 'mae', 'bias'))])


def cohort(root, old, cfg, dates, seal, grid, external=None):
    panel = sv.PLAN
    out = root
    if external is not None:
        from scripts.net72_external import PANEL, validate_sites
        sites = validate_sites(root)
        cached = pinned(root/'cache/manifest.json', seal['cache'])
        for w in cached['windows']:
            if set(sites).intersection(w['input_sites']+w['target_sites']):
                raise ValueError('Development site entered geographic holdout')
        panel = PANEL
        old = out = root/'external'
        cfg = dict(cfg, holdout=sites, holdout_sha=external)
    holds = pinned(old/'holdout/index.json', cfg['holdout_sha'])
    validate(cfg, dates, seal, holds, grid, panel=panel)
    return cfg, holds, old, out


def verify(root, old, train, issued, external=None):
    cfg = read_json(PLAN)
    dates = list(map(utc, cfg['issues']))
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    cfg, holds, old, dest = cohort(root, old, cfg, dates, seal, grid, external)
    assess(root/'issued', old, train, dest, issued, cfg, dates, seal, holds, grid, sv._fields)


def assess(source, old, train, dest, issued, cfg, dates, seal, holds, grid, read_fields):
    """Same sampling and pressure/time masks for the forecast and synoptic analyses."""
    config = read_json(sv.POLICY_PLAN)['config_sha256']
    policy = parse_policy(pinned(train/'direct.json', config)['physical_policy'])
    out = dest/'analysis'
    out.mkdir(exist_ok=False)
    coverage, blocks = {}, []
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        unknown_launches = stage(old/'holdout', holds, dates, work)
        for i, t in enumerate(dates):
            key = stamp(t, 'both')
            fields = read_fields(source/key, seal['cases'][key], grid, METHODS)
            rows, meta = read_levels(work/key, t, holds, policy)
            coords, values, unique = match(grid, t, fields, rows)
            coverage[key] = dict(meta, unique=len(unique), sites=sorted({r['station_id'] for r in unique}),
                                 launches=len({r['profile_id'] for r in unique}))
            blocks.append((coords, values, np.full(len(coords), i, int)))
            del fields, rows, unique
            print(key, coverage[key]['launches'], len(coords), sv._memory(), flush=True)
    verified(source/'issued.json', issued)
    verified(old/'holdout/index.json', cfg['holdout_sha'])
    tables = summarize(*(np.concatenate(v) for v in zip(*blocks, strict=True)), dates)
    write_csv(out/'analysis.csv', tables)
    atomic_json(out/'summary.json', dict(
        issued=issued, policy=config, plan=seal['plan'], holdout=cfg['holdout_sha'], coverage=coverage,
        archive_launches_without_release_time=unknown_launches,
        pooled_rmse_difference_95=intervals(tables['by_issue']),
        interval='Descriptive bootstrap over supported issues. 2000 paired draws, seed 461.',
        units=UNITS, csv_sha256=sha256(out/'analysis.csv'), max_rss_kib=sv._memory(),
        time='Hours before analysis [0,3), [3,6), [6,9). Only exact_t0 is synchronous.',
        support='Measured pressure, exact or nearest log-pressure bins. U and V paired. Model masks per method.',
        limitations=['Retrospective comparison at launch coordinates, no drift correction.',
                     'Launches without known release time excluded. No assumed level times.',
                     'No target pressure inferred. with_surface requires an observed IGRA surface pressure.',
                     'Older observations mix atmospheric evolution with analysis error.'],
        scientific_acceptance=False, **tables))
    print('Analysis', sha256(out/'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'old', 'train'):
        parser.add_argument(name, type=Path)
    parser.add_argument('issued')
    parser.add_argument('--external')
    verify(**vars(parser.parse_args()))
