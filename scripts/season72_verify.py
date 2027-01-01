"""Offline SEASON72 verification of already issued fields, one cycle in memory."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import resource
from tempfile import TemporaryDirectory

import numpy as np

from global_weather.grid import build_grid
from global_weather.joint_forecast_physics import G0
from global_weather.joint_observation_data import admitted_profiles
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.profile_physics import parse_policy
from global_weather.providers import igra
from scripts import season72_score as wind
from scripts.aviation_archive import FORMAT, HOUR, _blocks
from scripts.energy_issuance import PRESSURE, stamp
from scripts.meteo_profile_metrics import ProfileMetrics
from scripts.meteo_verify import collocate, sample
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_extremes import PLAN as POLICY_PLAN
from scripts.score_wind_extremes import verified
from scripts.season72_fetch import PLAN, calendar

METHODS = ('base', 'new', 'cold', 'noaa', 'ablation', 'stations', 'sondes')
COLUMNS = ('provider', 'profile_id', 'provider_message_id', 'observation_id', 'station_id',
           'latitude', 'longitude', 'pressure_pa', 'observed_at', 'variable', 'units', 'value')


def _memory():
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # Linux compute node
    if rss_kib > 10*1024**2:
        raise MemoryError('Verification exceeded 10 GiB RSS')
    return rss_kib


def _validate(plan, seal, grid, holdout, gfs, dates):
    keys = {stamp(t, 'both') for t in dates}
    sites = set(plan['holdout'])
    if (seal['test_read'] is not False or seal['plan'] != sha256(PLAN)
            or seal['grid'] != grid.fingerprint or keys != set(seal['cases']) or keys != set(gfs)):
        raise ValueError('Unexpected issuance, calendar, grid or GFS inventory')
    if (holdout['plan'] != seal['plan'] or holdout['format']['sha256'] != FORMAT
            or not holdout['sources'] or sites & set(plan['training_extra'])
            or set(holdout['sources']) & set(holdout['absent'])
            or set(holdout['sources']) | set(holdout['absent']) != sites):
        raise ValueError('Unexpected holdout inventory')
    for case in seal['cases'].values():
        if set(case['files']) != set(METHODS) or not isinstance(case['input_sites'], list):
            raise ValueError('Incomplete model comparison')
        if sites.intersection(case['input_sites']):
            raise ValueError('Holdout station used as input')


def _stage(source, meta, dates, work):
    """Extract only complete soundings overlapping a cycle, preserving original sequence."""
    verified(local_path(source, 'format.txt'), FORMAT)
    for t in dates:
        (work/stamp(t, 'both')).mkdir()
    for site, entry in meta['sources'].items():
        path = verified(local_path(source, site+'.zip'), entry['sha256'])
        if (path.stat().st_size != entry['bytes']
                or entry['url'] != igra.BASE+'data/data-y2d/'+site+'-data-beg2026.txt.zip'):
            raise ValueError('Unexpected IGRA source')
        with ExitStack() as stack, igra._stream(path) as stream:
            outputs = {t: stack.enter_context((work/stamp(t, 'both')/(site+'.txt')).open('xb'))
                       for t in dates}
            for year, block in _blocks(stream, site):
                if year != 2026:
                    continue
                profile, _ = igra._header(block.split(b'\n', 1)[0].decode('ascii'))
                time = profile['launch_time'] or profile['nominal_time']
                if time:
                    start = utc(time)
                    for t in dates:
                        if t - 12*HOUR <= start <= t + 72*HOUR:
                            outputs[t].write(block)
        verified(path, entry['sha256'])


def _read(folder, t, meta, policy, *, target_filter=None):
    rows, per_site = [], {}
    for site, entry in meta['sources'].items():
        report = Counter()
        for profile in igra.iter_profiles(folder/(site+'.txt'), years=(2026,),
                                          report=report, expected_station=site):
            try:
                records = igra.normalized_records(profile, acquired_at=entry['acquired_at'],
                                                  archive_sha256=entry['sha256'], format_sha256=FORMAT)
            except ValueError as exc:
                report['excluded: '+str(exc)[:90]] += 1
                continue
            for row in records:
                if row['valid'] and t < utc(row['observed_at']) <= t + 72*HOUR:
                    if len(rows) >= 500000:
                        raise MemoryError('Too many scalars for the one-cycle verification budget')
                    item = {k: row[k] for k in COLUMNS}
                    if target_filter is not None:
                        item['time_basis'] = row['time_basis']
                    rows.append(item)
                    report['scalars'] += 1
        per_site[site] = dict(report)
        _memory()
    exclusions = {}
    if target_filter is not None:
        rows, exclusions = target_filter(folder, meta, rows)
    qc = {}
    kept = admitted_profiles(rows, len(rows), policy=policy, report=qc) if rows else []
    qc.pop('examples', None)
    if kept:
        coords, truth, pos, unique = collocate(kept, t)
    else:
        coords, truth, pos, unique = np.empty((0, 4)), np.empty((0, 5)), None, []
    coverage = dict(raw=len(rows), admitted=len(kept), unique=len(unique), by_site=per_site,
                    sites=sorted({r['station_id'] for r in unique}),
                    launches=len({r['profile_id'] for r in unique}), qc=qc)
    coverage.update(exclusions)
    return coords, truth, pos, unique, coverage


def _fields(folder, case, grid, methods=METHODS):
    fields = {}
    for k in methods:
        path = verified(local_path(folder, k+'.npy'), case['files'][k])
        x = np.load(path, allow_pickle=False, mmap_mode='c')
        if x.shape != (25, grid.n_cells, 37, 6) or x.dtype.kind != 'f' or np.isinf(x).any():
            raise ValueError('Invalid field shape, type or value')
        fields[k] = x
    return fields


def _one(t, folder, grid, fields, policy, meta, reports, gfs, *, target_filter=None, risk=None):
    coords, truth, pos, unique, coverage = _read(folder, t, meta, policy, target_filter=target_filter)
    # Each forecast has its own model mask. ProfileMetrics intersects the resulting
    # supported observation locations. No other method supplies a missing value.
    pred = {}
    for k, x in fields.items():
        pred[k] = np.full_like(truth, np.nan)
        if unique:
            pred[k][pos] = sample(grid, t, {k: x}, unique)[k]
        _memory()
    mask = np.isfinite(truth)
    season = next(k for k, months in wind.SEASONS.items() if t.month in months)
    for name in ('profiles', 'profiles_'+season):
        reports[name].add(coords, truth, mask, pred)
    reports['profiles_all_levels'].add(coords, truth, mask, {k: v for k, v in pred.items() if k != 'noaa'})
    supported = mask[:, 2:4].all(1)
    pairs = (coords[supported], truth[supported, 2:4], {k: x[supported, 2:4] for k, x in pred.items()},
             truth[supported, 4] / G0)
    metrics = wind.score(folder, {t: pairs}, {t: gfs}, risk=risk)
    coverage.update(wind_observed=int(supported.sum()), wind_common=metrics['total']['n'])
    return metrics, coverage


def _pool(rows, methods=METHODS):
    """Rebuild pair-weighted estimates, never average the per-issue RMSE or FAR."""
    result = {k: sum(row[k] for row in rows) for k in ('rows', 'observed', 'issues', 'n', 'events')}
    n = result['n']
    for method in (*methods, 'gfs'):
        out = {k: sum(row[method][k] for row in rows) for k in ('alerts', 'hits', 'false', 'misses')}
        out['far'] = out['false']/out['alerts'] if out['alerts'] else None
        out['pod'] = out['hits']/result['events'] if result['events'] else None
        for metric in wind.METRICS:
            power = 2 if metric.startswith('rmse_') else 1
            total = sum(r['n'] * r[method][metric]**power for r in rows if r['n'])
            out[metric] = (total/n)**(1/power) if n else None
        result[method] = out
    result['vs'] = {k: wind.gate(result[k], result['new']) for k in wind.REFERENCES}
    return result


def _join(output, blocks, methods=METHODS):
    first = next(iter(blocks.values()))

    def panel(selected):
        leads = {h: _pool([r['by_lead'][h] for r in selected], methods) for h in first['by_lead']}
        return dict(total=_pool([r['total'] for r in selected], methods),
                    upper=_pool([r['upper'] for r in selected], methods), by_lead=leads,
                    passes={k: [int(h) for h, r in leads.items() if r['vs'][k]['status'] == 'pass']
                            for k in wind.REFERENCES})

    report = panel(list(blocks.values()))
    for k in ('mask', 'units', 'seasons_by', 'upper_basis', 'arctic_basis', 'lead_basis',
              'events_basis', 'interval', 'scientific_acceptance'):
        report[k] = first[k]
    report['seasons'] = {k: panel([r for t, r in blocks.items() if t.month in months])
                         for k, months in wind.SEASONS.items()}
    for k in ('by_issue', 'sources'):
        report[k] = {t.isoformat(): r[k][t.isoformat()] for t, r in blocks.items()}
    for k in ('upper_by_lead', 'exact_hpa', 'by_height_m'):
        report[k] = {h: _pool([r[k][h] for r in blocks.values()], methods) for h in first[k]}
    for k in ('arctic', 'unknown_height'):
        report[k] = _pool([r[k] for r in blocks.values()], methods)
    for k in ('available', 'excluded_observations'):
        report[k] = {key: sum(r[k][key] for r in blocks.values()) for key in first[k]}
    report['bootstrap_95'] = wind._uncertainty(list(report['by_issue'].values()))
    wind._csv(output/'wind.csv', report, [*methods, 'gfs'])
    report['csv_sha256'] = sha256(output/'wind.csv')
    atomic_json(output/'wind.json', report)


def verify(root, issued_sha, holdout_sha, gfs_index_sha, train, output):
    plan = read_json(PLAN)
    dates = calendar(plan)
    grid = build_grid(4)
    issued = root/'issued'
    receipt = pinned(issued/'issued.json', issued_sha)
    holdout = pinned(root/'holdout/index.json', holdout_sha)
    gfs = pinned(root/'gfs/index.json', gfs_index_sha)
    _validate(plan, receipt, grid, holdout, gfs, dates)
    config = read_json(POLICY_PLAN)['config_sha256']
    policy = parse_policy(pinned(train/'direct.json', config)['physical_policy'])
    output.mkdir(exist_ok=False)
    names = ['profiles', 'profiles_all_levels', *('profiles_'+s for s in wind.SEASONS)]
    reports = {k: ProfileMetrics(PRESSURE) for k in names}
    blocks, coverage = {}, {}
    with TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        _stage(root/'holdout', holdout, dates, work)
        for t in dates:
            key = stamp(t, 'both')
            reference = local_path(root/'gfs', gfs[key]['path']), gfs[key]['sha256']
            fields = _fields(issued/key, receipt['cases'][key], grid)
            blocks[t], coverage[key] = _one(t, work/key, grid, fields, policy, holdout, reports, reference)
            del fields
            rss_kib = _memory()
            print(key, coverage[key]['unique'], coverage[key]['wind_common'], rss_kib, flush=True)
    _join(output, blocks)
    for k, metrics in reports.items():
        atomic_json(output/(k+'.json'), metrics.summary())
    verified(issued/'issued.json', issued_sha)
    verified(root/'holdout/index.json', holdout_sha)
    verified(root/'gfs/index.json', gfs_index_sha)
    files = {p.name: sha256(p) for p in sorted(output.iterdir())}
    atomic_json(output/'summary.json', dict(plan=receipt['plan'], issued=issued_sha, policy=config,
                holdout=holdout_sha, gfs=gfs_index_sha, absent=holdout['absent'], coverage=coverage,
                files=files, max_rss_kib=_memory(), scientific_acceptance=False,
                limitations='Retrospective. Header locations only. No drift correction or observed omega.'))
    print('Verified', sha256(output/'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'issued_sha', 'holdout_sha', 'gfs_index_sha', 'train', 'output'):
        parser.add_argument(arg, type=Path if arg in ('root', 'train', 'output') else str)
    verify(**vars(parser.parse_args()))
