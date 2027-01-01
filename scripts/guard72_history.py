"""GUARD72. Assemble frozen analyses and measured U/V pairs from local archives."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256 as hash_bytes
from multiprocessing import get_context
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from global_weather.joint_observation_data import admitted_profiles
from global_weather.joint_observation_inference import validate_history
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_arrays, read_json, sha256, write_arrays
from global_weather.profile_physics import _collocation
from scripts.anomaly_train import calendar_check
from scripts.aviation_archive import FORMAT, HOUR
from scripts.aviation_archive_station import decode_year
from scripts.energy_issuance import checked_load
from scripts.guard72_plan import PLAN, times
from scripts.net72_calendar import PLAN as NET
from scripts.net72_decode import classify, extract
from scripts.net72_fetch import roster
from scripts.net72_inputs import CALENDAR, check_context, extra, unique
from scripts.net72_pressure import _days, extract as extract_pressure, filter_targets
from scripts.net72_train import SHARED
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_history import STATIONS, SURFACE
from scripts.season72_prepare import analysis

HISTORY = '6e6a8b95c99cbd4df8b291926f82b0b3b604f2463ebc7d398802da9a7b77e057'
WORKERS = 6
_STATE = None


def calendar(dates, previous):
    if (len(dates) != 108 or any(not 2005 <= t.year <= 2022 for t in dates)
            or any(b-a <= 84*HOUR for a, b in zip(dates, dates[1:]))
            or any(abs(t-u) <= 84*HOUR for t in dates for u in previous)):
        raise ValueError('Missing, repeated or overlapping GUARD72 issue')
    for t in dates:
        calendar_check(t, 'train', historical=True)
    return [t.isoformat() for t in dates]


def site_archive(job):
    work, net, dates, site, meta = job
    src = local_path(net, 'history/'+site+'.zip')
    if src.stat().st_size != meta['bytes']:
        raise ValueError('Changed IGRA archive size')
    # NET72 extract writes beside its input. Stage just one ZIP per worker on
    # tmpfs so no new files or links touch the source archive.
    with TemporaryDirectory(dir=work) as directory:
        stage = Path(directory)
        (stage/'history').mkdir()
        (stage/'pack-history').mkdir()
        shutil.copyfile(src, stage/'history'/src.name)
        packed = extract(stage, 'history', dates, site, meta)
        (stage/'pack-history'/site).rename(work/'pack-history'/site)
    _, ps, audit = extract_pressure((site, src, meta['sha256'], _days(dates)))
    return site, packed, ps, audit


def surface_window(x, mask, ready, hour):
    if not 11 <= hour < len(x):
        raise ValueError('Cannot span calendar years')
    window = np.s_[hour-11:hour+1, :, :6]
    valid = mask[window] & (ready[window] > 0) & (ready[window] <= hour*3600)
    if not valid.any() or not np.isfinite(x[window][valid]).all():
        raise ValueError('Invalid or absent historical GHCNh inputs')
    return np.where(valid, x[window], 0.), valid


def archives(work, net, dates, identity, sources, stations, inventory):
    work.mkdir(exist_ok=False)
    (work/'pack-history').mkdir()
    ps, sites, pressure_qc = {}, {}, {}
    jobs = ((work, net, dates, site, meta) for site, meta in sorted(sources.items()))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for site, packed, values, audit in pool.map(site_archive, jobs):
            if ps.keys() & values.keys():
                raise ValueError('IGRA message ID collision across stations')
            ps.update(values)
            sites[site], pressure_qc[site] = packed, audit
            print('IGRA', len(sites), site, packed['counts'], flush=True)
    if not any(ps.values()):
        raise ValueError('Missing measured IGRA surface pressure')
    atomic_json(work/'pressure.json', ps)
    inventory = pinned(inventory/'surface.json', SURFACE)['surface']
    surface, qc = {}, {}
    for year in sorted({t.year for t in dates}):
        start = utc(f'{year}-01-01T00:00:00Z')
        x, mask, ready, qc[str(year)] = decode_year(stations, inventory, year, workers=WORKERS)
        for t in dates:
            if t.year == year:
                values, valid = surface_window(x, mask, ready, (t-start)//HOUR)
                path = work/'surface'/t.strftime('%Y%m%dT%H.npz')
                write_arrays(path, values=values, mask=valid)
                surface[path.name] = sha256(path)
        del x, mask, ready
        print('GHCNh', year, len(surface), flush=True)
    path = work/'archives.json'
    atomic_json(path, dict(identity=identity, sites=sites, pressure=sha256(work/'pressure.json'),
                           pressure_qc=pressure_qc, surface=surface, surface_qc=qc,
                           assumed_latency_minutes=dict(IGRA=120, GHCNh=60), actual_available_at=None))
    seal = sha256(path)
    print('Archives', seal, flush=True)
    return seal


def paired_labels(rows, ps, issue, limit=2000, *, extra_lower=0):
    """Select complete U/V pairs by metadata alone, without using wind speed."""
    winds = [r for r in rows if r['variable'] in ('u', 'v')
             and issue+3*HOUR <= utc(r['observed_at']) <= issue+72*HOUR]
    eligible, audit = filter_targets(winds, ps)
    groups = defaultdict(lambda: defaultdict(list))
    for row in eligible:
        key = _collocation(row)
        if key is not None:
            groups[key][row['variable']].append(row)
    pairs = [(g['u'][0], g['v'][0]) for g in groups.values() if len(g['u']) == len(g['v']) == 1]
    if not pairs:
        raise ValueError('No unique measured wind pairs above terrain')
    # The key includes provider, launch, UTC time, pressure and coordinates.
    pairs.sort(key=lambda pair: hash_bytes(repr(_collocation(pair[0])).encode()).digest())
    selected = pairs[:limit]
    if extra_lower:
        if type(extra_lower) is not int or extra_lower < 0:
            raise ValueError('Invalid low-level expansion')
        selected += [pair for pair in pairs[limit:] if pair[0]['pressure_pa'] > 70000][:extra_lower]
    labels = [r for pair in selected for r in pair]
    return dict(rows=labels, target_surface_pa=[ps[r['provider_message_id']] for r in labels]), audit, len(pairs)


def initialize(state):
    global _STATE
    _STATE = state


@torch.no_grad()
def prepare_one(t):
    work, cfg, model, data, climate, pack, ps, extra_lower = _STATE
    rows = extra(work, 'history', pack['sites'], t)
    unique(rows, set(cfg['holdout']))
    groups = {'inputs': [], 'targets': []}
    for r in rows:
        groups[classify(t, r, True)].append(r)
    inputs = admitted_profiles(groups['inputs'], cfg['max_inputs'], policy=model.physical_policy)
    key = t.strftime('%Y%m%dT%H.npz')
    arrays = read_arrays(verified(work/'surface'/key, pack['surface'][key]))
    x, mask = arrays['values'], arrays['mask']
    validate_history(x, mask, inputs, t)
    a, updates = analysis(model, data, climate, t, x, mask, inputs)
    b, qc, pairs = paired_labels(groups['targets'], ps, t, extra_lower=extra_lower.get(t.isoformat(), 0))
    path = work/'samples'/t.strftime('%Y%m%dT%H.pt')
    targets = work/'labels'/path.name
    with path.open('xb') as f:
        torch.save(a, f)
    with targets.open('xb') as f:
        torch.save(b, f)
    timing = {}
    if pack['identity'].get('short'):
        timing['h3_pair_time_basis'] = dict(Counter(
            r['time_basis'] for r in b['rows'] if r['variable'] == 'u' and utc(r['observed_at']) == t+3*HOUR))
    return dict(issue=t.isoformat(), file=path.name, digest=sha256(path), inputs=len(inputs),
                labels=sha256(targets),
                stations=int(mask.any(axis=(0, 2)).sum()), input_sites=sorted({r['station_id'] for r in inputs}),
                target_sites=sorted({r['station_id'] for r in b['rows']}), targets=len(b['rows']),
                ps_qc=qc, eligible_pairs=pairs, assimilation=updates, innovations=a['counts'], **timing)


def run(work, net, old, train, wp, add, axis, inventory, stage, seal):
    return _prepare(work, net, old, train, wp, add, axis, inventory, stage, seal,
                    dates=list(times()), check_dates=calendar, tags={})


def _prepare(work, net, old, train, wp, add, axis, inventory, stage, seal, *, dates, check_dates, tags,
             extra_lower=None):
    if extra_lower and not extra_lower.keys() <= set(tags['splits']['train']):
        raise ValueError('Expansion outside training dates')
    if (stage == 'samples') != bool(seal):
        raise ValueError('Supply --seal exactly when continuing after archives')
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise ValueError('Use CPU-only workers for frozen archive preparation')
    cfg = read_json(NET)
    cal = pinned(net/'calendar.json', CALENDAR)
    issues = check_dates(dates, list(map(utc, cal['dates'])))
    history = pinned(net/'history/index.json', HISTORY)
    sites, excluded = roster(cfg, [])
    sources = history['sources']
    stations = pinned(axis/'dataset.json', STATIONS)['stations']
    if (cal['plan'] != sha256(NET) or history['plan'] != sha256(NET)
            or history['format']['sha256'] != FORMAT or history['excluded'] != excluded
            or len(sources) != 101 or set(sources)-set(sites)
            or set(cfg['holdout']).intersection([*sources, *(s['id'] for s in stations)])):
        raise ValueError('Changed development roster or held-out station')
    verified(net/'cache/shared.pt', SHARED)
    identity = dict(plan=sha256(PLAN), net=sha256(NET), calendar=CALENDAR, issues=issues,
                    history=HISTORY, axis=STATIONS, inventory=SURFACE, shared=SHARED, **tags)
    if stage != 'samples':
        seal = archives(work, net, dates, identity, sources, stations, inventory)
        if stage == 'archives':
            return
    pack = pinned(work/'archives.json', seal)
    if (pack['identity'] != identity or pack['sites'].keys() != sources.keys()
            or any(r['source'] != sources[s]['sha256'] for s, r in pack['sites'].items())
            or set(pack['surface']) != {t.strftime('%Y%m%dT%H.npz') for t in dates}):
        raise ValueError('Unexpected GUARD72 archive or dates')
    ps = pinned(work/'pressure.json', pack['pressure'])
    ctx = checked_load(train, wp, add)
    context = check_context(ctx, cfg, net, old)
    model, data, climate, _ = ctx
    if context['shared'] != SHARED or data.surface.manifest['stations'] != stations:
        raise ValueError('Changed frozen weights or station axis')
    out = work/'samples'
    out.mkdir(exist_ok=False)
    (work/'labels').mkdir(exist_ok=False)
    state = work, cfg, model, data, climate, pack, ps, extra_lower or {}
    windows = []
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context('fork'),
                             initializer=initialize, initargs=(state,)) as pool:
        for row in pool.map(prepare_one, dates):
            windows.append(row)
            print('Frozen', len(windows), row['issue'], row['inputs'], row['targets'], flush=True)
    data.verify()
    model.climatology.verify_sources()
    if [w['issue'] for w in windows] != issues:
        raise ValueError('Incomplete historical sample')
    atomic_json(out/'index.json', dict(plan=sha256(PLAN), shared=SHARED, history=HISTORY, archives=seal,
                                       context=context, windows=windows, test_read=False, **tags))
    print('History', sha256(out/'index.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('work', 'net', 'old', 'train', 'wp', 'add', 'axis', 'inventory'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--stage', choices=('archives', 'samples', 'both'), default='both')
    parser.add_argument('--seal')
    run(**vars(parser.parse_args()))
