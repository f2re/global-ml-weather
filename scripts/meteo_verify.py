"""Paired METEO72 verification after all cycles have been issued."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.grid import build_grid
from global_weather.joint_observation_data import admitted_profiles
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.profile_physics import _collocation, parse_policy
from global_weather.profile_training import ProfileDataset
from global_weather.providers.igra import iter_profiles, normalized_records
from global_weather.vertical import PROFILE_VARIABLES
from global_weather.wind_readout import frames_for_scoring
from scripts.energy_issuance import PRESSURE, stamp
from scripts.meteo_issue import SPEC, METHODS
from scripts.meteo_profile_metrics import ProfileMetrics
from scripts.meteo_sondes import SITES
from scripts.prepare_qc_retraining import HOUR, pinned
from scripts.prepare_wind_extremes import PLAN
from scripts.prepare_wind_tail import calendar
from scripts.score_wind_extremes import verified


def extra(directory, index):
    sources = pinned(directory/'index.json', index)
    fmt = sources['format']['sha256']
    verified(directory/'format.txt', fmt)
    counts, batches = {}, defaultdict(list)
    dates = calendar()
    for site, meta in sources['sources'].items():
        if site not in SITES:
            raise ValueError('Unknown IGRA source')
        path = verified(directory/(site+'.zip'), meta['sha256'])
        report = Counter()
        for p in iter_profiles(path, years=(2026,), expected_station=site, report=report):
            start = utc(p['launch_time'] or p['nominal_time'])
            candidates = [t for t in dates if t-12*HOUR <= start <= t+72*HOUR]
            if not candidates:
                continue
            try:
                records = normalized_records(p, acquired_at=meta['acquired_at'],
                                             archive_sha256=meta['sha256'], format_sha256=fmt)
            except ValueError as exc:
                report['excluded: '+str(exc)[:90]] += 1
                continue
            for r in records:
                for t in candidates:
                    if r['valid'] and t < utc(r['observed_at']) <= t+72*HOUR:
                        batches[t].append({k:r[k] for k in (
                            'provider','profile_id','provider_message_id','observation_id','station_id',
                            'latitude','longitude','pressure_pa','observed_at','variable','units','value')})
                        report['window_scalars'] += 1
        counts[site] = dict(report)
        print(site, report['window_scalars'], flush=True)
    return batches, counts


def collocate(rows, t):
    groups = defaultdict(list)
    for r in rows:
        key = _collocation(r)
        if key is None or not t < key[2] <= t+72*HOUR:
            raise ValueError('No valid launch or measurement time')
        groups[key, PROFILE_VARIABLES.index(r['variable'])].append(r)
    keys = {}
    unique, ii, jj = [], [], []
    for (key, j), items in groups.items():
        if len(items) == 1 and j < 5:
            ii.append(keys.setdefault(key, len(keys)))
            jj.append(j)
            unique.append(items[0])
    if not unique:
        raise ValueError('No unique level observations')
    coords = np.array([[lat, lon, p, (dt-t)/HOUR] for _, _, dt, p, lat, lon in keys])
    pos = (np.array(ii), np.array(jj))
    truth = np.full((len(keys), 5), np.nan)
    truth[pos] = [r['value'] for r in unique]
    if not np.isfinite(truth[pos]).all():
        raise ValueError('Nonfinite observed scalar')
    return coords, truth, pos, unique


def sample(grid, t, fields, rows):
    common = np.logical_and.reduce([np.isfinite(f) for f in fields.values()])
    result = {}
    for name, field in fields.items():
        frames = frames_for_scoring(torch.from_numpy(field), torch.from_numpy(common), t)
        values = []
        for i in range(0, len(rows), 16384):
            v, m = predict_profiles_batched(frames, grid, PRESSURE, rows[i:i+16384])
            values.append(np.where(m.numpy(), v.numpy(), np.nan))
        result[name] = np.concatenate(values)
    return result


def check(training, root, digest, index, out):
    issued = root/'issued'
    receipt = pinned(issued/'issued.json', digest)
    grid = build_grid(4)
    dates = calendar()
    if (receipt['test_read'] is not False or sha256(SPEC) != receipt['plan']
            or set(receipt['cases']) != {stamp(t,'both') for t in dates}
            or len(dates) != 24 or grid.fingerprint != receipt['grid']):
        raise ValueError('Wrong forecast cohort')
    pinned(root/'transport/selected.json', receipt['selected'])
    plan = read_json(PLAN)
    data = pinned(training/'joint/dataset.json', plan['data_manifest_sha256'])
    policy = parse_policy(pinned(training/'direct.json', plan['config_sha256'])['physical_policy'])
    sample_set = ProfileDataset(data['profile_root'])
    if sample_set.manifest_sha256 != receipt['data']['profile_dataset_sha256']:
        raise ValueError('Observation identity changed')
    batches, counts = extra(root/'recent', index)
    used = {}
    reports = {name:ProfileMetrics(PRESSURE) for name in ('archive','extra','all_levels','extra_levels')}
    for t in dates:
        key = stamp(t, 'both')
        case = receipt['cases'][key]
        fields = {}
        for method in METHODS:
            path = verified(issued/key/(method+'.npy'), case['files'][method])
            fields[method] = np.load(path, allow_pickle=False, mmap_mode='c')
            if fields[method].shape != (25,grid.n_cells,37,6):
                raise ValueError('Unexpected field dimensions')
        archive = sample_set.records(t,t+72*HOUR,split='test')
        old = {r['provider_message_id'] for r in archive if 'provider_message_id' in r}
        used[key] = dict(repeated_messages=len(old & {r['provider_message_id'] for r in batches[t]}))
        for panel, raw in [('archive', archive), ('extra', batches.pop(t, []))]:
            if not raw and panel == 'extra':
                used[key][panel] = dict(raw=0, admitted=0, unique=0, launches=0)
                continue
            admitted = admitted_profiles(raw, len(raw), policy=policy)
            coords, truth, pos, unique = collocate(admitted,t)
            used[key][panel] = dict(raw=len(raw), admitted=len(admitted), unique=len(unique),
                                    launches=len({r['profile_id'] for r in unique}))
            full = 'all_levels' if panel == 'archive' else 'extra_levels'
            for summary, methods in [(panel, METHODS), (full, ('both','tail'))]:
                pred = {}
                for method, v in sample(grid, t, {k:fields[k] for k in methods}, unique).items():
                    pred[method] = np.full_like(truth, np.nan)
                    pred[method][pos] = v
                reports[summary].add(coords, truth, np.isfinite(truth), pred)
        print(key, used[key], flush=True)
    sample_set.verify()
    verified(issued/'issued.json', digest)
    out.mkdir(exist_ok=False)
    files = {}
    for name, report in reports.items():
        dest = out/(name+'.json')
        atomic_json(dest, report.summary())
        files[name] = sha256(dest)
    atomic_json(out/'summary.json', dict(sealed=digest, downloads=index, obs=counts, coverage=used,
                files=files, scientific_acceptance=False, independent=False))
    print('Scored',sha256(out/'summary.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('training','root','digest','index','out'):
        p.add_argument(key,type=str if key in ('digest','index') else Path)
    check(**vars(p.parse_args()))
