"""Seal joint GHCNh and IGRA training windows without opening held-out targets."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.joint_observation_data import admitted_profiles
from global_weather.joint_observation_training import normalized_history, supported_issues
from global_weather.joint_forecast_physics import G0
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from global_weather.station_wind_analysis import update
from scripts.anomaly_prepare import encode, targets
from scripts.anomaly_train import calendar_check, load
from scripts.energy_issuance import checked_load, HOUR, PRESSURE
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_fetch import PLAN
from scripts.season72_history import STATIONS, times
from scripts.station_long import MANIFEST

SOURCES = {
    'cached':'de4a739880ef323478cd2edcb474d63831136fb58071579813a8721ac0c086d8',
    'extra':'1407f5073d13b965712b6be74d393a0d45ca4151ccc41bde9e2610c25dcc94a8',
    'historic-surface':'a2f78a7b5ee1f9ebeaf8aa36f181585f93f898a0208f685554be5b239f29f068',
}


def verified_sites(folder, role, records):
    """Allow different gzip headers only with independently pinned source and payload hashes."""
    meta = read_json(folder/'index.json')
    sites = meta['sites']
    if meta['plan'] != sha256(PLAN) or set(sites) != set(records):
        raise ValueError('Changed station roster')
    for site, ref in records.items():
        row = sites[site]
        if row['source']['sha256'] != ref['source'] or row['counts'] != ref['counts']:
            raise ValueError('Different IGRA source or QC')
        path = verified(folder/(site+'.jsonl.gz'), row['sha256'])
        if path.stat().st_size > 100_000_000:
            raise ValueError('Oversized station cache')
        h = hashlib.sha256()
        with gzip.open(path, 'rb') as f:
            for i, block in enumerate(iter(lambda: f.read(1024**2), b'')):
                if i >= 1024:
                    raise ValueError('Oversized expanded station cache')
                h.update(block)
        if h.hexdigest() != ref['observations']:
            raise ValueError('Changed '+role+' measurement payload')
    return meta


def history(root):
    batches = defaultdict(list)
    known = set(read_json(PLAN)['holdout'])
    ref = pinned(PLAN.with_suffix('')/'canonical.json',
                 '05705e9ba2fcf69a8c5c4b6bc82299bf9388a86a8b33be094f3551772ce8eccb')
    for role in ('cached','extra'):
        folder = root/role
        meta = verified_sites(folder,role,ref[role])
        if meta['plan'] != sha256(PLAN) or known.intersection(meta['sites']):
            raise ValueError('Overlapping source sites')
        known.update(meta['sites'])
        for site, rec in meta['sites'].items():
            path = verified(folder/(site+'.jsonl.gz'),rec['sha256'])
            with gzip.open(path,'rt') as f:
                for line in f:
                    issue,rows = json.loads(line)
                    if any(r['station_id'] != site for r in rows):
                        raise ValueError('Mismatched station')
                    batches[utc(issue)].extend(rows)
    folder = root/'historic-surface'
    stations = pinned(folder/'index.json',SOURCES['historic-surface'])
    if set(batches)!=set(times()) or stations['axis'] != STATIONS or stations['plan'] != sha256(PLAN):
        raise ValueError('Incomplete training calendar')
    for t in times():
        name = t.strftime('%Y%m%d.npz')
        raw = read_arrays(verified(folder/name,stations['years'][str(t.year)]['files'][name]['sha256']))
        yield t,raw,batches.pop(t)


def historical(raw, rows, t, policy):
    previous, future = [], []
    seen = set()
    for r in rows:
        if r['observation_id'] in seen or not r['valid']:
            raise ValueError('Repeated or invalid scalar')
        seen.add(r['observation_id'])
        obs = utc(r['observed_at'])
        if t-12*HOUR < obs <= utc(r['available_at']) <= t:
            previous.append(r)
        elif t < obs <= t+72*HOUR:
            future.append(r)
        else:
            raise ValueError('Causality failure')
    inputs = admitted_profiles(previous,2000,policy=policy)
    labels = admitted_profiles(future,2000,policy=policy,segment_origin=t,segment_hours=6)
    x,m = raw['values'],raw['mask']
    if x.shape != (36,241,6) or x.shape != m.shape or m.dtype != bool or not np.isfinite(x[m]).all():
        raise ValueError('Wrong station arrays')
    return x[:12],m[:12],x[12:],m[12:],inputs,labels


def robust_increment(original, proposed, limit=4.):
    """Attenuate outlying boundary-layer corrections by vector length, in m/s."""
    if limit <= 0 or not np.isfinite(limit):
        raise ValueError('Invalid m/s limit')
    change = proposed[...,2:4]-original[...,2:4]
    length = np.linalg.norm(change,axis=-1,keepdims=True)
    result = original.copy()
    result[...,2:4] += change / np.sqrt(1+(length/limit)**2)
    return result


def extend_wind(original, supplemental):
    """Do not promote precision or change computations on any original station."""
    return tuple(np.concatenate((a, np.asarray(b, dtype=a.dtype)), axis=0 if i == 0 else 1)
                 for i, (a, b) in enumerate(zip(original, supplemental, strict=True)))


@torch.no_grad()
def analysis(model, data, climate, t, raw, mask, rows, arm='both', *, surface=False, wind_extra=None):
    # One route to the global wind state. The station readout separately retains
    # its most recent observed wind as a persistence anchor, never fed back.
    if arm in ('cold','sondes'):
        return encode(model,climate,t,raw,mask,rows,arm=arm), {}
    x, m = raw.copy(),mask.copy()
    x[...,2:4], m[...,2:4] = 0.,False
    if surface:
        # BAL72 routes the thermodynamic observations through the column update once.
        x[..., [0, 1, 4]], m[..., [0, 1, 4]] = 0., False
    a = encode(model,climate,t,x,m,rows,arm=arm)
    above = a['background'][0,...,4].numpy() >= G0*model.terrain_elevation_m.cpu().numpy()[:,None]
    months = [(t+(i-11)*HOUR).month-1 for i in range(12)]
    delta = a['delta'].numpy()
    valid = climate.monthly_counts[months]>0
    observations = (data.surface.latlon, raw, mask, climate.monthly[months], valid)
    if wind_extra is not None:
        if arm != 'both' or surface:
            raise ValueError('Supplemental sites are only supported by the combined wind analysis')
        observations = extend_wind(observations, wind_extra)
    coords, values, flags, norms, support = observations
    proposal,stats = update(model.grid, coords, PRESSURE, above, delta, values, flags, norms, support)
    revised = robust_increment(delta,proposal)
    if surface:
        from global_weather.surface_analysis import update as update_column
        revised, stats['column'] = update_column(
            model.grid, data.surface.latlon, PRESSURE, above, revised, raw, mask, climate.monthly[months], valid)
    stats['max_ms'] = float(np.linalg.norm((revised-delta)[...,2:4],axis=-1).max())
    a['delta'] = torch.from_numpy(revised)
    normalized = normalized_history(model,raw,mask,t)[0].cpu()
    for i in range(12):
        keep = torch.as_tensor(mask[i,:,2:4] & valid[i,:,2:4])
        a['latest'][:,2:4][keep] = normalized[i,:,2:4][keep]
        a['age'][:,2:4][keep] = 11-i
        if surface:
            for j in (0, 1, 4):
                used = torch.as_tensor(mask[i, :, j] & valid[i, :, j])
                a['latest'][used, j] = normalized[i, used, j]
                a['age'][used, j] = 11-i
    return a,stats


def prepare(train, wp, add, prior, root, out):
    cfg = read_json(PLAN)
    model, data, climate, _ = checked_load(train,wp,add)
    meta = pinned(prior/'cache/manifest.json',MANIFEST)
    if (model.frozen_checkpoint_sha256 != cfg['frozen_encoder'] or data.fingerprint != meta['data']
            or meta['data']['surface_dataset_sha256'] != STATIONS
            or meta['terrain'] != model.static_fingerprint or model.climatology.fingerprint!=meta['climate']
            or meta['grid'] != model.grid.fingerprint or meta['torch']!=str(torch.__version__)):
        raise ValueError('Incompatible frozen encoder')
    out.mkdir(exist_ok=False)
    torch.save(load(prior/'cache/shared.pt',meta['shared']),out/'shared.pt')
    manifest = dict(config=sha256(PLAN),shared=sha256(out/'shared.pt'),encoder=cfg['frozen_encoder'],
                    grid=meta['grid'],torch=meta['torch'],parent=MANIFEST,sources=SOURCES,
                    actual_indexes={k:sha256(root/k/'index.json') for k in SOURCES},
                    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),windows=[])
    holdout = set(cfg['holdout'])

    def store(split,t,sample):
        calendar_check(t,split,historical=True)
        x,m,y,valid,inputs,rows = sample
        if not rows or not inputs or not valid.any() or any(r.get('station_id') in holdout for r in inputs+rows):
            raise ValueError(f'Empty or overlapping sample at {t}')
        a,stats = analysis(model,data,climate,t,x,m,inputs)
        b = targets(model,t,y,valid,rows)
        name = t.strftime('%Y%m%dT%H.pt')
        with (out/name).open('xb') as f:
            torch.save((a,b),f)
        manifest['windows'].append(dict(split=split, issue=t.isoformat(),file=name,digest=sha256(out/name),
            inputs=len(inputs),targets=len(b['rows']),stations=int(valid.sum()),assimilation=stats,
            new_targets=sum(r.get('station_id') in cfg['training_extra'] for r in rows)))
        print(len(manifest['windows']),name,len(inputs),len(b['rows']),stats['stations'],flush=True)

    for split,count in [('train',48),('validation',16)]:
        for t in supported_issues(data,split,count,72):
            store(split,t,data.sample(t,2000,target_limit=2000,policy=model.physical_policy))
    for t,raw,rows in history(root):
        store('train',t,historical(raw,rows,t,model.physical_policy))
    data.verify()
    model.climatology.verify_sources()
    atomic_json(out/'manifest.json',manifest)
    print('Prepared',sha256(out/'manifest.json'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ['train','wp','add','prior','root','out']:
        p.add_argument(key,type=Path)
    prepare(**vars(p.parse_args()))
