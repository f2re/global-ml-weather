"""Fit and freeze a warning rule before opening the 2026 verification windows."""
import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.joint_forecast_physics import G0
from global_weather.joint_monthly_verification import _climate_frame, persistence_profiles
from global_weather.joint_observation_data import admitted_profiles
from global_weather.joint_observation_training import supported_issues
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.profile_innovation import analyse, readout
from global_weather.wind_probability import fit, predict
from global_weather.wind_readout import frames_for_scoring
from scripts.energy_extremes import pairs
from scripts.energy_interface import balance
from scripts.energy_issuance import (
    HOUR, LEADS, PRESSURE, atmosphere, checked_load, forecast, inputs_for, stamp,
)
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import Replay, calendar
from scripts.stability_score import wind_bands

PLAN = Path('experiments/measured-profile-scale/alert-season.json')
FEATURES = ['u','v','du','dv','sin_lat','sin_lon','cos_lon','log_pa','sin_year','cos_year']


def features(uv, noaa, coords, issue):
    lat, lon = np.deg2rad(coords[:, :2]).T
    phase = 2*np.pi*(issue.timetuple().tm_yday-1)/365.25
    return np.column_stack((uv, uv-noaa, np.sin(lat), np.sin(lon), np.cos(lon),
                            np.log(coords[:, 2]), np.full(len(lat), np.sin(phase)),
                            np.full(len(lat), np.cos(phase))))


def history_winds(model, issue, rows, normals):
    """Same supported U/V readout as interface. Training mask uses background terrain."""
    delta, tau, _ = analyse(model, issue, PRESSURE, rows)
    terrain = G0*model.terrain_elevation_m.cpu().numpy()[:, None]
    uv = normals[..., 2:4].copy()
    for i, h in enumerate(LEADS):
        uv[i] += (delta*np.exp(-int(h)/tau))[..., 2:4]
    uv[~(normals[..., 4] >= terrain)] = np.nan
    return uv


@torch.no_grad()
def full(model, climate, history, issue):
    raw, _, _ = forecast(model, climate, history, issue, 'energy')
    x, _ = readout(model, issue, PRESSURE, history[2], raw)
    for i, frame in enumerate(x):
        c = torch.as_tensor(frame, device=model.xyz.device)
        above = torch.as_tensor(raw[i, ..., 4], device=c.device) >= G0*model.terrain_elevation_m[:, None]
        x[i] = balance(c, above, model.pressure_pa, model.std).cpu().numpy()
    return atmosphere(model, x)[..., 2:4].copy()


def background(model, issue):
    return np.stack([_climate_frame(model, issue+int(h)*HOUR).profiles.numpy() for h in LEADS])


def batch(model, data, issue, split, history, normals, winds):
    raw = data.profile.records(issue, issue+72*HOUR, split=split)
    if not raw:
        raise ValueError('Empty verification window')
    records = admitted_profiles(raw, len(raw), policy=model.physical_policy)
    rows = pairs(records)
    if not rows:
        raise ValueError('Missing paired winds')
    upper = {id(r) for r in wind_bands(records)['gt25']}
    common = np.zeros_like(normals, dtype=bool)
    common[..., 2:4] = (np.isfinite(normals[..., 2:4]) & np.isfinite(winds)).all(-1,keepdims=True)

    def sample(field):
        frames = frames_for_scoring(torch.from_numpy(field), torch.from_numpy(common), issue)
        v, m = predict_profiles_batched(frames, model.grid, PRESSURE, rows)
        return v.numpy().reshape(-1, 2).astype(float), m.numpy().reshape(-1, 2).all(1)

    noaa, base_mask = sample(normals)
    field = normals.copy()
    field[..., 2:4] = winds
    uv, mask = sample(field)
    if not np.array_equal(mask, base_mask) or not mask.any():
        raise ValueError('Forecast coverage mismatch')
    pers = persistence_profiles(history)
    previous = np.array([pers.get((r['variable'],r['latitude'],r['longitude'],r['pressure_pa']),np.nan)
                         for r in rows]).reshape(-1,2)
    obs = np.array([r['value'] for r in rows],float).reshape(-1,2)
    coords = np.array([[r['latitude'], r['longitude'], r['pressure_pa'], (utc(r['observed_at'])-issue)/HOUR]
                       for r in rows[::2]], float)
    if not ((coords[:,3]>0) & (coords[:,3]<=72)).all() or not np.isfinite(obs).all():
        raise ValueError('Invalid verification times or targets')
    lead = LEADS[np.searchsorted(LEADS, coords[:, 3])]
    subset = dict(uv=uv, noaa=noaa, previous=previous, obs=obs, lead=lead,
                  upper=np.array([id(r) in upper for r in rows[::2]]), coords=coords,
                  month=np.full(len(mask),issue.month), issue=np.full(len(mask),stamp(issue,'both')))
    x = features(uv[mask],noaa[mask],coords[mask],issue)
    return dict(x=x, **{k:v[mask] for k,v in subset.items()}), len(mask)


def join(batches):
    return {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}


def inputs(b):
    return b['x'], np.linalg.norm(b['uv'],axis=1), b['lead']


def labelled(b):
    return (*inputs(b), np.linalg.norm(b["obs"],axis=1)>=30)


def run(training, wp, additional, output, selection=None):
    output.mkdir(exist_ok=False)
    plan = read_json(PLAN)
    meta = dict(plan=sha256(PLAN), commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                features=FEATURES, windows=[], scientific_acceptance=False)
    if sha256(training/'joint/dataset.json') != plan['data']:
        raise ValueError('Archive changed')
    model,data,climate,archive = checked_load(training,wp,additional)
    print('Verified',model.xyz.device,flush=True)
    if selection is None:
        sets = {}
        for split,count in plan['wind_windows'].items():
            if split not in ('train','validation'):
                raise ValueError('Invalid fit split')
            parts = []
            dates = supported_issues(data,split,count,72)
            if len(dates)!=count or any(b-a<84*HOUR for a,b in zip(dates,dates[1:])):
                raise ValueError('Insufficient disjoint windows')
            for t in dates:
                lo,hi = data.boundaries[split]
                if t-54*HOUR < lo or t+114*HOUR >= hi:
                    raise ValueError('Split overlap')
                _,m,hist = data.forecast_history(t,limit=2000,policy=model.physical_policy)
                if not hist or not m.any():
                    meta['windows'].append(dict(split=split, issue=t.isoformat(),missing=True))
                    continue
                normals = background(model,t)
                winds = history_winds(model,t,hist,normals)
                part,n = batch(model,data,t,split,hist,normals,winds)
                parts.append(part)
                meta['windows'].append(dict(split=split,issue=t.isoformat(),total=n,pairs=len(part['x'])))
                print(split,t,len(part['x']),flush=True)
            sets[split] = labelled(join(parts))
        meta['classifier'] = fit(sets['train'],sets['validation'])
        meta['test_opened'] = False
        data.verify()
        model.climatology.verify_sources()
        atomic_json(output/'selected.json',meta)
        print('Selected',sha256(output/'selected.json'),flush=True)
        return
    # Frozen fields depend only on archived inputs, never on the classifier.
    # Hold back every 2026 label until the externally pinned calibration arrives.
    meta['targets_read'] = False
    replay = Replay(data,archive)
    meta['selection'] = selection
    dates = calendar()
    if len(dates)!=24:
        raise ValueError('Changed dates')
    for t in dates:
        lo,hi = data.boundaries['test']
        if t-54*HOUR < lo or t+114*HOUR >= hi:
            raise ValueError('Test outside guards')
        h = inputs_for(wp,model,replay,t,'both')
        winds = full(model,climate,h,t)
        path = output/(stamp(t,'both')+'.npz')
        np.savez(path,winds=winds)
        meta['windows'].append(dict(issue=t.isoformat(),path=path.name,sha256=sha256(path),
                                    peak=float(np.nanmax(np.linalg.norm(winds,axis=-1)))))
        print('Issued',t,meta['windows'][-1]['peak'],flush=True)
    replay.history.verify()
    atomic_json(output/'issued.json',meta)
    print('Sealed',sha256(output/'issued.json'),flush=True)
    if selection == 'await':
        receipt = output.parent/'fit.sha256'
        deadline = time.monotonic()+900
        while not receipt.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError('Missing pinned calibration')
            time.sleep(3)
        selection = receipt.read_text().strip()
    selected = pinned(output.parent/'fit/selected.json',selection)
    if selected['plan']!=meta['plan'] or selected['features']!=FEATURES or selected['test_opened'] is not False:
        raise ValueError('Selection mismatch')
    source = selected['commit']
    if len(source)!=40 or any(c not in '0123456789abcdef' for c in source):
        raise ValueError('Unidentified training code')
    for name in ('scripts/alert_season.py','global_weather/wind_probability.py'):
        old = subprocess.check_output(['git','show',source+':'+name])
        if old.split(b'\ndef run(')[0].replace(b'import time\n', b'') != Path(name).read_bytes().split(b'\ndef run(')[0].replace(b'import time\n', b''):
            raise ValueError('Feature or classifier code changed')
    meta['selection'] = selection
    meta['issued'] = sha256(output/'issued.json')
    atomic_json(output/'locked.json',dict(selection=selection,issued=meta['issued'],targets_read=False))
    meta['targets_read'] = True
    parts = []
    for t,record in zip(dates,meta['windows'],strict=True):
        path = output/record['path']
        if sha256(path)!=record['sha256']:
            raise ValueError('Forecast changed')
        hist = inputs_for(wp,model,replay,t,'both')[2]
        with np.load(path,allow_pickle=False) as f:
            b,n = batch(model,data,t,'test',hist,background(model,t),f['winds'])
        b['p'],b['alert'] = predict(selected['classifier'],*inputs(b))
        parts.append(b)
        record.update(total=n,pairs=len(b['uv']))
        print('Matched',t,record['pairs'],flush=True)
    data.verify()
    model.climatology.verify_sources()
    np.savez(output/'pairs.npz',**join(parts))
    meta.update(pairs=sha256(output/'pairs.npz'), locked=sha256(output/'locked.json'))
    atomic_json(output/'matched.json',meta)
    print('Confirmed',sha256(output/'matched.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('training','wp','additional','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--selection')
    run(**vars(parser.parse_args()))
