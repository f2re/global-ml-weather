"""Extra station-wind ablation and a two-dimensional lead/pressure scorecard."""
import argparse
import csv
from pathlib import Path

import numpy as np

from global_weather.grid import build_grid
from global_weather.joint_observation_data import admitted_profiles
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.profile_physics import parse_policy
from global_weather.profile_training import ProfileDataset
from global_weather.vertical import PROFILE_VARIABLES, PROFILE_UNITS
from scripts.meteo_verify import (HOUR, PLAN, PRESSURE, ProfileMetrics, calendar, collocate,
                                 pinned, sample, stamp, verified)


def add_levels(total, coords, obs, forecasts):
    """Accumulate exactly measured pressure levels, no vertical binning."""
    lead = np.ceil(coords[:, 3]/3).astype(int)-1
    p = coords[:, 2]
    level = np.searchsorted(-PRESSURE, -p)
    if (level >= 37).any() or (lead < 0).any() or (lead >= 24).any():
        raise ValueError('Outside scope')
    exact = p == PRESSURE[level]
    for j in range(5):
        valid = exact & np.isfinite(obs[:, j])
        ok = valid & np.logical_and.reduce([np.isfinite(x[:, j]) for x in forecasts.values()])
        for target, mask in [(0, valid), (1, ok)]:
            np.add.at(total[..., j, target], (lead[mask], level[mask]), 1)
        for k, x in enumerate(forecasts.values()):
            np.add.at(total[..., j, k+2], (lead[ok], level[ok]), (x[ok,j]-obs[ok,j])**2)


def verify(train,root,primary,feedback):
    base = pinned(root/'issued/issued.json',primary)
    new = pinned(root/'feedback/issued.json',feedback)
    grid = build_grid(4)
    if (base['test_read'] is not False or new['test_read'] is not False
            or base['grid'] != grid.fingerprint
            or any(base[k] != new[k] for k in ('data','grid','selected'))):
        raise ValueError('Different experiments')
    plan = read_json(PLAN)
    config = pinned(train/'direct.json',plan['config_sha256'])
    data = pinned(train/'joint/dataset.json',plan['data_manifest_sha256'])
    archive = ProfileDataset(data['profile_root'])
    if archive.manifest_sha256 != base['data']['profile_dataset_sha256']:
        raise ValueError('Archive changed')
    policy = parse_policy(config['physical_policy'])
    table = np.zeros((24,37,5,4))
    score = ProfileMetrics(PRESSURE)
    for t in calendar():
        key = stamp(t,'both')
        fields = {}
        for name in ('both','tail','stations','cold','sondes','adjusted','station_wind'):
            if name in ('adjusted','station_wind'):
                item = stamp(t,name)
                path = root/'feedback'/(item+'.npy')
                digest = new['cases'][item]['sha256']
            else:
                path = root/'issued'/key/(name+'.npy')
                digest = base['cases'][key]['files'][name]
            fields[name] = np.load(verified(path,digest),allow_pickle=False,mmap_mode='c')
        raw = archive.records(t,t+72*HOUR,split='test')
        rows = admitted_profiles(raw,len(raw),policy=policy)
        coords, truth, pos, unique = collocate(rows,t)
        # Keep the primary comparison independent of the extra feedback masks.
        samples = sample(grid,t,{k:fields[k] for k in ('both','tail')},unique)
        aligned = {}
        for name, values in samples.items():
            aligned[name] = np.full_like(truth,np.nan)
            aligned[name][pos] = values
        add_levels(table, coords, truth, aligned)
        winds = [r for r in rows if r['variable'] in ('u','v','geopotential')]
        coords, truth, pos, unique = collocate(winds,t)
        pred = {}
        for name, values in sample(grid,t,fields,unique).items():
            pred[name] = np.full_like(truth,np.nan)
            pred[name][pos] = values
        score.add(coords,truth,np.isfinite(truth),pred)
        print(key,len(rows),flush=True)
    archive.verify()
    dest = root/'level-lead.csv'
    with dest.open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['end_h','hPa','channel','unit','observations','pairs','rmse_transport','rmse_tail'])
        for i,j,k in np.ndindex(table.shape[:3]):
            n, pairs, *errors = table[i,j,k]
            w.writerow([3*(i+1),int(PRESSURE[j]/100),PROFILE_VARIABLES[k],PROFILE_UNITS[k],
                        int(n),int(pairs),*(np.sqrt(x/pairs) if pairs else '' for x in errors)])
    summary = score.summary()
    for group in ['total','by_lead','by_height_m','exact_hpa','nearest_hpa']:
        for row in ([summary[group]] if group=='total' else summary[group].values()):
            for name in list(row):
                if name not in ('u','v','wind_speed','wind_direction'):
                    del row[name]
    atomic_json(root/'feedback-score.json',dict(summary,primary=primary,feedback=feedback,
                                                levels=sha256(dest),scientific_acceptance=False))
    print('Verified',sha256(root/'feedback-score.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('train','root','primary','feedback'):
        p.add_argument(key,type=Path if key in ('train','root') else str)
    verify(**vars(p.parse_args()))
