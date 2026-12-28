"""Check retention of observed strong winds after all forecast variants are sealed."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.joint_monthly_verification import _climate_frame
from global_weather.joint_observation_data import admitted_profiles
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.profile_physics import _collocation
from global_weather.wind_readout import frames_for_scoring
from scripts.energy_issuance import CASES, HOUR, LEADS, MODES, PRESSURE, checked_load, stamp
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stability_score import wind_bands


def pairs(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = _collocation(row)
        if key is not None and row['variable'] in ('u', 'v'):
            grouped[key][row['variable']].append(row)
    return [r for group in grouped.values() if len(group['u']) == len(group['v']) == 1
            for r in (group['u'][0], group['v'][0])]


def measure(model, fields, issue, rows):
    common = np.logical_and.reduce([np.isfinite(x) for x in fields.values()])
    target = np.array([r['value'] for r in rows]).reshape(-1, 2)
    values = {}
    valid = np.ones(len(target), bool)
    for key, field in fields.items():
        frames = frames_for_scoring(torch.from_numpy(field), torch.from_numpy(common), issue)
        v, m = predict_profiles_batched(frames, model.grid, PRESSURE, rows)
        valid &= m.numpy().reshape(-1, 2).all(-1)
        values[key] = v.numpy().astype(float).reshape(-1, 2)
    return {k: x[valid] for k, x in dict(values, observed=target).items()}


def skill(data, threshold=30.):
    speed = {k:np.linalg.norm(x, axis=1) for k, x in data.items()}
    event = speed['observed'] >= threshold
    result = dict(n=len(event), observed=int(event.sum()), threshold=threshold)
    for name, x in data.items():
        if name == 'observed':
            continue
        alert = speed[name] >= threshold
        item = dict(alerts=int(alert.sum()), hits=int((event & alert).sum()),
                    false=int((~event & alert).sum()), misses=int((event & ~alert).sum()))
        if len(x):
            item['rmse_uv'] = np.sqrt(np.mean((x-data['observed'])**2, axis=0)).tolist()
        if event.any():
            err = (speed[name]-speed['observed'])[event]
            item.update(bias=float(err.mean()), rmse=float(np.sqrt(np.mean(err**2))))
        result[name] = item
    return result


def run(training, wp, additional, source, scores, output):
    model, data, _, _ = checked_load(training, wp, additional)
    print("Awaiting sealed readouts", flush=True)
    receipt = input().strip()
    meta = pinned(scores/'sealed.json', receipt)
    parent = pinned(source/'issued.json', meta['parent'])
    if meta['target_windows_read'] is not False or parent['target_windows_read'] is not False:
        raise ValueError("Missing forecast barrier")
    groups = defaultdict(list)
    issues = {}
    for issue, arm in CASES:
        if arm != 'both':
            continue
        key = stamp(issue, arm)
        files = parent['cases'][key]
        forecasts = {k:read_arrays(verified(source/key/(k+'.npz'), files[k+'.npz']))['profiles'] for k in MODES}
        forecasts.update(read_arrays(verified(scores/(key+'.npz'), meta['cases'][key]['sha256'])))
        forecasts['noaa'] = np.stack([_climate_frame(model, issue+int(h)*HOUR).profiles.numpy() for h in LEADS])
        raw = data.profile.records(issue, issue+72*HOUR, split='test')
        rows = admitted_profiles(raw, len(raw), policy=model.physical_policy)
        for band, subset in dict(all=rows, **wind_bands(rows)).items():
            inputs = pairs(subset)
            if inputs:
                groups[band].append(measure(model, forecasts, issue, inputs))
                if band == 'all':
                    issues[key] = skill(groups[band][-1])
        print(key, flush=True)
    results = {band:skill({k:np.concatenate([d[k] for d in seq]) for k in seq[0]})
               for band, seq in groups.items()}
    data.verify()
    model.climatology.verify_sources()
    if output.exists():
        raise FileExistsError(output)
    atomic_json(output, dict(pooled=results, issues=issues, sealed_sha256=receipt))
    print(sha256(output), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    for name in ('training', 'wp', 'additional', 'source', 'scores', 'output'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
