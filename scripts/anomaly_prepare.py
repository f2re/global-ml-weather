"""Freeze causal analyses and sparse train/validation targets. No test queries."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.joint_observation_inference import validate_history
from global_weather.joint_observation_training import normalized_history, supported_issues
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.profile_innovation import analyse
from global_weather.station_localization import localize_stations
from global_weather.terrain_localization import localize_terrain
from global_weather.vertical import PROFILE_VARIABLES
from scripts.energy_issuance import HOUR, PRESSURE, checked_load

PLAN = Path('experiments/measured-profile-scale/anomaly-core.json')


def admitted_arm(raw, mask, rows, issue, arm):
    """Validate real inputs before controlled withdrawal, even in the cold arm."""
    validate_history(raw, mask, rows, issue)
    if arm == 'cold':
        return np.zeros_like(raw), np.zeros_like(mask), []
    if arm == 'stations':
        return raw, mask, []
    if arm == 'sondes':
        return np.zeros_like(raw), np.zeros_like(mask), rows
    if arm != 'both':
        raise ValueError('Unknown input arm')
    return raw, mask, rows


@torch.no_grad()
def encode(model, climate, issue, raw, mask, rows, *, arm='both'):
    raw, mask, rows = admitted_arm(raw, mask, rows, issue, arm)
    delta, times, counts = analyse(model, issue, PRESSURE, rows)
    x, m = normalized_history(model, raw, mask, issue)
    with localize_stations(model), localize_terrain(model):
        first = model(rows, issue, surface_inputs=x, surface_mask=m, horizon_hours=0)[0]
    initial = model._final_state.detach()
    pressure = model.pressure_encoder(model.log_pressure) + model.levels
    force = model._forcing(issue, 0, pressure)
    first_field = first.profiles[..., :5].cpu().numpy()
    backgrounds, months = [], []
    for lead in range(0, 73, 3):
        when = issue + lead*HOUR
        mean, support = model.climatology.sample(when)
        backgrounds.append(np.where(support, mean, first_field))
        months.append(when.month-1)
    priors = np.full(mask.shape[1:], 12, dtype=np.int64)
    latest = torch.zeros_like(x[0])
    for age in range(12):
        keep = (priors == 12) & mask[11-age] & (climate.monthly_counts[(issue-age*HOUR).month-1] > 0)
        latest = torch.where(torch.as_tensor(keep, device=x.device), x[11-age], latest)
        priors[keep] = age
    return dict(state=initial.cpu(), forcing=force.cpu(), delta=torch.tensor(delta, dtype=torch.float32),
                tau=torch.tensor(times, dtype=torch.float32), age=torch.tensor(priors), latest=latest.cpu(),
                background=torch.tensor(np.stack(backgrounds), dtype=torch.float32),
                monthly=model.surface_monthly[months].cpu(), covered=torch.tensor(climate.monthly_counts[months] > 0),
                counts=counts, issue=issue.isoformat())


def targets(model, issue, y, valid, rows):
    subset = []
    for r in rows:
        if not issue < utc(r['observed_at']) <= issue+72*HOUR:
            raise ValueError('Target outside forecast')
        if r['variable'] == 'specific_humidity' and r['pressure_pa'] < 30000:
            continue
        if r['variable'] not in PROFILE_VARIABLES[:5]:
            raise ValueError('Unsupported target')
        subset.append({k:r[k] for k in ('variable','value','units','latitude','longitude','pressure_pa',
                       'observed_at','profile_id','provider_message_id','provider','observation_id') if k in r})
    scales = np.array([model.normalization.at(r['variable'], r['pressure_pa'])[1] for r in subset])
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError('Invalid target normalization')
    return dict(y=torch.tensor(np.where(valid, y, 0)), mask=torch.tensor(valid), rows=subset,
                scales=torch.tensor(scales, dtype=torch.float32))


def run(training, wp, additional, output):
    plan = read_json(PLAN)
    output.mkdir(exist_ok=False)
    model, data, climate, _ = checked_load(training, wp, additional)
    if (model.frozen_checkpoint_sha256 != plan['frozen_encoder'] or sha256(training/'joint/dataset.json') != plan['data']):
        raise ValueError('Unpinned sources')
    print('Verified weights and observation archives', flush=True)
    ident = model.frozen_metadata['identity']
    shared = dict(dynamic=model.dynamic.state_dict(), tendency=model.tendency.state_dict(),
                  surface=model.surface_head.state_dict(), cells=model.station_operator.cells,
                  xyz=model.station_operator.station_xyz, std=model.std, surface_std=model.surface_scales,
                  terrain=model.terrain_elevation_m, pressure=model.pressure_pa)
    torch.save(shared, output/'shared.pt')
    manifest = dict(config=sha256(PLAN), shared=sha256(output/'shared.pt'), encoder=model.frozen_checkpoint_sha256,
                    norms=ident['norm_sha256'], station_norms=ident['station_climatology_sha256'],
                    climate=model.climatology.fingerprint, terrain=model.static_fingerprint,
                    grid=model.grid.fingerprint, data=data.fingerprint, torch=str(torch.__version__),
                    commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(), windows=[])
    for split, count in plan['windows'].items():
        if split not in ('train', 'validation'):
            raise ValueError('Forbidden split')
        issues = supported_issues(data, split, count, 72)
        if len(issues) != count:
            raise ValueError('Insufficient measured windows')
        for i, t in enumerate(issues):
            lo, hi = data.boundaries[split]
            if t-54*HOUR < lo or t+114*HOUR >= hi:
                raise ValueError('Split guard violation')
            raw, mask, y, valid, inputs, rows = data.sample(t, plan['max_inputs'], target_limit=plan['max_targets'],
                                                            policy=model.physical_policy)
            a = encode(model, climate, t, raw, mask, inputs)
            b = targets(model, t, y, valid, rows)
            name = f'{split}-{i:03d}.pt'
            torch.save((a, b), output/name)
            manifest['windows'].append(dict(split=split, issue=t.isoformat(), file=name, digest=sha256(output/name),
                      inputs=len(inputs), targets=len(b['rows']), stations=int(valid.sum()), counts=a['counts']))
            print(name, t.isoformat(), len(inputs), len(b['rows']), int(valid.sum()), flush=True)
    data.verify()
    model.climatology.verify_sources()
    atomic_json(output/'manifest.json', manifest)
    print('Prepared', sha256(output/'manifest.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    for name in ('training','wp','additional','output'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
