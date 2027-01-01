"""Secondary comparison: exact auxiliary replay, NOAA LTM and persistent t0 wind."""
from argparse import ArgumentParser
from hashlib import sha256 as hash_bytes
from pathlib import Path

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.joint_forecast_physics import G0
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, sha256
from global_weather.seasonal_climatology import SeasonalClimatology
from global_weather.strata_extremes import prepare_pairs
from global_weather.wind_readout import frames_for_scoring
from scripts.alert_metrics import counts
from scripts.anomaly_train import HOUR, PRESSURE, load
from scripts.flow72_validate import guarded_rows, revision
from scripts.guard72_features import forecast
from scripts.guard72_score import write_csv
from scripts.guard72_zero import memory
from scripts.layer72_fit import PRIMARY
from scripts.layer72_issue import history
from scripts.layer72_score import panels
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_data import setup
from scripts.rank72_score import slices

CLIMATE = 'd6543647483f0d470c8923e26ad8a4a33e3caaeb0843027032a7a49e9cef3589'


def masks(field, terrain):
    height = field[..., 4:5]
    return torch.isfinite(field) & torch.isfinite(height) & (height >= G0*terrain[None, :, None, None])


def reference(climate, t, device):
    fields = []
    for h in range(0, 73, 3):
        raw, support = climate.sample(t+h*HOUR)
        fields.append(np.where(support, raw, np.nan))
    return torch.nn.functional.pad(torch.as_tensor(np.stack(fields), device=device, dtype=torch.float32),
                                   (0, 1), value=float('nan'))


def sample(grid, field, terrain, t, rows):
    frames = frames_for_scoring(field, masks(field, terrain), t)
    uv, valid = predict_profiles_batched(frames, grid, PRESSURE, rows)
    return uv.cpu().numpy(), valid.cpu().numpy()


def one(grid, core, climate, a, targets, device, row, speed):
    t = utc(a['issue'])
    _, wind, digest = forecast(grid, core, a, device)
    if digest != row['uv']:
        raise ValueError('Different auxiliary trajectory')
    rows = guarded_rows(targets)
    ix = prepare_pairs(rows, t).indices.numpy()
    pred, ok = sample(grid, wind, core.terrain, t, rows)
    ix = ix[ok[ix].all(axis=1)]
    if (hash_bytes(np.ascontiguousarray(ix, dtype='<i8')).hexdigest() != row['support_sha256']
            or not np.array_equal(np.hypot(*pred[ix].astype(float).T), speed)):
        raise ValueError('Different paired wind verification rows')
    shared = np.ones(len(ix), bool)
    data = {}
    for k, field in [('persistence', wind[:1].expand_as(wind)), ('noaa', reference(climate, t, device))]:
        uv, valid = sample(grid, field, core.terrain, t, rows)
        support = valid[ix].all(axis=1)
        shared &= support
        values = np.hypot(*uv[ix].astype(float).T)
        if not np.isfinite(values[support]).all():
            raise ValueError('Invalid supported baseline')
        data[k] = values >= 30.
    return shared, data


@torch.no_grad()
def run(root, work, rank, stable, net, climate_dir, weights, policy, issued):
    dest = root/'controls'
    dest.mkdir()
    seal = pinned(root/'issued.json', issued)
    windows = history(work, seal['history'], 'test')
    _, x, _ = list(panels(root, rank, weights, policy, issued))[-1]
    _, _, grid, _, device, lock, cores = setup(stable, net)
    if lock['selected']['aux']['sha256'] != seal['auxiliary']:
        raise ValueError('Different auxiliary model')
    climate = SeasonalClimatology(climate_dir, grid)
    if climate.fingerprint != CLIMATE:
        raise ValueError('Changed climate reference')
    shared = np.zeros(len(x['base']), bool)
    alerts = dict(base=x['base'], layer_near=x['alerts'][PRIMARY],
                  persistence=np.zeros_like(shared), noaa=np.zeros_like(shared))
    for i, w in enumerate(windows):
        row = seal['cases'][w['issue']]
        a = load(local_path(work/'samples', w['file']), row['analysis'])
        targets = load(local_path(work/'labels', w['file']), row['labels'])
        ix = x['issue'] == i
        valid, result = one(grid, cores['aux'], climate, a, targets, device, row, x['speed'][ix])
        shared[ix] = valid
        for k, mask in result.items():
            alerts[k][ix] = mask
        print(w['issue'], len(valid), int(valid.sum()), flush=True)
        memory(device)
    climate.verify_sources()
    rows = []
    for axis, label, ids in slices(x):
        selected = np.arange(len(shared))[ids]
        take = selected[shared[selected]]
        y = x['event'][take]
        for k, mask in alerts.items():
            rows.append(dict(axis=axis, label=label, model=k, total=len(selected), n=len(take),
                             events=int(y.sum()), issues=len(np.unique(x['issue'][take])), **counts(y, mask[take])))
    path = dest/'metrics.csv'
    write_csv(path, rows)
    atomic_json(dest/'support.json', dict(commit=revision(), climate=CLIMATE, issued=issued,
                                         n=int(shared.sum()), table=sha256(path), primary_gate=False,
                                         support=hash_bytes(shared.tobytes()).hexdigest(), **memory(device)))
    print('Controls', sha256(dest/'support.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'rank', 'stable', 'net', 'climate_dir'):
        parser.add_argument(key, type=Path)
    for key in ('weights', 'policy', 'issued'):
        parser.add_argument(key)
    run(**vars(parser.parse_args()))
