"""METEO72 issuance. Never access future station values or profile targets."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.anomaly_transport import TransportCore, prepare
from global_weather.joint_forecast_physics import apply_forecast_physics, G0
from global_weather.joint_monthly_verification import _climate_frame
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_prepare import PLAN, encode
from scripts.anomaly_replay import selected_models
from scripts.anomaly_train import load, move, restore
from scripts.energy_issuance import LEADS, checked_load, inputs_for, stamp
from scripts.prepare_qc_retraining import HOUR, pinned
from scripts.prepare_wind_tail import Replay, calendar
from scripts.station_long import MANIFEST, SELECTION

SPEC = Path('experiments/measured-profile-scale/meteo72.json')
ARMS = ('both', 'cold', 'stations', 'sondes')
METHODS = (*ARMS, 'tail', 'noaa')


def selected(folder, digest, model, shared):
    meta = pinned(folder/'selected.json', digest)
    ident = meta['identity']
    if (meta['test_targets_read'] is not False or ident['transport'] != sha256(SPEC)
            or ident['manifest'] != MANIFEST or ident['plan'] != sha256(PLAN)
            or ident['torch'] != str(torch.__version__) or ident['device'] != model.xyz.device.type):
        raise ValueError('Incompatible selection')
    history = read_json(folder/'transport/history.json')
    row = meta['selected']['transport']
    if ([h['epoch'] for h in history] != list(range(1, read_json(PLAN)['epochs']+1))
            or row != min(history, key=lambda x:x['validation']['objective'])
            or row['file'] != f"epoch-{row['epoch']:03d}.pt"):
        raise ValueError('Invalid validation choice')
    checkpoint = load(folder/'transport'/row['file'], row['sha256'])
    if (checkpoint['identity'] != ident or checkpoint['variant'] != 'transport'
            or checkpoint['epoch'] != row['epoch']):
        raise ValueError('Checkpoint mismatch')
    net = TransportCore(model.grid, shared)
    restore(net, checkpoint['parameters'])
    return net.to(model.xyz.device).eval()


def fields(net, state, model, main):
    trajectory = list(net.rollout(move(state, model.xyz.device)))
    raw = torch.stack([f for f, _, _ in trajectory]).cpu().numpy()
    energy = torch.stack([e for _, _, e in trajectory]).cpu().numpy()
    if (raw.shape != (25, model.grid.n_cells, 37, 6) or not np.isfinite(raw[..., :5]).all()
            or np.isfinite(raw[..., 5]).any() or (raw[..., 0] <= 0).any()
            or (raw[..., 1] < 0).any() or (raw[..., 1] >= 1).any()
            or not np.isfinite(energy).all() or (np.diff(energy, axis=0) > 1e-6*np.maximum(energy[:-1], 1)).any()):
        raise ValueError('Invalid field or energy growth')
    terrain = model.terrain_elevation_m.cpu().numpy()
    if not main:
        raw[raw[..., 4] < terrain[:, None]*G0] = np.nan
        return raw, {}
    raw, _, stats = apply_forecast_physics(raw, np.isfinite(raw), model.grid, terrain, copy=False)
    omega = raw[1:, ..., 5]
    return raw, dict(continuity=stats['continuity_residual'], hydrostatic=stats['hydrostatic_residual'],
                     wind_peak=float(np.nanmax(np.hypot(raw[..., 2], raw[..., 3]))),
                     omega_counts=np.isfinite(omega).sum((0, 1)).tolist(),
                     max_abs_omega=float(np.nanmax(np.abs(omega))))


@torch.no_grad()
def run(training, wp, additional, prior, root, digest):
    output = root/'issued'
    output.mkdir(exist_ok=False)
    model, data, climate, archive = checked_load(training, wp, additional)
    cache = prior/'cache'
    meta = pinned(cache/'manifest.json', MANIFEST)
    if (meta['grid'] != model.grid.fingerprint or meta['encoder'] != model.frozen_checkpoint_sha256
            or meta['data'] != data.fingerprint or meta['climate'] != model.climatology.fingerprint
            or meta['terrain'] != model.static_fingerprint or meta['config'] != sha256(PLAN)):
        raise ValueError('Incompatible training cache')
    shared = load(cache/'shared.pt', meta['shared'])
    tail = selected_models(model.grid, shared, model.xyz.device, prior/'train', SELECTION, MANIFEST)['tail']
    net = selected(root/'transport', digest, model, shared)
    replay = Replay(data, archive)
    cases = {}
    np.save(output/'xyz.npy', model.grid.xyz, allow_pickle=False)
    for t in calendar():
        key = stamp(t, 'both')
        folder = output/key
        folder.mkdir()
        raw, mask, rows = inputs_for(wp, model, replay, t, 'both')
        record = dict(inputs=len(rows), station_values=int(mask.sum()), files={})
        def save(name, field):
            fn = folder/(name+'.npy')
            with fn.open('xb') as f:
                np.save(f, field, allow_pickle=False)
            record['files'][name] = sha256(fn)
        ref = [_climate_frame(model, t+int(h)*HOUR) for h in LEADS]
        save('noaa', np.stack([np.where(f.profile_variable_mask.numpy(), f.profiles.numpy(), np.nan) for f in ref]))
        for arm in ARMS:
            a = encode(model, climate, t, raw, mask, rows, arm=arm)
            if arm == 'both':
                save('tail', fields(tail, a, model, False)[0])
                record['innovations'] = a['counts']
            field, stats = fields(net, prepare(model.grid, a, shared['terrain']), model, arm == 'both')
            save(arm, field)
            if stats:
                record.update(stats)
        cases[key] = record
        atomic_json(folder/'receipt.json', record)
        print(key, record['wind_peak'], record['max_abs_omega'], flush=True)
    replay.history.verify()
    model.climatology.verify_sources()
    atomic_json(output/'issued.json', dict(cases=cases, grid=meta['grid'], xyz=sha256(output/'xyz.npy'),
                data=meta['data'], selected=digest, test_read=False, plan=sha256(SPEC),
                commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()))
    print('Sealed',sha256(output/'issued.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('training','wp','additional','prior','root'):
        parser.add_argument(name, type=Path)
    parser.add_argument('digest')
    run(**vars(parser.parse_args()))
