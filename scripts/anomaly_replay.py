"""Replay only the validation-selected weights. Seal every field before scoring."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.anomaly_core import AnomalyCore
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256, write_arrays
from scripts.anomaly_prepare import PLAN, encode
from scripts.anomaly_train import load, move, restore
from scripts.anomaly_verify import CONTROL, evaluate, _control
from scripts.energy_issuance import CASES, atmosphere, checked_load, stamp
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified


def selected_models(grid, shared, device, trained, digest, manifest):
    plan = read_json(PLAN)
    result = pinned(trained/'selected.json', digest)
    identity = result['identity']
    if (identity['plan'] != sha256(PLAN) or identity['manifest'] != manifest or
            identity['torch'] != str(torch.__version__) or identity['device'] != device.type or
            set(result['selected']) != set(plan['variants']) or result['test_targets_read'] is not False):
        raise ValueError('Mismatched selection receipt')
    models = {}
    for name,entry in result['selected'].items():
        history = read_json(trained/name/'history.json')
        if ([e['epoch'] for e in history] != list(range(1,plan['epochs']+1))
                or entry != min(history,key=lambda e:e['validation']['objective'])):
            raise ValueError('Wrong validation epoch')
        checkpoint = load(trained/name/entry['file'],entry['sha256'])
        if checkpoint['identity'] != identity or checkpoint['variant'] != name or checkpoint['epoch'] != entry['epoch']:
            raise ValueError('Changed weights')
        model = AnomalyCore(grid,shared,plan['variants'][name][0])
        restore(model,checkpoint['parameters'])
        models[name] = model.to(device).eval()
    return models


@torch.no_grad()
def issue_all(model, climate, prior, nets, digest, output):
    inventory, _ = _control(prior)
    cases = {}
    for issue,arm in CASES:
        key = stamp(issue,arm)
        folder = output/key
        folder.mkdir()
        source = prior/'issued'/key
        inputs = read_arrays(verified(source/'surface.npz',inventory[key]['surface.npz']))
        history = read_json(verified(source/'profiles.json',inventory[key]['profiles.json']))
        if (arm == 'cold') != (not history and not inputs['surface_mask'].any()):
            raise ValueError('Wrong observation arm')
        if arm == 'cold':
            if np.any(inputs['surface']):
                raise ValueError('Unexpected values in withdrawn station arm')
            donor = stamp(issue,'both')
            files = inventory[donor]
            saved = prior/'issued'/donor
            inputs = read_arrays(verified(saved/'surface.npz',files['surface.npz']))
            history = read_json(verified(saved/'profiles.json',files['profiles.json']))
        a = move(encode(model, climate, issue, inputs['surface'], inputs['surface_mask'], history, arm=arm),
                 model.xyz.device)
        cases[key] = {}
        for name, net in nets.items():
            frames, stations, energy = zip(*net.rollout(a),strict=True)
            raw = torch.stack(frames).cpu().numpy()
            st = torch.stack(stations).cpu().numpy()
            kinetic = torch.stack(energy).cpu().numpy()
            if (not a['covered'].any(1).all() or len(raw) != 25 or not np.isfinite(st).all() or not np.isfinite(kinetic).all()
                    or (raw[..., 0]<=0).any() or (raw[..., 1]>=1).any()):
                raise FloatingPointError('Forecast outside physical domain')
            growth = float(np.max(np.diff(kinetic,axis=0)/np.maximum(kinetic[:-1],1.)))
            if net.controlled and growth > 1.e-6:
                raise FloatingPointError('Level energy increase')
            path = folder/(name+'.npz')
            write_arrays(path,profiles=atmosphere(model,raw),stations=np.where(a['covered'].cpu().numpy(),st,np.nan))
            cases[key][name] = dict(sha256=sha256(path), anomaly_j=kinetic.sum(-1).tolist(), max_relative_gain=growth)
            print('Issued',key,name,growth,flush=True)
    atomic_json(output/'issued.json',dict(cases=cases, selected=digest, prior=CONTROL, targets_read=False,
                sealed=datetime.now(timezone.utc).isoformat(),
                commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    print('Sealed',sha256(output/'issued.json'),flush=True)


def run(training,wp,additional,root,prior,trained,output,digest):
    output.mkdir(exist_ok=False)
    model,data,climate,archive = checked_load(training,wp,additional)
    cache = root/'cache'
    manifest = sha256(cache/'manifest.json')
    meta = pinned(cache/'manifest.json',manifest)
    if (meta['grid'] != model.grid.fingerprint or meta['config'] != sha256(PLAN)
            or meta['encoder'] != model.frozen_checkpoint_sha256 or meta['data'] != data.fingerprint
            or meta['climate'] != model.climatology.fingerprint or meta['terrain'] != model.static_fingerprint):
        raise ValueError('Analysis source changed')
    shared = load(cache/'shared.pt',meta['shared'])
    if digest == '-':
        print('Awaiting training digest',flush=True)
        digest = input().strip()
    nets = selected_models(model.grid, shared, model.xyz.device, trained, digest, manifest)
    issue_all(model,climate,prior,nets,digest,output)
    receipt = sha256(output/'issued.json')
    issued = pinned(output/'issued.json',receipt)
    for key,case in issued['cases'].items():
        for name,d in case.items():
            verified(output/key/(name+'.npz'),d['sha256'])
    result = evaluate(model, data, climate, archive, prior, output, candidates=tuple(nets))
    data.verify()
    model.climatology.verify_sources()
    verified(output/'issued.json',receipt)
    for key,case in result.pop('cases').items():
        atomic_json(output/key/'score.json',case)
    result.update(receipt=receipt, scores={k:sha256(output/k/'score.json') for k in issued['cases']})
    atomic_json(output/'summary.json',result)
    print('Final',sha256(output/'summary.json'),flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    for name in ('training','wp','additional','root','prior','trained','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('digest')
    run(**vars(parser.parse_args()))
