"""Issue six paired dynamical schemes from one sealed analysis. No test labels."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from global_weather.flow_core import FlowCore, prepare_flow
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import load, move
from scripts.energy_issuance import stamp
from scripts.flow72_calendar import PLAN as FLOW
from scripts.flow72_issue import check_inputs, save
from scripts.flow72_validate import evolve, read_choice, revision
from scripts.net72_issue import same_initial
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.strata72_calendar import PLAN, schedule
from scripts.strata72_train import ARMS, context, model, restore_epoch, verify_fit

VARIANTS = ('base', 'height', 'moving', 'joint', *ARMS)
METHODS = (*VARIANTS, 'persistence', 'noaa')


def build_models(cfg, grid, shared, parent, flow, root, lock, device):
    control = read_json(FLOW)
    choice = read_choice(flow, cfg['flow_choice'], control)
    if (choice['best'] != 'joint' or tuple(cfg['variants']) != METHODS
            or any(control[k] != cfg[k] for k in ('cache', 'selection', 'checkpoint'))):
        raise ValueError('Unexpected parent model')
    settings = dict(zip(control['factors'], control['variants']['joint'], strict=True))
    baseline = FlowCore(grid, shared, **settings)
    baseline.load_state_dict(parent.state_dict(), strict=True)
    models = {'base': baseline.to(device).eval()}
    for name in VARIANTS[1:]:
        net = model(grid, shared, cfg, parent, height=name != 'moving', moving=name != 'height')
        if name in ARMS:
            restore_epoch(net, root/'fit'/name, lock['selected'][name], lock['identity'], name)
            actual = net.amplitudes().detach().cpu().numpy()
            if not np.allclose(actual, lock['selected'][name]['amplitudes'], atol=1e-7, rtol=0):
                raise ValueError('Pressure gains changed')
        models[name] = net.eval()
    return models


@torch.no_grad()
def issue(root, net, flow, initial, choice):
    start = monotonic()
    cfg, meta, grid, shared, device, parent = context(net)
    lock = verify_fit(root, choice, cfg, device)
    subprocess.run(['git', 'diff', '--exit-code', lock['identity']['commit'], 'HEAD', '--', 'global_weather',
                    'scripts/anomaly_train.py', 'scripts/net72_train.py', 'scripts/strata72_train.py'], check=True)
    models = build_models(cfg, grid, shared, parent, flow, root, lock, device)
    analyses = pinned(root/'initial/index.json', initial)
    dates = check_inputs(cfg, analyses, meta, plan=PLAN, calendar=schedule)
    out = root/'issued'
    out.mkdir()
    cases, energy = {}, {}
    for t in dates:
        key = stamp(t, 'both')
        item = analyses['cases'][key]
        src, folder = root/'initial'/key, out/key
        a = load(src/'analysis.pt', item['field'])
        if utc(a['issue']) != t:
            raise ValueError('Wrong forecast cycle')
        a = move(prepare_flow(grid, a, models['base'].terrain), device)
        folder.mkdir()
        (folder/'noaa.npy').hardlink_to(verified(src/'noaa.npy', item['noaa']))
        files, diagnostics = dict(noaa=item['noaa']), {}
        for name, core in models.items():
            raw, diagnostics[name] = evolve(core, a, grid, physics=name in ('base', 'new'), indexed=name != 'base')
            if name == 'base':
                first = raw[:1].copy()
                files['persistence'] = save(folder, 'persistence', np.broadcast_to(first, raw.shape))
            else:
                same_initial(first, raw)
            files[name] = save(folder, name, raw)
            del raw
        cases[key] = dict(input_sites=item['sites'], files=files)
        energy[key] = diagnostics
        print(key, 'same_t0', len(item['sites']), round(monotonic()-start, 1), flush=True)
    atomic_json(out/'energy.json', energy)
    atomic_json(out/'issued.json', dict(plan=sha256(PLAN), commit=revision(), initial=initial,
                grid=grid.fingerprint, choice=choice, selection=choice, cache=cfg['cache'],
                control=cfg['flow_choice'], best='new', energy=sha256(out/'energy.json'), cases=cases,
                device=str(device), seconds=monotonic()-start, test_read=False))
    print('Issued', sha256(out/'issued.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'flow'):
        parser.add_argument(name, type=Path)
    parser.add_argument('initial')
    parser.add_argument('choice')
    issue(**vars(parser.parse_args()))
