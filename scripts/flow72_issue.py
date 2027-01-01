"""Forecast frozen FLOW72 variants from sealed analysis fields without test labels."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from global_weather.flow_core import prepare_flow
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, sha256
from scripts.anomaly_train import load, move
from scripts.energy_issuance import stamp
from scripts.flow72_calendar import PLAN, schedule
from scripts.flow72_validate import evolve, read_choice, revision, setup
from scripts.net72_issue import same_initial
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified

VARIANTS = ('base', 'fixed', 'decay', 'tendency', 'transport', 'full', 'new')
METHODS = (*VARIANTS, 'persistence', 'noaa')
IDENTITY = ('norms', 'station_norms', 'torch', 'grid', 'terrain', 'encoder', 'shared', 'climate')


def check_inputs(cfg, initial, meta, *, plan=PLAN, calendar=schedule):
    dates, _ = calendar(cfg)
    if (initial['plan'] != sha256(plan) or initial['test_read'] is not False
            or set(initial['cases']) != {stamp(t, 'both') for t in dates}
            or any(meta[k] != initial['parent'][k] for k in IDENTITY)
            or any(not c['sites'] or not c['station_values'] for c in initial['cases'].values())):
        raise ValueError('Wrong FLOW72 analysis, context or dates')
    return dates


def save(folder, name, raw):
    f = folder/(name+'.npy')
    with f.open('xb') as dest:
        np.save(dest, raw, allow_pickle=False)
    return sha256(f)


@torch.no_grad()
def issue(root, net, initial, choice):
    start = monotonic()
    cfg, meta, grid, models, device = setup(net)
    selection = read_choice(root, choice, cfg)
    subprocess.run(['git', 'diff', '--exit-code', selection['commit'], 'HEAD', '--',
                    'global_weather', 'scripts/flow72_validate.py', 'scripts/anomaly_train.py',
                    'scripts/net72_train.py', 'scripts/net72_issue.py'], check=True)
    analyses = pinned(root/'initial/index.json', initial)
    dates = check_inputs(cfg, analyses, meta)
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
        for name in VARIANTS:
            model = models[selection['best'] if name == 'new' else name]
            raw, diagnostics[name] = evolve(model, a, grid, physics=name in ('base', 'new'))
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
                grid=grid.fingerprint, choice=choice, selection=cfg['selection'], cache=cfg['cache'],
                best=selection['best'], energy=sha256(out/'energy.json'), cases=cases,
                device=str(device), seconds=monotonic()-start, test_read=False))
    print('Issued', sha256(out/'issued.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net'):
        parser.add_argument(name, type=Path)
    parser.add_argument('initial')
    parser.add_argument('choice')
    issue(**vars(parser.parse_args()))
