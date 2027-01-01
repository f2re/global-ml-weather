"""Issue HIGH72 with two sealed analyses, fixed thermal control and validated alerts."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from global_weather.flow_core import prepare_flow
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, digest, sha256
from scripts.anomaly_train import load, move
from scripts.energy_issuance import stamp
from scripts.exchange72_issue import evolve, fuse
from scripts.flow72_issue import check_inputs, save
from scripts.flow72_validate import revision
from scripts.high72_calendar import PLAN, schedule
from scripts.high72_fit_risk import models
from scripts.net72_issue import same_initial
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.strata72_train import context

ORIGINAL = ('base', 'full', 'upper')
EXTENDED = ('wide', 'standard', 'new')
METHODS = (*ORIGINAL, *EXTENDED, 'persistence', 'noaa')
PAIR = {k: ('upper' if k == 'wide' else k, 'base') for k in ORIGINAL + EXTENDED}


def risk_receipt(root, probability, choice):
    prob = pinned(root/'probability.json', probability)
    if (prob['choice'] != choice or prob['plan'] != sha256(PLAN) or prob['test_read'] is not False
            or prob['risk_model'] != digest(prob['model']) or not 0 <= prob['model']['threshold'] <= 1):
        raise ValueError('Invalid probability model or validation threshold')
    return prob


def issue_group(names, a, nets, grid, terrain, folder):
    """Check a common initial field inside each network, allowing a measured analysis effect."""
    thermal, stats = evolve(nets['base'], a)
    files, diagnostics = {}, {}
    for i, name in enumerate(names):
        w = PAIR[name][0]
        wind, budget = (thermal, stats) if w == 'base' else evolve(nets[w], a)
        raw, physics = fuse(wind, thermal, grid, terrain)
        diagnostics[name] = dict(**budget, **physics)
        if not i:
            first = raw[:1].copy()
            if name == 'base':
                files['persistence'] = save(folder, 'persistence', np.broadcast_to(first, raw.shape))
        else:
            same_initial(first, raw)
        files[name] = save(folder, name, raw)
    return files, diagnostics


@torch.no_grad()
def issue(root, net, flow, initial, choice, probability):
    start = monotonic()
    cfg, meta, grid, shared, device, parent = context(net, plan=PLAN, calendar=schedule)
    prob = risk_receipt(root, probability, choice)
    nets = models(root, flow, choice, cfg, grid, shared, parent, device)
    terrain = parent.terrain.cpu().numpy()
    analyses = pinned(root/'initial/index.json', initial)
    dates = check_inputs(cfg, analyses, meta, plan=PLAN, calendar=schedule)
    pinned(root/'stations/index.json', analyses['supplemental'])
    if tuple(cfg['variants']) != METHODS:
        raise ValueError('Unexpected comparison arms')
    out = root/'issued'
    out.mkdir()
    cases, energy = {}, {}
    for t in dates:
        key = stamp(t, 'both')
        item = analyses['cases'][key]
        src, folder = root/'initial'/key, out/key
        folder.mkdir()
        (folder/'noaa.npy').hardlink_to(verified(src/'noaa.npy', item['noaa']))
        files, diagnostics = dict(noaa=item['noaa']), {}
        for names, source, pin in ((ORIGINAL, 'analysis.pt', 'field'), (EXTENDED, 'wide.pt', 'wide')):
            a = load(src/source, item[pin])
            if utc(a['issue']) != t:
                raise ValueError('Wrong forecast cycle')
            a = move(prepare_flow(grid, a, parent.terrain.cpu()), device)
            values, diag = issue_group(names, a, nets, grid, terrain, folder)
            files.update(values)
            diagnostics.update(diag)
        cases[key] = dict(input_sites=item['sites'], files=files)
        energy[key] = diagnostics
        print(key, 'added', item['added'], round(monotonic()-start, 1), flush=True)
    atomic_json(out/'energy.json', energy)
    atomic_json(out/'issued.json', dict(plan=sha256(PLAN), commit=revision(), initial=initial,
                grid=grid.fingerprint, choice=choice, selection=choice, cache=cfg['cache'],
                control=cfg['flow_choice'], best='new', energy=sha256(out/'energy.json'), cases=cases,
                probability=probability, risk_model=prob['risk_model'], threshold=prob['model']['threshold'],
                device=str(device), seconds=monotonic()-start, test_read=False, components=PAIR, extended=EXTENDED))
    print('Issued', sha256(out/'issued.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'flow'):
        parser.add_argument(name, type=Path)
    for name in ('initial', 'choice', 'probability'):
        parser.add_argument(name)
    issue(**vars(parser.parse_args()))
