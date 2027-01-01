"""Issue frozen STABLE72 winds and GRID72 probability fields without targets."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.flow_core import prepare_flow
from global_weather.grid import latlon
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.stable_exchange import evolve
from scripts.anomaly_train import HOUR, load, move
from scripts.energy_issuance import stamp
from scripts.exchange72_calendar import PLAN as EXCHANGE, schedule
from scripts.exchange72_issue import fuse
from scripts.flow72_issue import check_inputs, save
from scripts.flow72_validate import revision
from scripts.grid72_extract import archive
from scripts.grid72_fit import ALL, PLAN, choose, guard
from scripts.loss72_export import probabilities
from scripts.net72_issue import same_initial
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stable72_fit_risk import baseline
from scripts.stable72_train import models


def frozen(heads):
    record = pinned(PLAN.parent/'grid72/heads.json', heads)
    scores = record['validation']
    winner = choose(scores)
    if (record['plan'] != sha256(PLAN) or record['test_read'] is not False
            or record['receipt'] != sha256(PLAN.parent/'grid72/inputs/index.json')
            or set(record['models']) != set(ALL) or winner != record['selected']
            or record['validation_guard'] is not guard(scores[winner], scores['stable_map'])):
        raise ValueError('Unverified GRID72 fit or validation selection')
    return record


def calendar(parent, meta, spec, fresh, initial):
    if fresh:
        from scripts.grid72_fresh import PLAN as plan, schedule as dates
        original = None
    else:
        plan, dates = EXCHANGE, schedule
        verified(plan, spec['exchange_plan'])
        original = pinned(parent/'issued/issued.json', sha256(plan.parent/'exchange72/issued.json'))
        if original['initial'] != initial or original['test_read'] is not False:
            raise ValueError('Changed archive or input receipt')
    analyses = pinned(parent/'initial/index.json', initial)
    times = check_inputs(read_json(plan), analyses, meta, plan=plan, calendar=dates)
    if any(abs(t-utc(s)) <= 84*HOUR for t in times for s in
           pinned(PLAN.with_name('stable72.json'), spec['stable_plan'])['issues']):
        raise ValueError('Overlap with LOSS72')
    return times, analyses, original


@torch.no_grad()
def issue(root, stable, net, flow, parent, initial, heads, fresh=False):
    spec = read_json(PLAN)
    fitted = frozen(heads)
    cfg, meta, grid, shared, device = archive(net)
    core = models(stable, spec['choice'], cfg, grid, shared, device)['new']
    control = baseline(net, flow, cfg, grid, shared, device)
    times, analyses, original = calendar(parent, meta, spec, fresh, initial)
    terrain = shared['terrain'].cpu()
    cases, diagnostics = {}, {}
    out = root/'issued'
    out.mkdir()
    for t in times:
        key = stamp(t, 'both')
        src = analyses['cases'][key]
        folder = out/key
        folder.mkdir()
        a = load(parent/'initial'/key/'analysis.pt', src['field'])
        if utc(a['issue']) != t:
            raise ValueError('Shifted input clock')
        analysis = move(prepare_flow(grid, a, terrain), device)
        wind, diagnostic = evolve(core, analysis)
        thermal, _ = evolve(control, analysis)
        field, checks = fuse(wind, thermal, grid, terrain.numpy())
        base, _ = fuse(thermal, thermal, grid, terrain.numpy())
        same_initial(base, field)
        files = {}
        if original:
            other = original['cases'][key]
            archive_file = verified(parent/'issued'/key/'base.npy', other['files']['base'])
            recorded = np.load(archive_file, mmap_mode='r', allow_pickle=False)
            if other['input_sites'] != src['sites'] or not np.array_equal(base, recorded, equal_nan=True):
                raise ValueError('FLOW72 did not reproduce on the same analysis')
        else:
            files['base'] = save(folder, 'base', base)
            files['noaa'] = src['noaa']
            verified(parent/'initial'/key/'noaa.npy', src['noaa'])
        if not np.array_equal(np.isfinite(base), np.isfinite(field)):
            raise ValueError('Changed physical support')
        files['stable'] = save(folder, 'stable', field)
        for name in ('stable_map', fitted['selected']):
            p = probabilities(field, latlon(grid.xyz), t, fitted['models'][name])
            files[name] = save(folder, name, p)
        diagnostics[key] = dict(**diagnostic, **checks)
        cases[key] = dict(files=files, input_sites=src['sites'])
        print(key, checks, flush=True)
    atomic_json(out/'energy.json', diagnostics)
    atomic_json(out/'issued.json', dict(plan=sha256(PLAN), commit=revision(), grid=grid.fingerprint,
                parent=sha256(parent/'issued/issued.json') if original else None,
                initial=initial, heads=heads, choice=spec['choice'], fresh=fresh, device=str(device),
                cases=cases, energy=sha256(out/'energy.json'), test_read=False,
                retrospective=True, scientific_acceptance=False))
    print('Issued', sha256(out/'issued.json'))
    if device.type == 'cuda':
        print('Peak CUDA reserved bytes', torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'stable', 'net', 'flow', 'parent'):
        parser.add_argument(name, type=Path)
    parser.add_argument('initial')
    parser.add_argument('heads')
    parser.add_argument('--fresh', action='store_true')
    issue(**vars(parser.parse_args()))
