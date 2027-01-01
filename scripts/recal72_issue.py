"""Issue RECAL72 on 22 archived analyses. No test observations are opened here."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import disk_usage

import numpy as np
import torch

from global_weather.flow_core import prepare_flow
from global_weather.grid import latlon
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.stable_exchange import evolve
from scripts.anomaly_train import load, move
from scripts.energy_issuance import stamp
from scripts.exchange72_issue import fuse
from scripts.flow72_issue import IDENTITY, save
from scripts.flow72_validate import revision
from scripts.loss72_export import probabilities
from scripts.net72_issue import same_initial
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_calibrate import apply
from scripts.recal72_train import PLAN, STABLE, load_core
from scripts.season72_verify import _fields
from scripts.stable72_fit_risk import baseline

CALENDARS = {'exchange': 'exchange72', 'late': 'grid72_fresh', 'high': 'high72'}
SEALS = {'exchange': 'grid72', 'late': 'grid72/late', 'high': 'stable72'}


def frozen(root, thresholds):
    plan = read_json(PLAN)
    cuts = pinned(root/'thresholds.json', thresholds)
    cal = pinned(root/'calibration.json', cuts['calibration'])
    prob = pinned(PLAN.parent/'stable72/probability.json', plan['probability'])
    if (any(r['test_read'] is not False or r['plan'] != sha256(PLAN) for r in (cuts, cal))
            or cuts['thresholds']['stable'] != prob['model']['threshold']
            or cal['probability'] != plan['probability'] or cal['validation_targets_read'] is not False):
        raise ValueError('Unsealed calibration or validation')
    return cuts, cal, prob['model']


def source(cohort, parent, original, grid, meta):
    plan = read_json(PLAN)
    calendar = PLAN.with_name(CALENDARS[cohort]+'.json')
    times = list(map(utc, read_json(calendar)['issues']))
    ref = PLAN.parent/SEALS[cohort]/'issued/issued.json'
    prior = pinned(original/'issued/issued.json', sha256(ref))
    init = pinned(parent/'initial/index.json', prior['initial'])
    keys = {stamp(t, 'both') for t in times}
    if (prior['grid'] != grid.fingerprint or prior['choice'] != plan['choice']
            or init['plan'] != sha256(calendar) or any(meta[k] != init['parent'][k] for k in IDENTITY)
            or any(set(r['cases']) != keys or r['test_read'] is not False for r in (init, prior))):
        raise ValueError('Changed grid, analysis, calendar or baseline')
    return times, init, prior


def check_field(field, old):
    same_initial(old, field)
    if (np.isinf(field).any() or not np.array_equal(np.isfinite(field), np.isfinite(old))
            or any(not np.array_equal(field[..., i], old[..., i], equal_nan=True) for i in (0, 1, 4))):
        raise ValueError('Changed support or thermal reference')


@torch.no_grad()
def issue(root, stable, net, flow, archive, exchange, high, thresholds):
    cuts, cal, model = frozen(root, thresholds)
    core, grid, shared, device = load_core(root, stable, net, cuts['selection'])
    cfg = pinned(STABLE, read_json(PLAN)['stable_plan'])
    control = baseline(net, flow, cfg, grid, shared, device)
    meta = pinned(net/'cache/manifest.json', cfg['cache'])
    terrain = shared['terrain'].cpu()
    out = root/'issued'
    out.mkdir()
    cases = {}
    for cohort, parent, original in [('exchange', exchange, archive), ('high', high, stable),
                                      ('late', archive/'late', archive/'late')]:
        times, init, previous = source(cohort, parent, original, grid, meta)
        wide = cohort == 'high'
        name = 'new' if wide else 'stable'
        for t in times:
            if disk_usage(root).free < 1024**3:
                raise OSError('Insufficient archive space')
            key = stamp(t, 'both')
            case, src = previous['cases'][key], init['cases'][key]
            folder = out/key
            folder.mkdir()
            a = (load(parent/'initial'/key/'wide.pt', src['wide']) if wide
                 else load(parent/'initial'/key/'analysis.pt', src['field']))
            if utc(a['issue']) != t or src['sites'] != case['input_sites']:
                raise ValueError('Analysis time or sites changed')
            x = move(prepare_flow(grid, a, terrain), device)
            wind, budget = evolve(core, x)
            thermal, _ = evolve(control, x)
            field, diag = fuse(wind, thermal, grid, terrain.numpy())
            old = _fields(original/'issued'/key, case, grid, (name,))[name]
            check_field(field, old)
            raw = probabilities(field, latlon(grid.xyz), t, model)
            risk = apply(raw, t, cal['seasonal'])
            if not np.array_equal(np.isfinite(raw), np.isfinite(risk)):
                raise ValueError('Changed probability mask')
            files = dict(new=save(folder, 'new', field), seasonal=save(folder, 'seasonal', risk))
            cases[key] = dict(cohort=cohort, initial=previous['initial'], reference=case['files'][name],
                              input_sites=src['sites'], files=files, physics=diag, exchange=budget)
            print(key, cohort, diag, flush=True)
    if len(cases) != 22:
        raise ValueError('Missing forecasts')
    atomic_json(out/'issued.json', dict(plan=sha256(PLAN), commit=revision(), grid=grid.fingerprint,
                thresholds=thresholds, selection=cuts['selection'], calibration=cuts['calibration'],
                test_read=False, retrospective=True, cases=cases, device=str(device),
                peak_reserved=torch.cuda.max_memory_reserved() if device.type == 'cuda' else 0))
    print('Issued', sha256(out/'issued.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'stable', 'net', 'flow', 'archive', 'exchange', 'high'):
        parser.add_argument(key, type=Path)
    parser.add_argument('thresholds')
    issue(**vars(parser.parse_args()))
