"""Issue separated fields. Each parameter set runs from the same observation analysis."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from global_weather.exchange_diagnostics import exchange_diagnostics
from global_weather.flow_core import prepare_flow
from global_weather.joint_forecast_physics import apply_forecast_physics
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import load, move
from scripts.energy_issuance import stamp
from scripts.exchange72_calendar import PLAN, schedule
from scripts.exchange72_train import ARMS, model, selected_epochs, verify_files
from scripts.flow72_calendar import PLAN as FLOW
from scripts.flow72_issue import check_inputs, save
from scripts.flow72_validate import read_choice, revision
from scripts.net72_issue import same_initial
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.strata72_train import context, identity, restore_epoch

# Ordered (wind, thermodynamics) model IDs. Only the fusion feeds diagnostic omega.
PAIR = dict(base=('base', 'base'), flux=('flux', 'base'), wind=('wind', 'base'),
            thermal=('base', 'thermal'), standard=('wind', 'thermal'), new=('expanded', 'thermal'))
VARIANTS = tuple(PAIR)
METHODS = (*VARIANTS, 'persistence', 'noaa')


def build_models(root, flow, cfg, grid, shared, parent, device, choice):
    spec = read_json(FLOW)
    control = read_choice(flow, cfg['flow_choice'], spec)
    if (control['best'] != 'joint' or spec['variants']['joint'] != [0., .125, .0625]
            or spec['factors'] != ['decay', 'tendency', 'advection'] or tuple(cfg['variants']) != METHODS
            or any(cfg[k] != spec[k] for k in ('cache', 'selection', 'checkpoint'))):
        raise ValueError('Changed FLOW72 reference')
    lock = pinned(root/'fit/selected.json', choice)
    selected_epochs(lock, cfg)
    ident = identity(cfg, device, plan=PLAN)
    ident['commit'] = lock['identity']['commit']
    subprocess.run(['git', 'diff', '--exit-code', ident['commit'], 'HEAD', '--', 'global_weather',
                    'scripts/anomaly_train.py', 'scripts/net72_train.py', 'scripts/strata72_train.py',
                    'scripts/exchange72_train.py', 'scripts/exchange72_targets.py'], check=True)
    verify_files(root/'fit', lock, ident, ARMS)
    original = pinned(root/'fit/original.json', lock['original'])
    verify_files(root/'fit', original, ident, ARMS[:2])
    verified(root/'extra/index.json', lock['extra'])
    models = {}
    for name in ('base', 'flux', *ARMS):
        core = model(grid, shared, parent, 0. if name in ('base', 'thermal') else cfg['transfer'])
        if name in ARMS:
            restore_epoch(core, root/'fit'/name, lock['selected'][name], ident, name)
        models[name] = core.eval()
    return models


def evolve(net, analysis):
    state, d = analysis['state'], analysis['delta']
    winds, regulated, profiles = [d[..., 2:4]], [], []
    for i in range(25):
        if i:
            state, d, pre = net.advance(state, d, analysis)
            regulated.append(pre)
            winds.append(d[..., 2:4])
        profiles.append(net.decode(state, d, analysis, i)[0])
    x = torch.stack(profiles).cpu().numpy()
    if (not np.isfinite(x[..., :5]).all() or (x[..., 0] <= 0).any()
            or (x[..., 1] < 0).any() or (x[..., 1] >= 1).any()):
        raise FloatingPointError('Invalid trajectory')
    return x, exchange_diagnostics(net.supported_mass(analysis), winds, regulated, net.fraction,
                                   upper_hpa=getattr(net, 'upper_hpa', None))


def fuse(wind, thermal, grid, terrain):
    # Keep the hydrostatically reconciled T, q, Phi from one trajectory.
    # Always rebuild terrain support and pressure velocity on the final combined field.
    merged = thermal.copy()
    merged[..., 2:4] = wind[..., 2:4]
    merged[..., 5] = np.nan
    field, _, diag = apply_forecast_physics(merged, np.isfinite(merged), grid, terrain, copy=False)
    return field, dict(hydrostatic=diag['hydrostatic_residual'], continuity=diag['continuity_residual'],
                       max_abs_omega=float(np.nanmax(np.abs(field[1:, ..., 5]))),
                       wind_peak=float(np.nanmax(np.hypot(field[..., 2], field[..., 3]))))


@torch.no_grad()
def issue(root, net, flow, initial, choice):
    start = monotonic()
    cfg, meta, grid, shared, device, parent = context(net, plan=PLAN, calendar=schedule)
    models = build_models(root, flow, cfg, grid, shared, parent, device, choice)
    terrain = parent.terrain.cpu().numpy()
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
        a = move(prepare_flow(grid, a, parent.terrain.cpu()), device)
        folder.mkdir()
        (folder/'noaa.npy').hardlink_to(verified(src/'noaa.npy', item['noaa']))
        files, diagnostics = dict(noaa=item['noaa']), {}
        paths = {name: evolve(core, a) for name, core in models.items()}
        for name, (w, th) in PAIR.items():
            raw, physics = fuse(paths[w][0], paths[th][0], grid, terrain)
            diagnostics[name] = dict(**paths[w][1], **physics)
            if name == 'base':
                first = raw[:1].copy()
                files['persistence'] = save(folder, 'persistence', np.broadcast_to(first, raw.shape))
            else:
                same_initial(first, raw)
            files[name] = save(folder, name, raw)
        del paths
        cases[key] = dict(input_sites=item['sites'], files=files)
        energy[key] = diagnostics
        print(key, 'same_t0', len(item['sites']), round(monotonic()-start, 1), flush=True)
    atomic_json(out/'energy.json', energy)
    atomic_json(out/'issued.json', dict(plan=sha256(PLAN), commit=revision(), initial=initial,
                grid=grid.fingerprint, choice=choice, selection=choice, cache=cfg['cache'],
                control=cfg['flow_choice'], best='new', energy=sha256(out/'energy.json'), cases=cases,
                device=str(device), seconds=monotonic()-start, test_read=False, components=PAIR))
    print('Issued', sha256(out/'issued.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'flow'):
        parser.add_argument(name, type=Path)
    parser.add_argument('initial')
    parser.add_argument('choice')
    issue(**vars(parser.parse_args()))
