"""Fit probability of >=30 m/s from HIGH72 output. No 2026 analysis or evaluation inputs."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.flow_core import prepare_flow
from global_weather.high72_probability import fit, metrics, predict
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, digest, read_json, sha256
from global_weather.strata_extremes import prepare_pairs
from global_weather.wind_readout import frames_for_scoring
from scripts.anomaly_train import HOUR, PRESSURE, load_cache, move, scoring_support
from scripts.exchange72_targets import read_extra
from scripts.exchange72_train import extend, verify_files
from scripts.flow72_calendar import PLAN as FLOW
from scripts.flow72_validate import NET, read_choice, revision
from scripts.high72_calendar import PLAN, schedule
from scripts.high72_train import ARMS, model, selected_epochs
from scripts.prepare_qc_retraining import pinned
from scripts.strata72_train import context, identity, restore_epoch


def models(root, flow, choice, cfg, grid, shared, parent, device):
    spec = read_json(FLOW)
    control = read_choice(flow, cfg['flow_choice'], spec)
    if (control['best'] != 'joint' or spec['variants']['joint'] != [0., .125, .0625]
            or spec['factors'] != ['decay', 'tendency', 'advection']
            or any(cfg[k] != spec[k] for k in ('cache', 'selection', 'checkpoint'))):
        raise ValueError('Changed FLOW72 reference')
    lock = pinned(root/'fit/selected.json', choice)
    selected_epochs(lock, cfg)
    ident = identity(cfg, device, plan=PLAN)
    ident['commit'] = lock['identity']['commit']
    subprocess.run(['git', 'diff', '--exit-code', ident['commit'], 'HEAD', '--', 'global_weather',
                    'scripts/anomaly_train.py', 'scripts/net72_train.py', 'scripts/strata72_train.py',
                    'scripts/exchange72_train.py', 'scripts/exchange72_targets.py', 'scripts/high72_train.py',
                    'scripts/high72_calendar.py'], check=True)
    verify_files(root/'fit', lock, ident, ARMS)
    result = {}
    for name in ('base', 'full', 'upper', *ARMS):
        core = model(grid, shared, parent, 0. if name == 'base' else cfg['transfer'],
                     None if name in ('base', 'full') else cfg['upper_hpa'])
        if name in ARMS:
            restore_epoch(core, root/'fit'/name, lock['selected'][name], ident, name)
        result[name] = core.eval()
    return result


def features(issue, number, rows, pairs, winds, control, valid):
    """Match both trajectories to the same launch, pressure, time and location."""
    ix = pairs.indices.numpy()
    selected = valid[ix].all(axis=1)
    uv = winds[ix[selected]].astype(float)
    ref = control[ix[selected]].astype(float)
    metadata = [rows[i] for i in ix[selected, 0]]
    if not np.isfinite(ref).all() or not np.isfinite(uv).all():
        raise ValueError('Invalid matched forecast')
    n = len(uv)
    return dict(u=uv[:, 0], v=uv[:, 1], pa=np.array([r['pressure_pa'] for r in metadata]),
                lat=np.array([r['latitude'] for r in metadata]),
                hours=np.array([(utc(r['observed_at'])-issue)/HOUR for r in metadata]),
                year=np.full(n, issue.year), month=np.full(n, issue.month), issue=np.full(n, number),
                base=np.hypot(*ref.T) >= 30., event=pairs.event.numpy()[selected])


@torch.no_grad()
def one(grid, a, b, device, nets, number):
    issue = utc(a['issue'])
    rows = b['rows']
    pairs = prepare_pairs(rows, issue)
    a = move(prepare_flow(grid, a, nets['base'].terrain.cpu()), device)
    outputs = {}
    valid = np.ones(len(rows), bool)
    for name in ('base', 'new'):
        net = nets[name]
        state, delta = a['state'], a['delta']
        profiles = []
        for i in range(25):
            if i:
                state, delta = net.step(state, delta, a)
            profiles.append(net.decode(state, delta, a, i)[0])
        x = torch.stack(profiles)
        support = scoring_support(x, net.terrain, a, b)
        frames = frames_for_scoring(x, support, issue)
        pred, ok = predict_profiles_batched(frames, grid, PRESSURE, rows)
        outputs[name] = pred.cpu().numpy()
        valid &= ok.cpu().numpy()
    return features(issue, number, rows, pairs, outputs['new'], outputs['base'], valid)


def train(root, net, flow, exchange, choice):
    start = monotonic()
    out = root/'probability.json'
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    cfg, meta, grid, shared, device, parent = context(net, plan=PLAN, calendar=schedule)
    nets = models(root, flow, choice, cfg, grid, shared, parent, device)
    extra = read_extra(exchange, cfg['extra_index'])
    _, data = load_cache(net/'cache', cfg['cache'], read_json(NET), grid, historical=True, seasonal_plan=NET)
    if set(extra) != {utc(a['issue']) for a, _, _ in data['train']}:
        raise ValueError('Changed training dates')
    sets = {}
    for key in ('train', 'validation'):
        blocks = []
        for i, (a, b, _) in enumerate(data[key]):
            if key == 'train':
                b = extend(b, *extra[utc(a['issue'])], shared['std'])
            blocks.append(one(grid, a, b, device, nets, i))
            if not i or (i+1) % 30 == 0:
                print(key, i+1, round(monotonic()-start, 1), flush=True)
        sets[key] = {k: np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
    classifier = fit(sets['train'], sets['validation'])
    results = {k: metrics(x['event'], predict(classifier, x)) for k, x in sets.items()}
    atomic_json(out, dict(plan=sha256(PLAN), choice=choice, commit=revision(), test_read=False,
                          model=classifier, risk_model=digest(classifier), metrics=results,
                          seconds=monotonic()-start))
    print('Probability', sha256(out), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'net', 'flow', 'exchange'):
        parser.add_argument(key, type=Path)
    parser.add_argument('choice')
    train(**vars(parser.parse_args()))
