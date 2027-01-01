"""Matched fresh wind fits and an independent auxiliary forecaster for STABLE72."""
from argparse import ArgumentParser
from collections import Counter
import math
import subprocess
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from global_weather.exchange_core import ExchangeCore
from global_weather.stable_exchange import StableCore
from global_weather.stable_weighting import effective_size, epoch_order, weights
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import load_cache, params, window, HOUR
from scripts.exchange72_targets import read_extra
from scripts.exchange72_train import prepare, verify_files
from scripts.flow72_validate import NET
from scripts.high72_calendar import PLAN as HIGH, schedule
from scripts.prepare_qc_retraining import pinned
from scripts.net72_train import SHARED
from scripts.season72_history import times
from scripts.strata72_train import choose, context, identity, optimizer, restore_epoch, summarize

PLAN = HIGH.with_name('stable72.json')
ARMS = ('aux', 'fixed', 'standard', 'new')


def archive(net):
    cfg, meta, grid, shared, device, _ = context(net, plan=PLAN, calendar=schedule, initialize=False)
    if (sha256(HIGH) != cfg['high_plan'] or cfg['issues'] != read_json(HIGH)['issues']
            or cfg['batch'] != 4 or cfg['epochs'] != 2):
        raise ValueError('Different replay or optimizer schedule')
    return cfg, meta, grid, shared, device


def initial(cfg, device):
    ident = identity(cfg, device, plan=PLAN)
    del ident['selection'], ident['checkpoint']
    return dict(ident, shared=SHARED)


def subset(dates, arm):
    """Global archive indices. Keep every historical release out of the auxiliary optimizer."""
    old = {d for d in dates if d.year < 2023}
    recent = [i for i, d in enumerate(dates) if d.year in (2023, 2024)]
    if (len(set(dates)) != 240 or len(dates) != 240 or old != set(times()) or len(recent) != 168
            or arm not in ARMS or min(dates[i] for i in recent) - max(old) <= 84*HOUR):
        raise ValueError('Invalid historical or modern split')
    idx = np.array(recent if arm == 'aux' else range(240))
    w = weights([dates[i] for i in idx]) if arm in ('aux', 'new') else np.ones(len(idx))
    return idx, w


def model(grid, shared, cfg, device, arm):
    cls = ExchangeCore if arm == 'fixed' else StableCore
    return cls(grid, shared, cfg['transfer'], upper_hpa=cfg['upper_hpa']).to(device)


def models(root, choice, cfg, grid, shared, device):
    lock = pinned(root/'fit/selected.json', choice)
    selected_epochs(lock, cfg)
    ident = initial(cfg, device)
    ident['commit'] = lock['identity']['commit']
    subprocess.run(['git', 'diff', '--exit-code', ident['commit'], 'HEAD', '--', 'global_weather',
                    'scripts/anomaly_train.py', 'scripts/net72_train.py', 'scripts/strata72_train.py',
                    'scripts/exchange72_train.py', 'scripts/exchange72_targets.py', 'scripts/stable72_train.py',
                    'scripts/high72_calendar.py'], check=True)
    verify_files(root/'fit', lock, ident, ARMS)
    result = {}
    for arm in ARMS:
        core = model(grid, shared, cfg, device, arm)
        restore_epoch(core, root/'fit'/arm, lock['selected'][arm], ident, arm)
        result[arm] = core.eval()
    return result


def selected_epochs(choice, cfg):
    ident = choice['identity']
    if (ident['plan'] != sha256(PLAN) or ident['manifest'] != cfg['cache']
            or ident['shared'] != SHARED
            or choice['test_targets_read'] is not False or choice['extra'] != cfg['extra_index']
            or any(set(choice[k]) != set(ARMS) for k in ('selected', 'history', 'gradients'))):
        raise ValueError('Changed STABLE72 provenance')
    dates = list(map(utc, choice['dates']))
    reference = choice['history']['standard'][0]['validation']['by_lead']
    for arm in ARMS:
        h = choice['history'][arm]
        if choose(h, cfg['epochs']) != choice['selected'][arm]:
            raise ValueError('Incorrect epoch')
        rng = np.random.default_rng(cfg['seed'])
        idx, w = subset(dates, arm)
        for row in h:
            seq = epoch_order(rng.permutation(len(idx)), len(idx))
            expected_order = idx[seq]
            if (row['order'] != expected_order.tolist() or row['validation']['by_lead'] != reference
                    or row['weights'] != w[seq].tolist() or row['updates']*cfg['batch'] != len(idx)
                    or row['upper_hpa'] != cfg['upper_hpa'] or row['fraction'] != cfg['transfer']):
                raise ValueError('Altered selection or validation mask')
            for split in ('train', 'validation'):
                r = row[split]
                expected = r['profile'] + .5*r['station'] + cfg['tail']*r['tail'] + cfg['extra']*r['extra']
                if not math.isclose(expected, r['objective'], abs_tol=2e-7, rel_tol=2e-6):
                    raise ValueError('Invalid objective')
    return {k: choice['selected'][k]['epoch'] for k in ARMS}


def train(net, root, exchange):
    output = root/'fit'
    cfg, meta, grid, shared, device = archive(net)
    ident = initial(cfg, device)
    output.mkdir()
    history, chosen, gradients = {}, {}, {}
    extra = read_extra(exchange, cfg['extra_index'])
    print('Load', ident, flush=True)
    _, data = load_cache(net/'cache', cfg['cache'], read_json(NET), grid, historical=True, seasonal_plan=NET)
    inputs = prepare(grid, shared, data, extra)
    del data, extra
    print('Ready', {k: len(v) for k, v in inputs.items()}, flush=True)
    dates = [utc(item[0]['issue']) for item, _ in inputs['train']]
    for arm in ARMS:
        folder = output/arm
        folder.mkdir()
        torch.manual_seed(cfg['seed'])
        rng = np.random.default_rng(cfg['seed'])
        idx, w = subset(dates, arm)
        core = model(grid, shared, cfg, device, arm)
        opt = optimizer(core, cfg)
        start_params = params(core)
        history[arm] = []
        for epoch in range(1, cfg['epochs']+1):
            start = monotonic()
            core.train()
            training, validation = [], []
            weight = cfg['extra']
            seq = epoch_order(rng.permutation(len(idx)), len(idx))
            permutation = idx[seq]
            batch, clipped, updates = cfg['batch'], 0, 0
            for j, i in enumerate(permutation):
                item, pairs = inputs['train'][i]
                if j % batch == 0:
                    opt.zero_grad(set_to_none=True)
                v, grad, n = window(core, grid, item, cfg['tail'], epoch == 1 and j == 0,
                                    strata=(weight, pairs), specialist='wind', loss_weight=w[seq[j]]/batch)
                if grad:
                    gradients[arm] = grad
                    atomic_json(folder/'gradients.json', grad)
                if (j+1) % batch == 0:
                    norm = torch.nn.utils.clip_grad_norm_(core.parameters(), cfg['clip'], error_if_nonfinite=True)
                    clipped += int(float(norm) > cfg['clip'])
                    opt.step()
                    updates += 1
                training.append((v, n))
                if j == 0 or (j+1) % 30 == 0:
                    print(arm, epoch, j+1, round(monotonic()-start, 1), round(v[0], 5), flush=True)
            core.eval()
            with torch.no_grad():
                for item, pairs in inputs['validation']:
                    v, _, n = window(core, grid, item, cfg['tail'], strata=(weight, pairs), specialist='wind')
                    validation.append((v, n))
            state = params(core)
            drift = {k: float((state[k]-start_params[k]).norm()) for k in ('dynamic.weight', 'tendency.1.weight',
                                                                       'change.weight', 'feedback.weight')}
            if not all(v > 0 and math.isfinite(v) for v in drift.values()):
                raise ValueError('Missing dynamic update')
            dest = folder/f'epoch-{epoch:03d}.pt'
            with dest.open('xb') as f:
                torch.save(dict(identity=ident, epoch=epoch, variant=arm, parameters=state, optimizer=opt.state_dict(),
                                rng=rng.bit_generator.state), f)
            row = dict(epoch=epoch, train=summarize(training), validation=summarize(validation),
                       drift=drift, fraction=core.fraction, upper_hpa=core.upper_hpa,
                       order=permutation.tolist(), weights=w[seq].tolist(), unique_windows=len(set(permutation)),
                       effective_dates=effective_size(w), updates=updates, clipped=clipped,
                       weighted_objective=float(np.average([v[0] for v, _ in training], weights=w[seq])),
                       by_year=dict(Counter(str(dates[j].year) for j in permutation)),
                       gpu_peak=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
                       seconds=monotonic()-start, file=dest.name, sha256=sha256(dest))
            history[arm].append(row)
            atomic_json(folder/'history.json', history[arm])
            print('Epoch', arm, epoch, row['seconds'], row['validation']['objective'], row['gpu_peak'], flush=True)
        chosen[arm] = choose(history[arm], cfg['epochs'])
    result = dict(identity=ident, history=history, selected=chosen, gradients=gradients,
                  extra=cfg['extra_index'], dates=[t.isoformat() for t in dates],
                  test_targets_read=False, count_columns=['supported', 'events', 'measured_above_25km'])
    selected_epochs(result, cfg)
    verify_files(output, result, ident, ARMS)
    atomic_json(output/'selected.json', result)
    print('Selected', sha256(output/'selected.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('net', 'root', 'exchange'):
        parser.add_argument(key, type=Path)
    train(**vars(parser.parse_args()))
