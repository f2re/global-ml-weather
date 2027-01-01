"""Matched fine tuning of two FLOW72 descendants on the sealed NET72 windows."""
from argparse import ArgumentParser
import math
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import torch

from global_weather.grid import build_grid
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.strata_core import StrataCore
from global_weather.strata_extremes import prepare_pairs
from scripts.anomaly_train import load, load_cache, params, restore, window
from scripts.flow72_validate import NET, revision
from scripts.net72_external import validate_sites
from scripts.net72_inputs import CALENDAR
from scripts.net72_train import selected, validate_archive
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.strata72_calendar import PLAN, schedule

ARMS = ('standard', 'new')


def context(net, *, plan=PLAN, calendar=schedule, initialize=True):
    cfg = read_json(plan)
    calendar(cfg)
    original = read_json(NET)
    meta = pinned(net/'cache/manifest.json', cfg['cache'])
    validate_archive(meta, original)
    cal = pinned(net/'calendar.json', CALENDAR)
    blocked = set(original['holdout']+validate_sites(net))
    if (meta['config'] != sha256(NET) or meta['calendar'] != CALENDAR
            or cal['plan'] != meta['config'] or meta['test_read'] is not False
            or cal['dates'] != {w['issue']: w['split'] for w in meta['windows']}
            or any(blocked.intersection(w['input_sites']+w['target_sites']) for w in meta['windows'])
            or (initialize and pinned(net/'fit/selected.json', cfg['selection'])['selected']['expanded']['sha256']
                != cfg['checkpoint'])):
        raise ValueError('Changed cache, selection or panel split')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        limit = cfg['budget']['vram_gib']*2**30
        if torch.cuda.mem_get_info()[0] < limit:
            raise MemoryError('Insufficient free VRAM')
        torch.cuda.set_per_process_memory_fraction(limit/torch.cuda.get_device_properties(0).total_memory)
    grid = build_grid(4)
    shared = load(net/'cache/shared.pt', meta['shared'])
    if not initialize:
        return cfg, meta, grid, shared, device, None
    parent = selected(net/'fit', cfg['selection'], device, grid, shared, cfg['cache'])
    return cfg, meta, grid, shared, device, parent


def identity(cfg, device, *, plan=PLAN):
    return dict(plan=sha256(plan), manifest=cfg['cache'], selection=cfg['selection'],
                checkpoint=cfg['checkpoint'], torch=str(torch.__version__), device=device.type,
                python=platform.python_version(), cuda=torch.version.cuda, commit=revision())


def model(grid, shared, cfg, parent, *, height=True, moving=True):
    net = StrataCore(grid, shared, cfg, height=height, moving=moving)
    state = params(parent)
    state['adjustment'] = net.adjustment.detach()
    restore(net, state)
    return net.to(parent.std.device)


def optimizer(net, cfg):
    return torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])


def summarize(values):
    x = np.stack([row[0] for row in values])
    if not np.isfinite(x).all():
        raise FloatingPointError('Nonfinite loss')
    counts = np.sum([row[1] for row in values], axis=0)
    return dict(zip(('objective', 'profile', 'station', 'tail', 'extra'), x[:, :5].mean(0).tolist(), strict=True),
                pairs=int(x[:, 5].sum()), events=int(x[:, 6].sum()), by_lead=counts.tolist())


def choose(history, epochs):
    if ([r['epoch'] for r in history] != list(range(1, epochs+1))
            or any(not math.isfinite(r['validation']['objective']) for r in history)):
        raise ValueError('Incomplete or nonfinite validation history')
    return min(history, key=lambda r: r['validation']['objective'])


def train(net, root):
    output = root/'fit'
    output.mkdir()
    cfg, meta, grid, shared, device, parent = context(net)
    ident = identity(cfg, device)
    print('Load', ident, flush=True)
    _, data = load_cache(net/'cache', cfg['cache'], read_json(NET), grid, historical=True, seasonal_plan=NET)
    inputs = {}
    for split, items in data.items():
        inputs[split] = [(item, {start: prepare_pairs(rows, item[0]['issue'])
                                 for start, _, rows, _, _ in item[2]}) for item in items]
    print('Ready', {k:len(v) for k,v in inputs.items()}, flush=True)
    history, chosen, gradients = {}, {}, {}
    for arm in ARMS:
        folder = output/arm
        folder.mkdir()
        torch.manual_seed(cfg['seed'])
        rng = np.random.default_rng(cfg['seed'])
        core = model(grid, shared, cfg, parent)
        opt = optimizer(core, cfg)
        initial = params(core)
        history[arm] = []
        for epoch in range(1, cfg['epochs']+1):
            start = monotonic()
            core.train()
            training, validation = [], []
            weight = cfg['extra'] if arm == 'new' else 0.
            order = rng.permutation(len(inputs['train']))
            for j, i in enumerate(order):
                item, pairs = inputs['train'][i]
                opt.zero_grad(set_to_none=True)
                v, grad, n = window(core, grid, item, cfg['tail'], epoch == 1 and j == 0,
                                    strata=(weight, pairs))
                if grad:
                    gradients[arm] = grad
                    atomic_json(folder/'gradients.json', grad)
                torch.nn.utils.clip_grad_norm_(core.parameters(), cfg['clip'], error_if_nonfinite=True)
                opt.step()
                training.append((v, n))
                if j == 0 or (j+1) % 30 == 0:
                    print(arm, epoch, j+1, round(monotonic()-start, 1), round(v[0], 5), flush=True)
            core.eval()
            with torch.no_grad():
                for item, pairs in inputs['validation']:
                    v, _, n = window(core, grid, item, cfg['tail'], strata=(cfg['extra'], pairs))
                    validation.append((v, n))
            state = params(core)
            drift = {k: float((state[k]-initial[k]).norm()) for k in ('dynamic.weight', 'tendency.1.weight',
                                                                       'change.weight', 'adjustment')}
            if not all(v > 0 and math.isfinite(v) for v in drift.values()):
                raise ValueError('Missing dynamic update')
            dest = folder/f'epoch-{epoch:03d}.pt'
            with dest.open('xb') as f:
                torch.save(dict(identity=ident, epoch=epoch, variant=arm, parameters=state, optimizer=opt.state_dict(),
                                rng=rng.bit_generator.state), f)
            row = dict(epoch=epoch, train=summarize(training), validation=summarize(validation),
                       drift=drift, amplitudes=core.amplitudes().detach().cpu().tolist(),
                       gpu_peak=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
                       seconds=monotonic()-start, file=dest.name, sha256=sha256(dest))
            history[arm].append(row)
            atomic_json(folder/'history.json', history[arm])
            print('Epoch', arm, epoch, row['seconds'], row['validation']['objective'], row['gpu_peak'], flush=True)
        chosen[arm] = choose(history[arm], cfg['epochs'])
    for left, right in zip(*history.values(), strict=True):
        if any(left[k]['by_lead'] != right[k]['by_lead'] for k in ('train', 'validation')):
            raise ValueError('Different optimization support')
    atomic_json(output/'selected.json', dict(identity=ident, history=history, selected=chosen, gradients=gradients,
                test_targets_read=False, count_columns=['supported', 'events', 'measured_above_25km']))
    print('Selected', sha256(output/'selected.json'), flush=True)


def restore_epoch(core, folder, row, ident, arm, opt=None, rng=None):
    if row['file'] != f"epoch-{row['epoch']:03d}.pt":
        raise ValueError('Unexpected checkpoint name')
    saved = load(folder/row['file'], row['sha256'])
    if saved['identity'] != ident or saved['variant'] != arm or saved['epoch'] != row['epoch']:
        raise ValueError('Changed checkpoint identity')
    restore(core, saved['parameters'])
    if opt is not None:
        opt.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['rng']


def verify_fit(root, digest, cfg, device):
    lock = pinned(root/'fit/selected.json', digest)
    ident = identity(cfg, device)
    ident['commit'] = lock['identity']['commit']
    if (lock['identity'] != ident or lock['test_targets_read'] is not False
            or set(lock['history']) != set(ARMS) or set(lock['selected']) != set(ARMS)):
        raise ValueError('Changed experiment or runtime')
    for arm in ARMS:
        folder = root/'fit'/arm
        h = lock['history'][arm]
        g = lock['gradients'][arm]
        if (choose(h, cfg['epochs']) != lock['selected'][arm] or read_json(folder/'history.json') != h
                or not g or not all(math.isfinite(v) and v > 0 for v in g.values())
                or read_json(folder/'gradients.json') != g):
            raise ValueError('Wrong validation selection or gradient receipt')
        for row in h:
            if row['file'] != f"epoch-{row['epoch']:03d}.pt":
                raise ValueError('Unexpected checkpoint path')
            verified(folder/row['file'], row['sha256'])
    return lock


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('net', type=Path)
    parser.add_argument('root', type=Path)
    train(**vars(parser.parse_args()))
