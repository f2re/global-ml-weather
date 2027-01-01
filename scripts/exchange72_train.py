"""Train independent thermodynamic and wind trajectories on the same sealed analyses."""
from argparse import ArgumentParser
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from global_weather.exchange_core import ExchangeCore
from global_weather.flow_core import prepare_flow
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.strata_extremes import prepare_pairs
from global_weather.vertical import PRESSURE_HPA, PROFILE_VARIABLES
from scripts.anomaly_train import load_cache, params, restore, segments, window
from scripts.exchange72_calendar import PLAN, schedule
from scripts.exchange72_targets import read_extra
from scripts.flow72_validate import NET
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.strata72_train import choose, context, identity, optimizer, summarize

ARMS = ('thermal', 'wind', 'expanded')
LEVEL = {int(p*100): i for i, p in enumerate(PRESSURE_HPA)}


def extend(b, rows, pressure, std):
    if not rows and not pressure:
        return b
    ids = {r['observation_id'] for r in rows}
    if (len(ids) != len(rows) or any(r.get('observation_id') in ids for r in b['rows'])
            or any(r['variable'] not in ('u', 'v', 'geopotential') or not r['valid']
                   or r['pressure_pa'] not in LEVEL or not 0 < r['pressure_pa'] <= p <= 120000
                   for r, p in zip(rows, pressure, strict=True))):
        raise ValueError('Invalid or repeated extra training observation')
    scales = torch.stack([std[LEVEL[r['pressure_pa']], PROFILE_VARIABLES.index(r['variable'])] for r in rows])
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError('Missing normalization')
    return dict(b, rows=b['rows']+rows, scales=torch.cat((b['scales'], scales.to(b['scales']))),
                target_surface_pa=[*b['target_surface_pa'], *pressure])


def prepare(grid, shared, data, extra):
    if extra is not None and set(extra) != {utc(a['issue']) for a, _, _ in data['train']}:
        raise ValueError('Supplement does not match training calendar')
    inputs = {}
    for split, items in data.items():
        inputs[split] = []
        for a, b, groups in items:
            issue = utc(a['issue'])
            if extra is not None and split == 'train':
                b = extend(b, *extra[issue], shared['std'])
                groups = segments(grid, issue, b, 4)
            analysis = prepare_flow(grid, a, shared['terrain'])
            pairs = {start: prepare_pairs(rows, issue) for start, _, rows, _, _ in groups}
            inputs[split].append(((analysis, b, groups), pairs))
    return inputs


def model(grid, shared, parent, fraction):
    core = ExchangeCore(grid, shared, fraction)
    restore(core, params(parent))
    return core.to(parent.std.device)


def selected_epochs(choice, cfg):
    ident = choice['identity']
    if (ident['plan'] != sha256(PLAN) or ident['manifest'] != cfg['cache']
            or ident['checkpoint'] != cfg['checkpoint'] or ident['selection'] != cfg['selection']
            or choice['test_targets_read'] is not False or len(choice['extra']) != 64
            or any(set(choice[k]) != set(ARMS) for k in ('selected', 'history', 'gradients'))):
        raise ValueError('Changed training provenance')
    for arm in ARMS:
        h = choice['history'][arm]
        if choose(h, cfg['epochs']) != choice['selected'][arm]:
            raise ValueError('Incorrect epoch')
        for row in h:
            for split in ('train', 'validation'):
                r = row[split]
                expected = r['profile'] + .5*r['station'] + cfg['tail']*r['tail'] + cfg['extra']*r['extra']
                if (not math.isclose(expected, r['objective'], abs_tol=2e-7, rel_tol=2e-6)
                        or (arm == 'thermal' and (r['tail'] or r['extra'] or r['pairs']))):
                    raise ValueError('Invalid branch objective')
    for a, b in zip(choice['history']['wind'], choice['history']['expanded'], strict=True):
        if (a['validation']['by_lead'] != b['validation']['by_lead']
                or sum(x[1] for x in b['train']['by_lead']) <= sum(x[1] for x in a['train']['by_lead'])):
            raise ValueError('Validation changed or supported training events did not increase')
    return {k: choice['selected'][k]['epoch'] for k in ARMS}


def verify_files(output, lock, ident, arms):
    if lock['identity'] != ident or lock['test_targets_read'] is not False:
        raise ValueError('Changed checkpoint identity')
    for arm in arms:
        g = lock['gradients'][arm]
        folder = output/arm
        if (not g or not all(math.isfinite(x) and x > 0 for x in g.values())
                or read_json(folder/'gradients.json') != g
                or read_json(folder/'history.json') != lock['history'][arm]):
            raise ValueError('Changed training history')
        for row in lock['history'][arm]:
            if row['file'] != f"epoch-{row['epoch']:03d}.pt":
                raise ValueError('Unexpected checkpoint name')
            verified(folder/row['file'], row['sha256'])


def train(net, root, previous=None, targets=None):
    if (previous is None) != (targets is None):
        raise ValueError('Expected both original fit and added targets')
    output = root/'fit'
    cfg, meta, grid, shared, device, parent = context(net, plan=PLAN, calendar=schedule)
    ident = identity(cfg, device, plan=PLAN)
    extra = None
    if previous is None:
        output.mkdir()
        history, chosen, gradients = {}, {}, {}
    else:
        lock = pinned(output/'original.json', previous)
        verify_files(output, lock, ident, ARMS[:2])
        extra = read_extra(root, targets)
        history, chosen, gradients = lock['history'], lock['selected'], lock['gradients']
    print('Load', ident, flush=True)
    _, data = load_cache(net/'cache', cfg['cache'], read_json(NET), grid, historical=True, seasonal_plan=NET)
    inputs = prepare(grid, shared, data, extra)
    del data, extra
    print('Ready', {k: len(v) for k, v in inputs.items()}, flush=True)
    for arm in (ARMS[:2] if previous is None else ARMS[2:]):
        branch = 'thermal' if arm == 'thermal' else 'wind'
        folder = output/arm
        folder.mkdir()
        torch.manual_seed(cfg['seed'])
        rng = np.random.default_rng(cfg['seed'])
        core = model(grid, shared, parent, 0. if branch == 'thermal' else cfg['transfer'])
        opt = optimizer(core, cfg)
        initial = params(core)
        history[arm] = []
        for epoch in range(1, cfg['epochs']+1):
            start = monotonic()
            core.train()
            training, validation = [], []
            weight = cfg['extra'] if branch == 'wind' else 0.
            order = rng.permutation(len(inputs['train']))
            for j, i in enumerate(order):
                item, pairs = inputs['train'][i]
                opt.zero_grad(set_to_none=True)
                v, grad, n = window(core, grid, item, cfg['tail'], epoch == 1 and j == 0,
                                    strata=(weight, pairs), specialist=branch)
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
                    v, _, n = window(core, grid, item, cfg['tail'], strata=(weight, pairs), specialist=branch)
                    validation.append((v, n))
            state = params(core)
            drift = {k: float((state[k]-initial[k]).norm()) for k in ('dynamic.weight', 'tendency.1.weight',
                                                                       'change.weight', 'feedback.weight')}
            if not all(v > 0 and math.isfinite(v) for v in drift.values()):
                raise ValueError('Missing dynamic update')
            dest = folder/f'epoch-{epoch:03d}.pt'
            with dest.open('xb') as f:
                torch.save(dict(identity=ident, epoch=epoch, variant=arm, parameters=state, optimizer=opt.state_dict(),
                                rng=rng.bit_generator.state), f)
            row = dict(epoch=epoch, train=summarize(training), validation=summarize(validation),
                       drift=drift, fraction=core.fraction,
                       gpu_peak=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
                       seconds=monotonic()-start, file=dest.name, sha256=sha256(dest))
            history[arm].append(row)
            atomic_json(folder/'history.json', history[arm])
            print('Epoch', arm, epoch, row['seconds'], row['validation']['objective'], row['gpu_peak'], flush=True)
        chosen[arm] = choose(history[arm], cfg['epochs'])
    result = dict(identity=ident, history=history, selected=chosen, gradients=gradients,
                  test_targets_read=False, count_columns=['supported', 'events', 'measured_above_25km'])
    if previous is None:
        file, label = output/'original.json', 'Original'
    else:
        result.update(extra=targets, original=previous)
        selected_epochs(result, cfg)
        file, label = output/'selected.json', 'Selected'
    atomic_json(file, result)
    print(label, sha256(file), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('net', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--previous')
    parser.add_argument('--targets')
    train(**vars(parser.parse_args()))
