"""Matched LOSS72 ablations on the original weighted STABLE72 calendar."""
from argparse import ArgumentParser
import math
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.stable_exchange import StableCore
from global_weather.stable_weighting import effective_size, epoch_order
from scripts.anomaly_train import load_cache, params, window
from scripts.exchange72_targets import read_extra
from scripts.exchange72_train import prepare, verify_files
from scripts.flow72_validate import NET
from scripts.prepare_qc_retraining import pinned
from scripts.stable72_train import PLAN as STABLE, archive, initial, selected_epochs as check_parent, subset
from scripts.strata72_train import choose, optimizer, restore_epoch, summarize

PLAN = STABLE.with_name('loss72.json')
REFERENCE = 'b66715930e50bef4314765c3f1e9373826a392e3b13f4c0bad6d8256a7596033'
ARMS = ('plain', 'zero')


def policy(cfg, arm):
    """Remove both speed terms OR turn off exchange. Never combine the two changes."""
    if arm == 'plain':
        return dict(fraction=cfg['transfer'], tail=0., extra=0.)
    if arm == 'zero':
        return dict(fraction=0., tail=cfg['tail'], extra=cfg['extra'])
    raise ValueError('Unknown LOSS72 variant')


def identity(cfg, device):
    return dict(initial(cfg, device), loss_plan=sha256(PLAN), reference=REFERENCE)


def reference(cfg):
    previous = pinned(STABLE.parent/'stable72/fit/selected.json', REFERENCE)
    check_parent(previous, cfg)
    return previous


def core_for(grid, shared, device, cfg, arm):
    return StableCore(grid, shared, policy(cfg, arm)['fraction'], upper_hpa=cfg['upper_hpa']).to(device)


def selected_epochs(lock, cfg):
    ref = reference(cfg)
    ident = lock['identity']
    if (lock['test_targets_read'] is not False or lock['dates'] != ref['dates']
            or lock['extra'] != ref['extra'] or ident['reference'] != REFERENCE
            or ident['loss_plan'] != sha256(PLAN)
            or any(ident[k] != ref['identity'][k] for k in ('plan', 'manifest', 'shared'))
            or any(set(lock[k]) != set(ARMS) for k in ('history', 'gradients', 'selected'))):
        raise ValueError('Changed LOSS72 inputs or variants')
    for arm in ARMS:
        rows = lock['history'][arm]
        spec = policy(cfg, arm)
        if choose(rows, cfg['epochs']) != lock['selected'][arm]:
            raise ValueError('Incorrect validation selection')
        for row, baseline in zip(rows, ref['history']['new'], strict=True):
            if (row['policy'] != spec or row['fraction'] != spec['fraction']
                    or any(row[k] != baseline[k] for k in
                           ('order', 'weights', 'updates', 'unique_windows', 'upper_hpa', 'by_year'))):
                raise ValueError('Changed LOSS72 policy or weighted schedule')
            for split in ('train', 'validation'):
                m = row[split]
                if any(m[k] != baseline[split][k] for k in ('pairs', 'events', 'by_lead')):
                    raise ValueError('Unmatched wind support')
                expected = m['profile'] + .5*m['station'] + spec['tail']*m['tail'] + spec['extra']*m['extra']
                if not math.isclose(expected, m['objective'], abs_tol=2e-7, rel_tol=2e-6):
                    raise ValueError('Changed LOSS72 objective')
    return {k: lock['selected'][k]['epoch'] for k in ARMS}


def models(root, choice, cfg, grid, shared, device):
    lock = pinned(root/'fit/selected.json', choice)
    selected_epochs(lock, cfg)
    ident = dict(identity(cfg, device), commit=lock['identity']['commit'])
    subprocess.run(['git', 'diff', '--exit-code', ident['commit'], 'HEAD', '--', 'global_weather',
                    'scripts/*train.py', 'scripts/exchange72_targets.py', 'scripts/high72_calendar.py',
                    'scripts/loss72_core.py', 'scripts/flow72_validate.py'], check=True)
    verify_files(root/'fit', lock, ident, ARMS)
    result = {}
    for arm in ARMS:
        core = core_for(grid, shared, device, cfg, arm)
        restore_epoch(core, root/'fit'/arm, lock['selected'][arm], ident, arm)
        result[arm] = core.eval()
    return result


def epoch_train(core, grid, opt, inputs, cfg, spec, order, weights, arm, epoch, folder):
    batch = cfg['batch']
    if len(order) % batch:
        raise ValueError('Incomplete gradient accumulation')
    core.train()
    training, gradients = [], {}
    clipped = 0
    for j, i in enumerate(order):
        item, pairs = inputs[i]
        if j % batch == 0:
            opt.zero_grad(set_to_none=True)
        # window still reports both speed diagnostics when their weights are zero.
        v, grad, counts = window(core, grid, item, spec['tail'], epoch == 1 and j == 0,
                                 strata=(spec['extra'], pairs), specialist='wind', loss_weight=weights[j]/batch)
        if grad:
            gradients = grad
            atomic_json(folder/'gradients.json', grad)
        if (j+1) % batch == 0:
            norm = torch.nn.utils.clip_grad_norm_(core.parameters(), cfg['clip'], error_if_nonfinite=True)
            clipped += int(float(norm) > cfg['clip'])
            opt.step()
        training.append((v, counts))
        if j == 0 or (j+1) % 30 == 0:
            print(arm, epoch, j+1, round(v[0], 5), flush=True)
    weighted = float(np.average([v[0] for v, _ in training], weights=weights))
    return summarize(training), weighted, gradients, clipped


@torch.no_grad()
def validate(core, grid, inputs, spec):
    core.eval()
    rows = []
    for item, pairs in inputs:
        v, _, counts = window(core, grid, item, spec['tail'], strata=(spec['extra'], pairs), specialist='wind')
        rows.append((v, counts))
    return summarize(rows)


def train(net, root, exchange):
    cfg, _, grid, shared, device = archive(net)
    ref = reference(cfg)
    ident = identity(cfg, device)
    output = root/'fit'
    output.mkdir()
    print('Load', ident, flush=True)
    extra = read_extra(exchange, cfg['extra_index'])
    _, data = load_cache(net/'cache', cfg['cache'], read_json(NET), grid, historical=True, seasonal_plan=NET)
    inputs = prepare(grid, shared, data, extra)
    del data, extra
    dates = [utc(item[0]['issue']) for item, _ in inputs['train']]
    if dates != list(map(utc, ref['dates'])):
        raise ValueError('Changed train calendar')
    idx, w = subset(dates, 'new')
    history, chosen, gradients = {}, {}, {}
    for arm in ARMS:
        folder = output/arm
        folder.mkdir()
        torch.manual_seed(cfg['seed'])
        rng = np.random.default_rng(cfg['seed'])
        spec = policy(cfg, arm)
        core = core_for(grid, shared, device, cfg, arm)
        opt = optimizer(core, cfg)
        start_params = params(core)
        history[arm] = []
        for baseline in ref['history']['new']:
            start = monotonic()
            epoch = baseline['epoch']
            seq = epoch_order(rng.permutation(len(idx)), len(idx))
            order, weights = idx[seq], w[seq]
            if order.tolist() != baseline['order'] or weights.tolist() != baseline['weights']:
                raise ValueError('Unmatched calendar weights')
            train_stats, weighted, grad, clipped = epoch_train(
                core, grid, opt, inputs['train'], cfg, spec, order, weights, arm, epoch, folder)
            if epoch == 1:
                gradients[arm] = grad
            validation = validate(core, grid, inputs['validation'], spec)
            state = params(core)
            drift = {k: float((state[k]-start_params[k]).norm()) for k in
                     ('dynamic.weight', 'tendency.1.weight', 'change.weight', 'feedback.weight')}
            if not all(v > 0 and math.isfinite(v) for v in drift.values()):
                raise ValueError('Missing dynamic update')
            dest = folder/f'epoch-{epoch:03d}.pt'
            with dest.open('xb') as f:
                torch.save(dict(identity=ident, epoch=epoch, variant=arm, parameters=state, optimizer=opt.state_dict(),
                                rng=rng.bit_generator.state), f)
            row = dict(epoch=epoch, train=train_stats, validation=validation, policy=spec,
                       drift=drift, fraction=core.fraction, upper_hpa=core.upper_hpa,
                       order=order.tolist(), weights=weights.tolist(), unique_windows=len(set(order)),
                       effective_dates=effective_size(w), updates=len(order)//cfg['batch'], clipped=clipped,
                       weighted_objective=weighted, by_year=baseline['by_year'],
                       gpu_peak=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
                       seconds=monotonic()-start, file=dest.name, sha256=sha256(dest))
            history[arm].append(row)
            atomic_json(folder/'history.json', history[arm])
            print('Epoch', arm, epoch, row['seconds'], validation['objective'], row['gpu_peak'], flush=True)
        chosen[arm] = choose(history[arm], cfg['epochs'])
    result = dict(identity=ident, history=history, selected=chosen, gradients=gradients, extra=cfg['extra_index'],
                  dates=[t.isoformat() for t in dates], test_targets_read=False, count_columns=ref['count_columns'])
    selected_epochs(result, cfg)
    verify_files(output, result, ident, ARMS)
    atomic_json(output/'selected.json', result)
    print('Selected', sha256(output/'selected.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('net', 'root', 'exchange'):
        parser.add_argument(key, type=Path)
    train(**vars(parser.parse_args()))
