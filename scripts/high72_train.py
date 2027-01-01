"""Matched HIGH72 wind fits with equal annual and seasonal update quotas."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from global_weather.exchange_core import ExchangeCore
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import load_cache, params, restore, window
from scripts.exchange72_targets import read_extra
from scripts.exchange72_train import prepare, verify_files
from scripts.flow72_validate import NET
from scripts.high72_calendar import PLAN, schedule
from scripts.strata72_train import choose, context, identity, optimizer, summarize

ARMS = ('standard', 'new')


def order(dates, rng, balanced):
    if len(set(dates)) != 240 or len(dates) != 240:
        raise ValueError('Expected distinct NET72 training dates')
    bins = defaultdict(list)
    for i, date in enumerate(dates):
        bins[date.year, date.month % 12 // 3].append(i)
    if set(bins) != {(y, q) for y in range(2005, 2025) for q in range(4)}:
        raise ValueError('Incomplete season or invalid training date')
    if not balanced:
        return rng.permutation(len(dates))
    # Each year-season supplies three updates. Reuse a date only after exhausting its bin.
    picks = [np.resize(rng.permutation(bins[key]), 3) for key in sorted(bins)]
    return rng.permutation(np.concatenate(picks))


def model(grid, shared, parent, fraction, upper_hpa):
    core = ExchangeCore(grid, shared, fraction, upper_hpa=upper_hpa)
    restore(core, params(parent))
    return core.to(parent.std.device)


def selected_epochs(choice, cfg):
    ident = choice['identity']
    if (ident['plan'] != sha256(PLAN) or ident['manifest'] != cfg['cache']
            or ident['checkpoint'] != cfg['checkpoint'] or ident['selection'] != cfg['selection']
            or choice['test_targets_read'] is not False or choice['extra'] != cfg['extra_index']
            or any(set(choice[k]) != set(ARMS) for k in ('selected', 'history', 'gradients'))):
        raise ValueError('Changed HIGH72 provenance')
    dates = list(map(utc, choice['dates']))
    reference = choice['history']['standard'][0]['validation']['by_lead']
    for arm in ARMS:
        h = choice['history'][arm]
        if choose(h, cfg['epochs']) != choice['selected'][arm]:
            raise ValueError('Incorrect epoch')
        rng = np.random.default_rng(cfg['seed'])
        for row in h:
            expected_order = order(dates, rng, arm == 'new')
            if (row['order'] != expected_order.tolist() or row['validation']['by_lead'] != reference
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
    cfg, meta, grid, shared, device, parent = context(net, plan=PLAN, calendar=schedule)
    ident = identity(cfg, device, plan=PLAN)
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
        core = model(grid, shared, parent, cfg['transfer'], cfg['upper_hpa'])
        opt = optimizer(core, cfg)
        initial = params(core)
        history[arm] = []
        for epoch in range(1, cfg['epochs']+1):
            start = monotonic()
            core.train()
            training, validation = [], []
            weight = cfg['extra']
            permutation = order(dates, rng, arm == 'new')
            for j, i in enumerate(permutation):
                item, pairs = inputs['train'][i]
                opt.zero_grad(set_to_none=True)
                v, grad, n = window(core, grid, item, cfg['tail'], epoch == 1 and j == 0,
                                    strata=(weight, pairs), specialist='wind')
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
                    v, _, n = window(core, grid, item, cfg['tail'], strata=(weight, pairs), specialist='wind')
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
                       drift=drift, fraction=core.fraction, upper_hpa=core.upper_hpa,
                       order=permutation.tolist(), unique_windows=len(set(permutation)),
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
