"""Fine-tune STABLE72 wind dynamics on its original train windows only."""
from argparse import ArgumentParser
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import load_cache, params, window
from scripts.exchange72_targets import read_extra
from scripts.exchange72_train import prepare
from scripts.flow72_validate import NET
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stable72_train import PLAN as STABLE, archive, initial, models
from scripts.strata72_train import choose, optimizer, restore_epoch, summarize

PLAN = STABLE.with_name('recal72.json')
BRANCHES = ('dynamic.weight', 'tendency.1.weight', 'change.weight', 'feedback.weight')


def setup(stable, net):
    plan = read_json(PLAN)
    verified(STABLE, plan['stable_plan'])
    cfg, meta, grid, shared, device = archive(net)
    if (plan['epochs'], plan['lr'], plan['tail'], plan['extra'], plan['seed']) != (
            cfg['epochs'], .00005, .1, cfg['extra'], cfg['seed']):
        raise ValueError('Changed RECAL72 optimization schedule')
    if device.type == 'cuda':
        limit = 3 * 2**30
        if torch.cuda.memory_reserved() > limit:
            raise MemoryError('RECAL72 allocator budget exceeded')
        torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(plan['seed'])
    parent = pinned(stable/'fit/selected.json', plan['choice'])
    core = models(stable, plan['choice'], cfg, grid, shared, device)['new']
    ident = dict(initial(cfg, device), recal_plan=sha256(PLAN), source=sha256(Path(__file__)),
                 choice=plan['choice'], checkpoint=parent['selected']['new']['sha256'],
                 extra=cfg['extra_index'], grid=grid.fingerprint, numpy=np.__version__)
    return plan, cfg, parent, ident, core, grid, shared, device


def check_loss(result, reference, tail, extra):
    if any(result[k] != reference[k] for k in ('by_lead', 'pairs', 'events')):
        raise ValueError('Different wind support')
    expected = result['profile'] + .5*result['station'] + tail*result['tail'] + extra*result['extra']
    if not math.isclose(expected, result['objective'], abs_tol=2e-7, rel_tol=2e-6):
        raise ValueError('Unexpected wind objective')


def check_baseline(result, parent, cfg):
    ref = parent['selected']['new']['validation']
    check_loss(result, ref, cfg['tail'], cfg['extra'])
    for key in ('objective', 'profile', 'station', 'tail', 'extra'):
        if not math.isclose(result[key], ref[key], abs_tol=2e-7, rel_tol=2e-6):
            raise ValueError('STABLE72 validation did not reproduce')


def verify(folder, record, parent, ident, plan, cfg):
    history = record['history']
    grad = record['gradients']
    if (record['identity'] != ident or record['test_targets_read'] is not False
            or choose(history, plan['epochs']) != record['selected']
            or read_json(folder/'history.json') != history
            or not grad or set(grad) != set(parent['gradients']['new'])
            or not all(math.isfinite(v) and v > 0 for v in grad.values())):
        raise ValueError('Invalid RECAL72 provenance, validation selection or gradients')
    check_baseline(record['baseline'], parent, cfg)
    for row, schedule in zip(history, parent['history']['new'], strict=True):
        if (row['file'] != f"epoch-{row['epoch']:03d}.pt"
                or any(row[k] != schedule[k] for k in ('order', 'weights', 'updates'))
                or set(row['drift']) != set(BRANCHES)
                or not all(math.isfinite(v) and v > 0 for v in row['drift'].values())):
            raise ValueError('Changed training schedule or missing update')
        verified(folder/row['file'], row['sha256'])
        check_loss(row['train'], schedule['train'], plan['tail'], plan['extra'])
        check_loss(row['validation'], record['baseline'], cfg['tail'], cfg['extra'])


def load_core(root, stable, net, selection_sha):
    """Verify the selected model and its lineage without loading future targets."""
    folder = root/'fit'
    record = pinned(folder/'selected.json', selection_sha)
    plan, cfg, parent, ident, core, grid, shared, device = setup(stable, net)
    ident['commit'] = record['identity']['commit']
    verify(folder, record, parent, ident, plan, cfg)
    restore_epoch(core, folder, record['selected'], ident, 'recal')
    return core.eval(), grid, shared, device


@torch.no_grad()
def validate(core, grid, windows, cfg):
    core.eval()
    rows = []
    for item, pairs in windows:
        v, _, n = window(core, grid, item, cfg['tail'], strata=(cfg['extra'], pairs), specialist='wind')
        rows.append((v, n))
    return summarize(rows)


def train(root, stable, net, exchange):
    folder = root/'fit'
    folder.mkdir()
    plan, cfg, parent, ident, core, grid, shared, device = setup(stable, net)
    print('Load', ident, flush=True)
    _, data = load_cache(net/'cache', cfg['cache'], read_json(NET), grid, historical=True, seasonal_plan=NET)
    inputs = prepare(grid, shared, data, read_extra(exchange, cfg['extra_index']))
    del data
    dates = [utc(item[0]['issue']) for item, _ in inputs['train']]
    if (dates != list(map(utc, parent['dates'])) or len(inputs['validation']) != 16
            or set(inputs) != {'train', 'validation'}):
        raise ValueError('Changed STABLE72 calendar')
    baseline = validate(core, grid, inputs['validation'], cfg)
    check_baseline(baseline, parent, cfg)
    print('STABLE72', baseline['objective'], flush=True)
    start_state = params(core)
    opt = optimizer(core, dict(cfg, lr=plan['lr']))
    history, gradients = [], {}
    batch = cfg['batch']
    # models() verified every permutation and date weight against the STABLE72 seed and calendar.
    for schedule in parent['history']['new']:
        epoch = schedule['epoch']
        start = monotonic()
        core.train()
        training = []
        clipped = updates = 0
        for j, (idx, weight) in enumerate(zip(schedule['order'], schedule['weights'], strict=True)):
            item, pairs = inputs['train'][idx]
            if j % batch == 0:
                opt.zero_grad(set_to_none=True)
            v, grad, n = window(core, grid, item, plan['tail'], epoch == 1 and j == 0,
                                strata=(plan['extra'], pairs), specialist='wind', loss_weight=weight/batch)
            if grad:
                gradients = grad
            if (j+1) % batch == 0:
                norm = torch.nn.utils.clip_grad_norm_(core.parameters(), cfg['clip'], error_if_nonfinite=True)
                clipped += int(float(norm) > cfg['clip'])
                opt.step()
                updates += 1
            training.append((v, n))
            if j == 0 or (j+1) % 30 == 0:
                print('Train', epoch, j+1, round(monotonic()-start, 1), round(v[0], 6), flush=True)
        train_scores = summarize(training)
        validation = validate(core, grid, inputs['validation'], cfg)
        check_loss(train_scores, schedule['train'], plan['tail'], plan['extra'])
        check_loss(validation, baseline, cfg['tail'], cfg['extra'])
        state = params(core)
        drift = {k: float((state[k]-start_state[k]).norm()) for k in BRANCHES}
        if not all(v > 0 and math.isfinite(v) for v in drift.values()):
            raise ValueError('Missing wind dynamics update')
        path = folder/f'epoch-{epoch:03d}.pt'
        with path.open('xb') as f:
            torch.save(dict(identity=ident, epoch=epoch, variant='recal', parameters=state,
                            optimizer=opt.state_dict(), torch_rng=torch.get_rng_state()), f)
        row = dict(epoch=epoch, train=train_scores, validation=validation, drift=drift,
                   order=schedule['order'], weights=schedule['weights'], updates=updates, clipped=clipped,
                   weighted_objective=float(np.average([v[0] for v, _ in training], weights=schedule['weights'])),
                   gpu_reserved=torch.cuda.max_memory_reserved() if device.type == 'cuda' else 0,
                   seconds=monotonic()-start, file=path.name, sha256=sha256(path))
        history.append(row)
        atomic_json(folder/'history.json', history)
        print('Epoch', epoch, row['seconds'], validation['objective'], row['gpu_reserved'], flush=True)
    selected = choose(history, plan['epochs'])
    record = dict(identity=ident, baseline=baseline, history=history, selected=selected,
                  gradients=gradients, test_targets_read=False)
    verify(folder, record, parent, ident, plan, cfg)
    restore_epoch(core, folder, selected, ident, 'recal')
    atomic_json(folder/'selected.json', record)
    print('Selected', selected['epoch'], sha256(folder/'selected.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'stable', 'net', 'exchange'):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
