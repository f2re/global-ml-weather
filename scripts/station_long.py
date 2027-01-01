"""GS72-ALERT. Fit an isolated readout of the frozen free trajectory, then replay."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from global_weather.grid import build_grid
from global_weather.joint_observation_model import JointObservationModel
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256, write_arrays
from scripts.anomaly_prepare import PLAN, encode
from scripts.anomaly_replay import selected_models
from scripts.anomaly_train import load, load_cache, move, params, restore
from scripts.anomaly_verify import _control
from scripts.aviation_assimilation import station_scores
from scripts.energy_issuance import CASES, LEADS, checked_load, stamp
from scripts.energy_score import pool
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified

EXPERIMENT = Path('experiments/measured-profile-scale/alert-season.json')
SELECTION = '9d9bd188ba3db9c62adb26d9a0454473b61a15716155e509a7ac1026d978a1ab'
MANIFEST = 'ab01d56476de37ff8a2cbff5811b08b6178bd18130a10f92b70f0ed40bf33403'
ISSUED = '13640a0fe2f87ce39694942a7d4ebadad0f5f68a274b412774dfb710c916f04b'
DATES = [t for t, arm in CASES if arm == 'both']
SEED, EPOCHS, PATIENCE = 461, 64, 10


def isolate(net):
    net.eval().requires_grad_(False)
    net.surface.requires_grad_(True)
    net.log_station_tau.requires_grad_(True)
    return [p for p in net.parameters() if p.requires_grad]


@torch.no_grad()
def features(net, a):
    """Use only forecast-time data. No future targets or profile readout."""
    a = move(a, net.std.device)
    state, delta = a['state'], a['delta']
    x = []
    for i in range(25):
        if i:
            state, delta = net.step(state, delta, a)
        x.append(torch.cat((state.mean(1)[net.cells], state[net.cells, 0], net.xyz), -1))
    return dict(x=torch.stack(x), age=a['age'], latest=a['latest'],
                monthly=a['monthly'], covered=a['covered'])


def predict(net, cached):
    raw = net.surface(cached['x'])
    age = cached['age']
    hours = torch.arange(0, 73, 3, device=age.device)[:, None, None]
    blend = torch.exp(-(hours+age)/net.log_station_tau.exp()) * (age < 12)
    stations = cached['monthly'] + net.surface_std * (raw + blend*(cached['latest']-raw))
    return JointObservationModel._physical_surface(stations)


def batch(net, item):
    a, targets, _ = item
    cached = features(net, a)
    y = targets['y'].to(net.std.device)
    valid = targets['mask'].to(net.std.device) & cached['covered'][1:]
    count = int(valid.sum())
    if not count or not torch.isfinite(y[valid]).all():
        raise ValueError('Empty or nonfinite station window')
    # Exclude analysis (+0) and all unavailable station/channel pairs.
    return cached, y, valid, count


def error(net, item):
    cached, y, valid, _ = item
    diff = ((predict(net, cached)[1:]-y)/net.surface_std)[valid]
    return F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction='sum')


@torch.no_grad()
def validate(net, items):
    score = sum(error(net, item).double() for item in items)/sum(x[3] for x in items)
    if not torch.isfinite(score):
        raise FloatingPointError('Invalid validation loss')
    return float(score)


def gradient_check(net):
    grads = {name: float(p.grad.norm()) for name, p in net.named_parameters() if p.requires_grad}
    channels = net.surface[-1].weight.grad.norm(dim=1).tolist()
    if not all(np.isfinite(v) and v > 0 for v in [*channels, *grads.values()]):
        raise FloatingPointError('Missing station gradients')
    return dict(parameters=grads, channels=channels)


def fit(net, splits, output, *, train_error=None):
    """Optional training loss; validation always uses the original six-channel score."""
    tuned = isolate(net)
    initial = params(net)
    rng = np.random.default_rng(SEED)
    opt = torch.optim.AdamW(tuned, lr=.001, weight_decay=.01)
    train = [batch(net, item) for item in splits['train']]
    validation = [batch(net, item) for item in splits['validation']]
    identity = dict(plan=sha256(EXPERIMENT), source=SELECTION, cache=MANIFEST, seed=SEED, torch=str(torch.__version__),
                    device=str(net.std.device), git=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    train_n=sum(x[3] for x in train), validation_n=sum(x[3] for x in validation))
    if train_error is not None:
        identity['train_error'] = train_error.__name__
    history = []
    best = 0
    for epoch in range(EPOCHS+1):
        start = monotonic()
        total = 0.
        if epoch:
            for j, i in enumerate(rng.permutation(len(train))):
                opt.zero_grad(set_to_none=True)
                loss = (error if train_error is None else train_error)(net, train[i])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Invalid train loss')
                (loss/train[i][3]).backward()
                if epoch == 1 and j == 0:
                    atomic_json(output/'gradients.json', gradient_check(net))
                torch.nn.utils.clip_grad_norm_(tuned, 1., error_if_nonfinite=True)
                opt.step()
                total += float(loss.detach())
        score = validate(net, validation)
        dest = output/f'epoch-{epoch:03d}.pt'
        state = params(net)
        for key, p in net.named_parameters():
            if not p.requires_grad and not torch.equal(state[key], initial[key]):
                raise RuntimeError('Frozen branch changed')
        torch.save(dict(identity=identity, epoch=epoch, parameters=state,
                        optimizer=opt.state_dict(), rng=rng.bit_generator.state), dest)
        history.append(dict(epoch=epoch, validation=score, train=total/identity['train_n'] if epoch else None,
                            file=dest.name, sha256=sha256(dest), seconds=monotonic()-start))
        if score < history[best]['validation']:
            best = epoch
        atomic_json(output/'history.json', history)
        print(epoch, score, best, flush=True)
        if epoch-best >= PATIENCE:
            break
    selected = history[best]
    checkpoint = load(output/selected['file'], selected['sha256'])
    if checkpoint['identity'] != identity or checkpoint['epoch'] != best:
        raise ValueError('Wrong selected station weights')
    restore(net, checkpoint['parameters'])
    atomic_json(output/'selected.json', dict(identity=identity, selected=selected, last=history[-1],
                                             history=sha256(output/'history.json'), targets_read_test=False))
    return sha256(output/'selected.json')


@torch.no_grad()
def replay(net, encoder, climate, prior, previous, output, selection):
    inputs, _ = _control(prior)
    archive = pinned(previous/'paired/issued.json', ISSUED)
    if archive['selected'] != SELECTION or archive['targets_read'] is not False:
        raise ValueError('Wrong archived free forecasts')
    receipts = {}
    for issue in DATES:
        key = stamp(issue, 'both')
        source = prior/'issued'/key
        a = read_arrays(verified(source/'surface.npz', inputs[key]['surface.npz']))
        rows = read_json(verified(source/'profiles.json', inputs[key]['profiles.json']))
        state = encode(encoder, climate, issue, a['surface'], a['surface_mask'], rows)
        cached = features(net, state)
        x = predict(net, cached)
        if not torch.isfinite(x).all():
            raise FloatingPointError('Nonfinite station output')
        stations = np.where(cached['covered'].cpu().numpy(), x.cpu().numpy(), np.nan)
        path = output/(key+'.npz')
        write_arrays(path, stations=stations)
        receipts[key] = sha256(path)
    atomic_json(output/'issued.json', dict(files=receipts, previous=ISSUED, selected=selection, targets_read=False))
    return sha256(output/'issued.json')


def score(archive, climate, prior, previous, output, receipt):
    inputs, _ = _control(prior)
    old = pinned(previous/'paired/issued.json', ISSUED)['cases']
    issued = pinned(output/'issued.json', receipt)
    verified(output/'selected.json', issued['selected'])
    cases = {}
    for issue in DATES:
        key = stamp(issue, 'both')
        source = prior/'issued'/key
        a = read_arrays(verified(source/'surface.npz', inputs[key]['surface.npz']))
        heads = read_arrays(verified(source/'surface_heads.npz', inputs[key]['surface_heads.npz']))
        free = read_arrays(verified(previous/'paired'/key/'free.npz', old[key]['free']['sha256']))['stations']
        new = read_arrays(verified(output/(key+'.npz'), issued['files'][key]))['stations']
        if not np.array_equal(np.isfinite(new), np.isfinite(free)):
            raise ValueError('Station coverage changed')
        forecasts = dict(analysis=heads['analysis'], free=free, station_long=new)
        detail = station_scores(archive, forecasts, a, climate, expected_arms=tuple(forecasts), issue=issue)
        cases[key] = dict(arm='both', stations=detail)
    pooled = pool(cases, 'stations')
    if len(pooled) != 6 or any(row['issues'] != len(DATES) for row in pooled.values()):
        raise ValueError('Incomplete comparison')
    passed = {k: all(v['rmse']['station_long'] <= v['rmse'][r] for r in ('free', 'analysis'))
              for k, v in pooled.items()}
    return dict(pooled=pooled, by_lead={str(h): pool(cases, 'stations', lead=h) for h in LEADS[1:]},
                cases=cases, non_regression=passed, receipt=receipt, retrospective=True, scientific_acceptance=False)


def run(training, wp, additional, previous, prior, output):
    start = monotonic()
    experiment = read_json(EXPERIMENT)
    if experiment['selected'] != SELECTION or experiment['cache'] != MANIFEST:
        raise ValueError('Wrong station training sources')
    output.mkdir(exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(SEED)
    grid = build_grid(4)
    shared, splits = load_cache(previous/'cache', MANIFEST, read_json(PLAN), grid)
    net = selected_models(grid, shared, device, previous/'train', SELECTION, MANIFEST)['free']
    selection = fit(net, splits, output)
    del splits
    print('Selected', selection, flush=True)
    encoder, data, climate, archive = checked_load(training, wp, additional)
    info = pinned(previous/'cache/manifest.json', MANIFEST)
    if (info['data'] != data.fingerprint or info['climate'] != encoder.climatology.fingerprint
            or info['terrain'] != encoder.static_fingerprint or info['grid'] != encoder.grid.fingerprint):
        raise ValueError('Wrong replay archive')
    receipt = replay(net, encoder, climate, prior, previous, output, selection)
    print('Issued', receipt, flush=True)
    results = score(archive, climate, prior, previous, output, receipt)
    data.verify()
    encoder.climatology.verify_sources()
    verified(additional/'surface/hourly.npz', archive.manifest['hourly_sha256'])
    results.update(seconds=monotonic()-start, gpu_peak=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0)
    atomic_json(output/'summary.json', results)
    print('Final', sha256(output/'summary.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    for name in ('training', 'wp', 'additional', 'previous', 'prior', 'output'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
