"""Paired 72-hour joint training. This process can only open sealed train/validation windows."""
from argparse import ArgumentParser
from pathlib import Path
import platform
import subprocess
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.anomaly_core import AnomalyCore
from global_weather.anomaly_extremes import extreme_loss
from global_weather.grid import build_grid, unit_xyz
from global_weather.joint_forecast_physics import G0
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.wind_readout import frames_for_scoring
from scripts.anomaly_prepare import PLAN, PRESSURE, HOUR
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified


def move(d, device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in d.items()}


def load(path, digest):
    return torch.load(verified(path, digest), map_location='cpu', weights_only=True)


def calendar_check(issue, split):
    if split not in ('train', 'validation'):
        raise ValueError('No test observations in training')
    start, stop = (2023, 2025) if split == 'train' else (2025, 2026)
    if issue-54*HOUR < utc(f'{start}-01-01T00:00:00Z') or issue+114*HOUR >= utc(f'{stop}-01-01T00:00:00Z'):
        raise ValueError('Split guard failed')


def segments(grid, issue, b, steps):
    groups = []
    for start in range(0, 24, steps):
        idx = [i for i,r in enumerate(b['rows'])
               if issue+3*start*HOUR < utc(r['observed_at']) <= issue+3*(start+steps)*HOUR]
        rows = [b['rows'][i] for i in idx]
        if rows:
            xyz = unit_xyz([r['latitude'] for r in rows], [r['longitude'] for r in rows])
            cols = np.unique(grid.tree.query(xyz, k=[1,2,3])[1])
        else:
            cols = np.array([0])
        groups.append((start, torch.tensor(cols, dtype=torch.long), rows, b['scales'][idx],
                       torch.tensor([r['value'] for r in rows], dtype=torch.float32)))
    if sum(len(g[2]) for g in groups) != len(b['rows']):
        raise ValueError('Lost targets')
    return groups


def load_cache(cache, digest, plan, grid):
    meta = pinned(cache/'manifest.json', digest)
    if (meta['grid'] != grid.fingerprint or meta['encoder'] != plan['frozen_encoder']
            or meta['config'] != sha256(PLAN) or meta['torch'] != str(torch.__version__)):
        raise ValueError('Incompatible analyses')
    splits = {'train':[], 'validation':[]}
    seen = set()
    for w in meta['windows']:
        t = utc(w['issue'])
        calendar_check(t, w['split'])
        if t in seen or Path(w['file']).name != w['file']:
            raise ValueError('Repeated or ambiguous window')
        seen.add(t)
        a,b = load(cache/w['file'], w['digest'])
        if utc(a['issue']) != t or not torch.isfinite(a['background']).all():
            raise ValueError('Invalid inputs')
        groups = segments(grid, t, b, plan['segment_steps'])
        splits[w['split']].append((a,b,groups))
    if {k:len(v) for k,v in splits.items()} != plan['windows']:
        raise ValueError('Incomplete splits')
    return load(cache/'shared.pt', meta['shared']), splits


def window(net, grid, item, coefficient, probe=False):
    device = net.std.device
    a,b,groups = item
    a,b = move(a, device), move(b, device)
    t = utc(a['issue'])
    state, delta = a['state'], a['delta']
    if probe:
        state = state.detach().requires_grad_()
        delta = delta.detach().requires_grad_()
        a['latest'] = a['latest'].detach().requires_grad_()
        inputs = (state, delta, a['latest'])
    sums, events, pairs = [], 0, 0
    for start, cols, rows, scales, obs in groups:
        cols = cols.to(device)
        steps = 24//len(groups)
        profiles, station = [], []
        for i in range(start, start+steps+1):
            if i != start:
                state, delta = net.step(state, delta, a)
            p, s = net.decode(state, delta, a, i, cols)
            profiles.append(p)
            if i > start:
                station.append(s)
        section = slice(start,start+steps)
        mask = b['mask'][section] & a['covered'][start+1:start+steps+1]
        err = (torch.stack(station)-b['y'][section])/net.surface_std
        sloss = F.smooth_l1_loss(err[mask], torch.zeros_like(err[mask]), reduction='sum')/mask.sum().clamp_min(1)
        ploss = tail = sloss*0.
        if rows:
            x = torch.stack(profiles)
            support = torch.isfinite(x) & (x[..., 4:5] >= G0*net.terrain[None, :, None, None])
            frames = frames_for_scoring(x, support, t+3*start*HOUR)
            pred, valid = predict_profiles_batched(frames, grid, PRESSURE, rows)
            diff = ((pred[valid]-obs.to(device)[valid])/scales.to(device)[valid])
            ploss = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction='sum')/valid.sum().clamp_min(1)
            tail, count, n = extreme_loss(pred, valid, rows)
            pairs += count
            events += n
        value = (ploss + .5*sloss + coefficient*tail)/len(groups)
        if net.training:
            value.backward()
        sums.append(torch.stack([value.detach(),ploss.detach(),sloss.detach(),tail.detach()]))
        state, delta = state.detach(), delta.detach()
    total = torch.stack(sums).sum(0)
    total[1:] /= len(groups)
    if not torch.isfinite(total).all():
        raise FloatingPointError('Nonfinite objective')
    gradients = {}
    if probe:
        for name,x in zip(('state','delta','latest'),inputs,strict=True):
            gradients[name] = float(x.grad.norm())
        for name,x in net.named_parameters():
            gradients[name] = float(x.grad.norm())
        for name,x in [('profile',net.change.weight),('station',net.surface[2].weight)]:
            gradients.update({f'{name}_{i}':float(v) for i,v in enumerate(x.grad.norm(dim=1))})
        if not all(np.isfinite(v) and v>0 for v in gradients.values()):
            raise FloatingPointError(f'Gradient guard failed: {gradients}')
    return np.array([*total.tolist(),pairs,events]), gradients


def params(net):
    return {k:v.detach().cpu().clone() for k,v in net.named_parameters()}


def restore(net, state):
    if set(state) != set(dict(net.named_parameters())):
        raise ValueError('Unexpected trainable variables')
    with torch.no_grad():
        for name,p in net.named_parameters():
            if p.shape != state[name].shape or not torch.isfinite(state[name]).all():
                raise ValueError('Invalid checkpoint tensor')
            p.copy_(state[name])


def train(cache, digest, output):
    output.mkdir(exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    plan = read_json(PLAN)
    grid = build_grid(4)
    shared, splits = load_cache(cache, digest, plan, grid)
    identity = dict(plan=sha256(PLAN), manifest=digest, torch=str(torch.__version__),
                    device=str(device), python=platform.python_version(), cuda=torch.version.cuda,
                    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    print('Ready', identity, flush=True)
    chosen = {}
    for name,(controlled, coefficient) in plan['variants'].items():
        folder = output/name
        folder.mkdir()
        torch.manual_seed(plan['seed'])
        rng = np.random.default_rng(plan['seed'])
        net = AnomalyCore(grid, shared, controlled).to(device)
        initial = params(net)
        opt = torch.optim.AdamW(net.parameters(), lr=plan['lr'], weight_decay=plan['weight_decay'])
        best = float('inf')
        history = []
        for epoch in range(1,plan['epochs']+1):
            start = monotonic()
            net.train()
            train_values, val_values = [], []
            for j,i in enumerate(rng.permutation(len(splits['train']))):
                opt.zero_grad(set_to_none=True)
                value, grad = window(net, grid, splits['train'][i], coefficient, epoch==1 and j==0)
                if grad:
                    atomic_json(folder/'gradients.json',grad)
                torch.nn.utils.clip_grad_norm_(net.parameters(), plan['clip'], error_if_nonfinite=True)
                opt.step()
                train_values.append(value)
                if epoch == 1 and j in (0,5,11):
                    print(name,'step',j+1, round(monotonic()-start,2), value.tolist(),flush=True)
            net.eval()
            with torch.no_grad():
                for item in splits['validation']:
                    val_values.append(window(net,grid,item,.2)[0])
            def reduce(values):
                return dict(zip(('objective','profile','station','tail'),np.mean(values,0)[:4].tolist(),strict=True),
                            pairs=int(np.sum(values,0)[4]), events=int(np.sum(values,0)[5]))
            score = reduce(val_values)
            state = params(net)
            drift = {k:float((state[k]-initial[k]).norm()) for k in ('dynamic.weight','tendency.1.weight')}
            if not all(v>0 and np.isfinite(v) for v in drift.values()):
                raise RuntimeError('Dynamic weights did not update')
            entry = dict(epoch=epoch, train=reduce(train_values), validation=score, drift=drift,
                         seconds=monotonic()-start, gpu_peak=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
            dest = folder/f'epoch-{epoch:03d}.pt'
            torch.save(dict(identity=identity, epoch=epoch, variant=name, parameters=state,
                            optimizer=opt.state_dict(), rng=rng.bit_generator.state), dest)
            entry.update(file=dest.name, sha256=sha256(dest))
            history.append(entry)
            if score['objective'] < best:
                best = score['objective']
                chosen[name] = entry
            atomic_json(folder/'history.json', history)
            print(name,epoch,round(entry['seconds'],2),score,entry['gpu_peak'],flush=True)
    atomic_json(output/'selected.json', dict(identity=identity, selected=chosen, test_targets_read=False))
    print('Selected',sha256(output/'selected.json'),flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('digest')
    parser.add_argument('output',type=Path)
    train(**vars(parser.parse_args()))
