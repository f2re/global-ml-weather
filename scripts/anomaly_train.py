"""Paired 72-hour joint training. This process can only open sealed train/validation windows."""
from argparse import ArgumentParser
from numbers import Real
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


def calendar_check(issue, split, *, historical=False):
    if split not in ('train', 'validation'):
        raise ValueError('No test observations in training')
    start, stop = (2005 if historical else 2023, 2025) if split == 'train' else (2025, 2026)
    if issue-54*HOUR < utc(f'{start}-01-01T00:00:00Z') or issue+114*HOUR >= utc(f'{stop}-01-01T00:00:00Z'):
        raise ValueError('Split guard failed')


def segments(grid, issue, b, steps):
    if steps < 1 or 24 % steps:
        raise ValueError('Segments must cover 24 three-hour steps exactly')
    offsets = [utc(r['observed_at']) - issue for r in b['rows']]
    groups = []
    for start in range(0, 24, steps):
        lower, upper = 3*start*HOUR, 3*(start+steps)*HOUR
        idx = [i for i, offset in enumerate(offsets) if lower < offset <= upper]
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


def load_cache(cache, digest, plan, grid, *, historical=False, seasonal_plan=None):
    meta = pinned(cache/'manifest.json', digest)
    config = PLAN
    if historical:
        from scripts.season72_fetch import PLAN as season
        config = season if seasonal_plan is None else seasonal_plan
        if plan != read_json(config):
            raise ValueError('Unknown seasonal plan')
    if (meta['grid'] != grid.fingerprint or meta['encoder'] != plan['frozen_encoder']
            or meta['config'] != sha256(config) or meta['torch'] != str(torch.__version__)):
        raise ValueError('Incompatible analyses')
    splits = {'train':[], 'validation':[]}
    seen = set()
    for w in meta['windows']:
        t = utc(w['issue'])
        calendar_check(t, w['split'], historical=historical)
        if t in seen or Path(w['file']).name != w['file']:
            raise ValueError('Repeated or ambiguous window')
        seen.add(t)
        a,b = load(cache/w['file'], w['digest'])
        if seasonal_plan is not None:
            ps = b.get('target_surface_pa', [])
            if len(ps) != len(b['rows']) or any(
                    not 0 < row['pressure_pa'] <= p <= 120000
                    for row, p in zip(b['rows'], ps, strict=True)):
                raise ValueError('Missing or invalid measured surface pressure in NET72')
        if utc(a['issue']) != t or not torch.isfinite(a['background']).all():
            raise ValueError('Invalid inputs')
        if historical and (not b['rows'] or not b['mask'].any()
                           or any(not t < utc(r['observed_at']) <= t+72*HOUR for r in b['rows'])):
            raise ValueError('Incomplete or non-causal window')
        groups = segments(grid, t, b, plan['segment_steps'])
        splits[w['split']].append((a,b,groups))
    if {k:len(v) for k,v in splits.items()} != plan['windows']:
        raise ValueError('Incomplete splits')
    return load(cache/'shared.pt', meta['shared']), splits


def scoring_support(x, terrain, a, b):
    if 'target_surface_pa' in b:
        # NET72 labels have passed their own measured ps gate. H may use
        # above-terrain columns only, with fixed support before any optimizer step.
        phi = a['background'][0, ..., 4:5]
    else:
        phi = x[..., 4:5]
    return torch.isfinite(x) & (phi >= G0 * terrain[None, :, None, None])


def window(net, grid, item, coefficient, probe=False, *, strata=None, specialist=None, loss_weight=1.):
    if (not isinstance(loss_weight, Real) or isinstance(loss_weight, bool)
            or not np.isfinite(loss_weight) or loss_weight <= 0):
        raise ValueError('Window weight must be finite and strictly positive')
    if specialist is not None and (strata is None or specialist not in ('thermal', 'wind')):
        raise ValueError('Unregistered specialist loss')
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
    if strata is not None:
        from global_weather.strata_extremes import strata_loss
        extra_weight, pair_index = strata
        counts = torch.zeros((24, 3), dtype=torch.long, device=device)
    for start, cols, rows, scales, obs in groups:
        cols = cols.to(device)
        steps = 24//len(groups)
        profiles, station = [], []
        for i in range(start, start+steps+1):
            if i != start:
                state, delta = (net.step(state, delta, a) if strata is None or specialist is not None
                                else net.step(state, delta, a, i-1))
            p, s = net.decode(state, delta, a, i, cols)
            profiles.append(p)
            if i > start:
                station.append(s)
        section = slice(start,start+steps)
        mask = b['mask'][section] & a['covered'][start+1:start+steps+1]
        if specialist is not None:
            surface_wind = torch.tensor([False, False, True, True, False, False], device=device)
            mask = mask & (surface_wind if specialist == 'wind' else ~surface_wind)
        err = (torch.stack(station)-b['y'][section])/net.surface_std
        valid_errors = err[mask]
        sloss = F.smooth_l1_loss(valid_errors, torch.zeros_like(valid_errors),
                                 reduction='sum') / mask.sum().clamp_min(1)
        ploss = tail = sloss*0.
        if rows:
            x = torch.stack(profiles)
            support = scoring_support(x, net.terrain, a, b)
            frames = frames_for_scoring(x, support, t+3*start*HOUR)
            pred, valid = predict_profiles_batched(frames, grid, PRESSURE, rows)
            if specialist is not None:
                # Heights only define upper wind membership. No height error enters wind loss.
                uv = torch.tensor([r['variable'] in ('u', 'v') for r in rows], device=device)
                valid = valid & (uv if specialist == 'wind' else ~uv)
            diff = ((pred[valid]-obs.to(device)[valid])/scales.to(device)[valid])
            ploss = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction='sum')/valid.sum().clamp_min(1)
            if specialist != 'thermal':
                tail, count, n = extreme_loss(pred, valid, rows)
                pairs += count
                events += n
        objective = ploss + .5*sloss + coefficient*tail
        if strata is not None:
            extra = sloss*0.
            if rows and specialist != 'thermal':
                extra, support_counts = strata_loss(pred, valid, pair_index[start].to(device))
                counts += support_counts
            objective = objective + extra_weight*extra
        value = objective/len(groups)
        if net.training:
            # One date weight for every segment. Report the original, unweighted losses.
            weighted = value if loss_weight == 1. else value * float(loss_weight)
            weighted.backward()
        values = [value.detach(), ploss.detach(), sloss.detach(), tail.detach()]
        if strata is not None:
            values.append(extra.detach())
        sums.append(torch.stack(values))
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
            gradients.update({f'{name}_{i}':float(v) for i,v in enumerate(x.grad.norm(dim=1))
                              if specialist is None or (i in (2, 3)) == (specialist == 'wind')})
        if not all(np.isfinite(v) and v>0 for v in gradients.values()):
            raise FloatingPointError(f'Gradient guard failed: {gradients}')
    if strata is not None:
        return np.array([*total.tolist(), pairs, events]), gradients, counts.cpu().numpy()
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


def train(cache, digest, output, *, transport=False, historical=False, seasonal_plan=None):
    if seasonal_plan is not None and (not historical or transport):
        raise ValueError('A seasonal plan requires historical joint training')
    output.mkdir(exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    config = PLAN
    if historical:
        from scripts.season72_fetch import PLAN as season
        config = season if seasonal_plan is None else seasonal_plan
    plan = read_json(config)
    grid = build_grid(4)
    shared, splits = load_cache(cache, digest, plan, grid, historical=historical, seasonal_plan=seasonal_plan)
    variants = plan['variants']
    identity = dict(plan=sha256(config), manifest=digest, torch=str(torch.__version__),
                    device=str(device), python=platform.python_version(), cuda=torch.version.cuda,
                    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    if transport:
        from global_weather.anomaly_transport import TransportCore, prepare
        experiment = Path("experiments/measured-profile-scale/meteo72.json")
        if digest != read_json(experiment)['cache']:
            raise ValueError('Unregistered analysis archive')
        identity['transport'] = sha256(experiment)
        variants = {'transport': plan['variants']['tail']}
        for key, entries in splits.items():
            splits[key] = [(prepare(grid, a, shared['terrain']), b, groups)
                           for a, b, groups in entries]
    print('Ready', identity, flush=True)
    chosen = {}
    for name,(controlled, coefficient) in variants.items():
        folder = output/name
        folder.mkdir()
        torch.manual_seed(plan['seed'])
        rng = np.random.default_rng(plan['seed'])
        net = (TransportCore(grid, shared) if transport else AnomalyCore(grid, shared, controlled)).to(device)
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
    selection = dict(identity=identity, selected=chosen, test_targets_read=False)
    if seasonal_plan is not None:
        selection['receipts'] = {name: {f: sha256(output/name/f) for f in ('history.json', 'gradients.json')}
                                 for name in variants}
    atomic_json(output/'selected.json', selection)
    print('Selected',sha256(output/'selected.json'),flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('digest')
    parser.add_argument('output',type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--transport', action='store_true')
    modes.add_argument('--historical', action='store_true')
    train(**vars(parser.parse_args()))
