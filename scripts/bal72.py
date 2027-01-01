"""Frozen-weight BAL72. Select on 2025 and issue a separate, target-free 2026 forecast."""
import argparse
from itertools import product
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from global_weather.balanced_wind import build
from global_weather.joint_forecast_physics import apply_forecast_physics, G0
from global_weather.joint_monthly_verification import _climate_frame
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import load, move, calendar_check
from scripts.bal72_calendar import PLAN, calendar
from scripts.energy_issuance import checked_load, HOUR, PRESSURE, stamp, validate_history
from scripts.meteo_profile_metrics import ProfileMetrics
from scripts.meteo_verify import collocate, sample
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import Replay
from scripts.season72_fetch import PLAN as PREVIOUS
from scripts.season72_issue import selected
from scripts.season72_prepare import analysis

METHODS = ('base', 'new', 'cold', 'noaa', 'persistence', 'dense', 'surface', 'initial', 'spread')


def variants(cfg):
    factors = cfg['factors']
    return {f"p{p}_s{int(s)}_{b}": (p, s, b) for p, s, b in
            product(factors['profile_limit'], factors['surface'], factors['balance'])}


def rank(summary, cfg):
    """Equal ratios on the intersection. Extra coverage cannot mask systematic errors."""
    result = {}
    for arm in variants(cfg):
        ratio, reasons = {}, []
        for channel in [*cfg['metrics'], 'upper_v']:
            row = (summary['by_height_m']['gt25']['v'] if channel == 'upper_v'
                   else summary['total'][channel])
            ref = 'p2000_s0_off'
            if not row['n'] and channel == 'upper_v':
                continue
            if not row['n'] or not row['rmse'][ref] or not np.isfinite(row['rmse'][arm]):
                raise ValueError('No usable validation comparison')
            ratio[channel] = row['rmse'][arm]/row['rmse'][ref]
            if ratio[channel] > 1.01:
                reasons.append('regression_'+channel)
            if row['available'][arm] < .99*row['available'][ref]:
                reasons.append('coverage_'+channel)
        score = sum(ratio[k] for k in cfg['metrics'])/len(cfg['metrics'])
        result[arm] = dict(score=score, ratios=ratio, rejected=reasons)
    best = min((a for a in result if not result[a]['rejected']), key=lambda a: result[a]['score'])
    return best, result


def norm(v, mass):
    return (mass*v.double().square().sum(-1)).sum(0).sqrt()


def budgeted(before, after, injection, mass):
    """Mass norm after each step cannot grow beyond the prescribed increment.

    Triangle inequality for sqrt(2*g*E), mass = cell area times layer dp.
    A zero increment recovers the previous per-level energy guard. Model
    dissipation is retained. The added energy is external analysis work.
    """
    spent = norm(injection, mass)
    limit = norm(before, mass) + spent
    actual = norm(after, mass)
    if (not torch.isfinite(actual).all() or not torch.isfinite(limit).all()
            or (actual > limit + 6e-7*limit.clamp_min(1.)).any()):
        raise FloatingPointError('BAL72 energy overshoot')
    return spent


def simulate(net, model, a, correction, mode, diagnostics=False):
    if mode not in ('off', 'initial', 'spread'):
        raise ValueError('Invalid balance mode')
    a = move(a, net.std.device)
    state, delta = a['state'], a['delta'].clone()
    mass = net.supported_mass(a)
    source = torch.as_tensor(correction, device=net.std.device)
    if not torch.isfinite(source).all() or torch.linalg.vector_norm(source, dim=-1).max() > 4.00001:
        raise ValueError('Unbounded correction')
    initial = norm(delta[..., 2:4], mass)
    if mode == 'initial':
        delta[..., 2:4] += source
    allowance = initial + (norm(source, mass) if mode != 'off' else 0.)
    zero = torch.zeros_like(source)
    trajectory, energy = [], []
    for i in range(25):
        if i:
            old = delta[..., 2:4]
            state, delta = net.step(state, delta, a)
            injection = source/8 if mode == 'spread' and i <= 8 else zero
            delta[..., 2:4] += injection
            budgeted(old, delta[..., 2:4], injection, mass)
        level = norm(delta[..., 2:4], mass)
        if (level > allowance + 2e-5*allowance.clamp_min(1.)).any():
            raise FloatingPointError('Exceeded whole-forecast allowance')
        energy.append(level.square().sum()/(2*G0))
        trajectory.append(net.decode(state, delta, a, i)[0])
    raw = torch.stack(trajectory).cpu().numpy()
    if (raw.shape != (25, model.grid.n_cells, 37, 6) or not np.isfinite(raw[..., :5]).all()
            or (raw[..., 0] <= 0).any() or (raw[..., 1] < 0).any() or (raw[..., 1] >= 1).any()
            or np.isfinite(raw[..., 5]).any()):
        raise ValueError('Invalid atmospheric state')
    stats = dict(energy_j=torch.stack(energy).tolist(), budget_j=float(allowance.square().sum()/(2*G0)))
    terrain = model.terrain_elevation_m.cpu().numpy()
    if diagnostics:
        raw, _, physics = apply_forecast_physics(raw, np.isfinite(raw), model.grid, terrain, copy=False)
        stats.update(hydrostatic=physics['hydrostatic_residual'], continuity=physics['continuity_residual'],
                     max_abs_omega=float(np.nanmax(np.abs(raw[1:, ..., 5]))))
    else:
        raw[raw[..., 4] < G0*terrain[:, None]] = np.nan
    stats.update(wind_peak=float(np.nanmax(np.hypot(raw[..., 2], raw[..., 3]))))
    return raw, stats


def history(src, model, t, limit, excluded):
    x, mask, rows = src.forecast_history(t, limit=limit, policy=model.physical_policy)
    validate_history(x, mask, rows, t)
    sites = sorted({r['station_id'] for r in rows})
    if (set(sites).intersection(excluded) or len({r['observation_id'] for r in rows}) != len(rows)
            or any(utc(r['available_at']) < utc(r['observed_at']) for r in rows)):
        raise ValueError('Invalid or overlapping history')
    return x, mask, rows, sites


def forecasts(ctx, src, t, requested, validation):
    model, data, climate, net, excluded = ctx
    cases = {}
    for name, args in requested.items():
        p, surface, balance = args
        cases.setdefault((p, surface), []).append((name, balance))
    for (p, surface), active in cases.items():
        x, mask, rows, sites = history(src, model, t, p, excluded)
        arm = 'cold' if surface == 'cold' else 'both'
        a, updates = analysis(model, data, climate, t, x, mask, rows, arm, surface=surface is True)
        delta = a['delta'].numpy()
        d = build(model.grid, PRESSURE, model.terrain_elevation_m.cpu().numpy(), a['background'][0].numpy(), delta)
        for name, mode in active:
            raw, stats = simulate(net, model, a, d, mode, diagnostics=not validation and name in ('base', 'new'))
            stats.update(inputs=len(rows) if arm != 'cold' else 0, sites=sites if arm != 'cold' else [],
                         updates=updates, correction_max=float(np.linalg.norm(d, axis=-1).max()) if mode != 'off' else 0.)
            yield name, raw, stats
            if name == 'base':
                yield 'persistence', np.broadcast_to(raw[0], raw.shape), {}


def validate(ctx, old, root, cfg, cache, identity):
    model, data, *_ = ctx
    out = root/'validation'
    out.mkdir(exist_ok=False)
    metrics = ProfileMetrics(PRESSURE)
    cases = {}
    for w in cache['windows']:
        if w['split'] != 'validation':
            continue
        t = utc(w['issue'])
        calendar_check(t, 'validation', historical=True)
        if t.year != 2025 or w['issue'] in cases:
            raise ValueError('Invalid validation calendar')
        # The previously sealed validation targets are never forwarded to the forecast model.
        _, targets = load(old/'cache'/w['file'], w['digest'])
        coords, truth, pos, unique = collocate(targets['rows'], t)
        pred, stats = {}, {}
        start = monotonic()
        for arm, raw, row in forecasts(ctx, data, t, variants(cfg), True):
            pred[arm] = np.full_like(truth, np.nan)
            pred[arm][pos] = sample(model.grid, t, {arm: raw}, unique)[arm]
            stats[arm] = row
        if set(pred) != set(variants(cfg)):
            raise ValueError('Missing candidate')
        metrics.add(coords, truth, np.isfinite(truth), pred)
        cases[w['issue']] = stats
        print(t, len(unique), round(monotonic()-start, 1), flush=True)
    if len(cases) != 16:
        raise ValueError('Missing validation windows')
    summary = metrics.summary()
    best, result = rank(summary, cfg)
    atomic_json(out/'profiles.json', summary)
    atomic_json(out/'cases.json', cases)
    data.verify()
    model.climatology.verify_sources()
    atomic_json(out/'choice.json', dict(identity=identity, best=best, ranking=result, test_read=False,
                profiles=sha256(out/'profiles.json'), cases=sha256(out/'cases.json')))
    print('Selected', best, sha256(out/'choice.json'), flush=True)


def issue(ctx, replay, root, cfg, identity, choice):
    model = ctx[0]
    meta = pinned(root/'validation/choice.json', choice)
    metrics = pinned(root/'validation/profiles.json', meta['profiles'])
    winner, ranking = rank(metrics, cfg)
    if (meta['test_read'] is not False or meta['identity'] != identity or winner != meta['best']
            or ranking != meta['ranking'] or meta['cases'] != sha256(root/'validation/cases.json')):
        raise ValueError('Unverified validation decision')
    out = root/'issued'
    out.mkdir(exist_ok=False)
    cases = {}
    arms = dict(base=(2000, False, 'off'), new=variants(cfg)[winner], cold=(2000, 'cold', 'off'),
                dense=(12000, False, 'off'), surface=(2000, True, 'off'), initial=(2000, False, 'initial'),
                spread=(2000, False, 'spread'))
    for t in calendar(cfg):
        key = stamp(t, 'both')
        folder = out/key
        folder.mkdir()
        cases[key] = dict(files={}, stats={})
        case = cases[key]
        def save(name, raw):
            path = folder/(name+'.npy')
            with path.open('xb') as f:
                np.save(f, raw, allow_pickle=False)
            case['files'][name] = sha256(path)
        frames = [_climate_frame(model, t+i*HOUR) for i in range(0, 73, 3)]
        save('noaa', np.stack([np.where(f.profile_variable_mask.numpy(), f.profiles.numpy(), np.nan)
                               for f in frames]))
        for arm, raw, stats in forecasts(ctx, replay, t, arms, False):
            save(arm, raw)
            case['stats'][arm] = stats
        if set(case['files']) != set(METHODS):
            raise ValueError('Missing forecast')
        case['input_sites'] = sorted({s for row in case['stats'].values() for s in row.get('sites', [])})
        print(key, winner, len(case['input_sites']), case['stats']['new']['wind_peak'], flush=True)
    replay.history.verify()
    model.climatology.verify_sources()
    atomic_json(out/'issued.json', dict(cases=cases, identity=identity, plan=sha256(PLAN), grid=model.grid.fingerprint,
                choice=choice, best=winner, selection=cfg['selection'], test_read=False))
    print('Issued', sha256(out/'issued.json'), flush=True)


@torch.no_grad()
def run(train, wp, add, old, root, choice):
    cfg = read_json(PLAN)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    cache = pinned(old/'cache/manifest.json', cfg['cache'])
    shared = load(old/'cache/shared.pt', cache['shared'])
    model, data, climate, archive = checked_load(train, wp, add)
    grid = model.grid
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = selected(old/'fit', cfg['selection'], device, grid, shared, cfg['cache'])
    if (cache['grid'] != grid.fingerprint or cache['encoder'] != model.frozen_checkpoint_sha256
            or read_json(old/'fit/selected.json')['selected']['expanded']['sha256'] != cfg['checkpoint']):
        raise ValueError('Incompatible encoder or selected weights')
    ctx = model, data, climate, net, set(read_json(PREVIOUS)['holdout'])
    identity = dict(plan=sha256(PLAN), commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                    cache=cfg['cache'], checkpoint=cfg['checkpoint'], grid=grid.fingerprint,
                    torch=str(torch.__version__), device=device.type)
    if choice:
        issue(ctx, Replay(data, archive), root, cfg, identity, choice)
    else:
        validate(ctx, old, root, cfg, cache, identity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('train', 'wp', 'add', 'old', 'root'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--choice')
    run(**vars(parser.parse_args()))
