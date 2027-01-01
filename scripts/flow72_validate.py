"""Select FLOW72 dynamics on the NET72 validation windows with frozen weights."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from global_weather.flow_core import FlowCore, prepare_flow
from global_weather.flow_energy import diagnostics
from global_weather.grid import build_grid
from global_weather.joint_forecast_physics import G0, apply_forecast_physics
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from scripts.anomaly_train import load, move
from scripts.energy_issuance import PRESSURE
from scripts.flow72_calendar import PLAN, schedule
from scripts.meteo_profile_metrics import ProfileMetrics
from scripts.meteo_verify import collocate, sample
from scripts.net72_issue import same_initial
from scripts.net72_train import PLAN as NET, selected, validate_archive
from scripts.prepare_qc_retraining import pinned

WEIGHTS = dict(u=2, v=2, wind_speed=1, temperature=1, specific_humidity=1, height=1)


def revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def setup(net):
    cfg = read_json(PLAN)
    schedule(cfg)
    meta = pinned(net/'cache/manifest.json', cfg['cache'])
    validate_archive(meta, read_json(NET))
    grid = build_grid(4)
    choice = pinned(net/'fit/selected.json', cfg['selection'])
    if (meta['config'] != sha256(NET) or meta['test_read'] is not False or meta['grid'] != grid.fingerprint
            or choice['selected']['expanded']['sha256'] != cfg['checkpoint']):
        raise ValueError('Changed NET72 archive or weights')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        limit = cfg['budget']['vram_gib']*2**30
        if torch.cuda.mem_get_info()[0] < limit:
            raise MemoryError('Insufficient free CUDA memory')
        torch.cuda.set_per_process_memory_fraction(limit/torch.cuda.get_device_properties(0).total_memory)
    shared = load(net/'cache/shared.pt', meta['shared'])
    baseline = selected(net/'fit', cfg['selection'], device, grid, shared, cfg['cache'])
    torch.manual_seed(cfg['seed'])
    models = {}
    for name, factors in cfg['variants'].items():
        model = FlowCore(grid, shared, **dict(zip(cfg['factors'], factors, strict=True)))
        model.load_state_dict(baseline.state_dict(), strict=True)
        models[name] = model.to(device).eval()
    return cfg, meta, grid, models, device


def evolve(model, a, grid, physics=False, *, indexed=False):
    mass = model.supported_mass(a)
    state, delta = a['state'], a['delta']
    winds, profiles = [], []
    for i in range(25):
        if i:
            state, delta = model.step(state, delta, a, i-1) if indexed else model.step(state, delta, a)
        winds.append(delta[..., 2:4])
        profiles.append(model.decode(state, delta, a, i)[0])
    field = torch.stack(profiles).cpu().numpy()
    if (field.shape != (25, grid.n_cells, 37, 6) or not np.isfinite(field[..., :5]).all()
            or (field[..., 0] <= 0).any() or (field[..., 1] < 0).any() or (field[..., 1] >= 1).any()):
        raise FloatingPointError('Invalid prognostic fields')
    terrain = model.terrain.cpu().numpy()
    info = diagnostics(mass, winds)
    if physics:
        field, _, result = apply_forecast_physics(field, np.isfinite(field), grid, terrain, copy=False)
        info.update(hydrostatic=result['hydrostatic_residual'], continuity=result['continuity_residual'],
                    max_abs_omega=float(np.nanmax(np.abs(field[1:, ..., 5]))))
    else:
        field[field[..., 4] < G0*terrain[:, None]] = np.nan
    info['wind_peak'] = float(np.nanmax(np.hypot(field[..., 2], field[..., 3])))
    return field, info


def rank(summary, cfg):
    scores = {}
    for name in cfg['variants']:
        ratios, flags = {}, []
        for key in WEIGHTS:
            row = summary['total'][key]
            ref = row['rmse']['persistence']
            value = row['rmse'][name]
            if (not row['n'] or not ref or value is None or ref <= 0 or value < 0
                    or not np.isfinite([value, ref]).all()):
                raise ValueError('Missing common validation support')
            ratios[key] = value/ref
            if row['available'][name] < .99*row['available']['base']:
                flags.append('coverage_'+key)
        upper = summary['by_height_m']['gt25']['v']
        if upper['n']:
            for ref in ('base', 'persistence'):
                if upper['rmse'][name] > upper['rmse'][ref]:
                    flags.append('upper_v_vs_'+ref)
        score = sum(v*ratios[k] for k, v in WEIGHTS.items())/sum(WEIGHTS.values())
        scores[name] = dict(score=score, ratios=ratios, flags=flags, upper_n=upper['n'])
    best = min(cfg['eligible'], key=lambda k: scores[k]['score'])
    return best, scores


def guarded_rows(targets):
    rows = targets['rows']
    ps = targets['target_surface_pa']
    if not rows or any(not 0 < r['pressure_pa'] <= p <= 120000
                       for r, p in zip(rows, ps, strict=True)):
        raise ValueError('Missing observed surface pressure')
    return rows


@torch.no_grad()
def validate(net, root):
    start = monotonic()
    cfg, meta, grid, models, device = setup(net)
    out = root/'validation'
    out.mkdir()
    report = ProfileMetrics(PRESSURE)
    cases = {}
    for w in meta['windows']:
        if w['split'] != 'validation':
            continue
        t = utc(w['issue'])
        a, targets = load(local_path(net/'cache', w['file']), w['digest'])
        if utc(a['issue']) != t or t.year != 2025:
            raise ValueError('Shifted validation date')
        coords, truth, pos, rows = collocate(guarded_rows(targets), t)
        a = move(prepare_flow(grid, a, models['base'].terrain), device)
        scores, energy = {}, {}

        def score(name, x):
            values = np.full_like(truth, np.nan)
            values[pos] = sample(grid, t, {name: x}, rows)[name]
            scores[name] = values

        for name, model in models.items():
            raw, energy[name] = evolve(model, a, grid)
            if name == 'base':
                first = raw[:1].copy()
                score('persistence', np.broadcast_to(first, raw.shape).copy())
            else:
                same_initial(first, raw)
            score(name, raw)
            del raw
        report.add(coords, truth, np.isfinite(truth), scores)
        cases[t.isoformat()] = energy
        print(t, len(rows), round(monotonic()-start, 1), flush=True)
    summary = report.summary()
    best, scores = rank(summary, cfg)
    atomic_json(out/'metrics.json', summary)
    atomic_json(out/'energy.json', cases)
    atomic_json(out/'choice.json', dict(best=best, ranking=scores, plan=sha256(PLAN),
                cache=cfg['cache'], selection=cfg['selection'], commit=revision(), device=str(device),
                metrics=sha256(out/'metrics.json'), energy=sha256(out/'energy.json'),
                windows=len(cases), test_read=False, weights_updated=False))
    print('Winner', best, scores[best], flush=True)
    print('Choice', sha256(out/'choice.json'))


def read_choice(root, digest, cfg):
    path = root/'validation'
    row = pinned(path/'choice.json', digest)
    metric = pinned(path/'metrics.json', row['metrics'])
    if (row['plan'] != sha256(PLAN) or row['test_read'] is not False or row['weights_updated'] is not False
            or row['windows'] != 16 or row['cache'] != cfg['cache'] or row['selection'] != cfg['selection']
            or row['energy'] != sha256(path/'energy.json') or rank(metric, cfg) != (row['best'], row['ranking'])):
        raise ValueError('Unverified dynamics selection')
    return row


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('net', type=Path)
    parser.add_argument('root', type=Path)
    validate(**vars(parser.parse_args()))
