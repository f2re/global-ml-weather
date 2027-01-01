"""Replay predeclared wind forecasts and extract target-free RANK72 predictors."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from global_weather.grid import unit_xyz
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256, write_arrays
from scripts.anomaly_train import load
from scripts.flow72_validate import revision
from scripts.grid72_extract import archive
from scripts.grid72_fit import inputs
from scripts.grid72_report import stack
from scripts.guard72_features import forecast
from scripts.guard72_fit import historical
from scripts.guard72_zero import memory
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_calendar import PLAN
from scripts.rank72_features import physical
from scripts.season72_history import STATIONS
from scripts.stable72_fit_risk import above_terrain, partitions
from scripts.stable72_train import PLAN as STABLE, models

SUPPORT = ('nearby', 'freshness', 'analysed_wind', 'initial_increment', 'increment_ok')
FIELDS = ('u', 'v', 'pa', 'lat', 'lon', 'hours', 'month', 'year', 'issue')
LIMIT = 256*1024**2


def stations(axis):
    sites = pinned(axis/'dataset.json', STATIONS)['stations']
    return unit_xyz([r['latitude'] for r in sites], [r['longitude'] for r in sites])


def support(grid, sites, a, xy, pa, field):
    """Observed station wind age and local initial correction. No future or verified errors."""
    age = a['age'].cpu().numpy()[:, 2:4]
    if age.shape != (len(sites), 2) or not np.isin(age, np.arange(13)).all():
        raise ValueError('Unexpected surface analysis axis')
    ready = (age < 12).all(axis=1)
    nearest = np.zeros(len(xy))
    recent = np.zeros(len(xy))
    density = np.zeros(len(xy))
    if ready.any():
        tree = cKDTree(sites[ready])
        chord, idx = tree.query(xy)
        # Radius 500 km. Chord distances on the unit sphere.
        scale = 2*np.sin(500./(2*6371.))
        nearest = np.exp(-.5*(chord/scale)**2)
        recent = (1.-age[ready][idx].max(axis=1)/12.)*nearest
        density = np.log1p(tree.query_ball_point(xy, scale, return_length=True))/np.log(11.)
    from global_weather.vertical import PRESSURE_HPA
    level = np.abs(np.log(pa[:, None]/(100*np.array(PRESSURE_HPA)))).argmin(1)
    cell = grid.tree.query(xy)[1]
    increment = a['delta'].cpu().numpy()[cell, level, 2:4]
    valid = np.isfinite(increment).all(1) & np.isfinite(field[0, cell, level, 2:4]).all(1)
    magnitude = np.where(valid, np.hypot(*increment.T)/15., 0.)
    return dict(zip(SUPPORT, (density, recent, nearest, magnitude, valid.astype(float)), strict=True))


def predictors(grid, sites, a, field, query):
    """Point readout on coordinates only. Target speed is not a predictor."""
    if set(query) != set(FIELDS):
        raise ValueError('Only issued wind and coordinates are permitted')
    coords = np.column_stack([query[k] for k in ('lat', 'lon', 'pa', 'hours')])
    t = utc(a['issue'])
    if np.any(query['month'] != t.month) or np.any(query['year'] != t.year):
        raise ValueError('Wrong issue metadata')
    xy = unit_xyz(coords[:, 0], coords[:, 1])
    return dict(**query, **physical(grid, field, coords), **support(grid, sites, a, xy, query['pa'], field))


def setup(stable, net):
    plan = read_json(PLAN)
    pinned(STABLE, plan['stable_plan'])
    cfg, meta, grid, shared, device = archive(net)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    lock = pinned(stable/'fit/selected.json', plan['choice'])
    cores = models(stable, plan['choice'], cfg, grid, shared, device)
    return cfg, meta, grid, shared, device, lock, cores


def thermal_mask(wind, thermal, terrain):
    above = above_terrain(dict(aux=thermal), terrain)
    field = thermal.clone()
    field[..., 2:4] = wind[..., 2:4]
    return field.masked_fill(~above, float('nan')).cpu().numpy()


def states(work, meta, lock, seal):
    index = pinned(work/'states/index.json', seal)
    if index['labels_exported'] is not False or index['plan'] != sha256(PLAN):
        raise ValueError('Wrong RANK72 input archive')
    result = {}
    for split, original in partitions(meta, lock).items():
        rows = result[split] = [w for w in index['samples'] if w['split'] == split]
        if any(x['parent'] != w['digest'] or x['issue'] != w['issue']
               for w, x in zip(original, rows, strict=True)):
            raise ValueError('Changed analysis window or split')
    return result


def block_from_archive(grid, sites, a, field, data, i, expected):
    mask = data['issue'] == i
    y = data['event'][mask]
    if len(y) != expected['pairs'] or int(y.sum()) != expected['events']:
        raise ValueError('Changed paired sample')
    x = predictors(grid, sites, a, field, {k: data[k][mask] for k in FIELDS})
    # Longitude is only needed for collocation. Keep the training container
    # within the standard reader's 32-array limit.
    del x['lon']
    x.update(event=y, base=data['base'][mask])
    if len(x) > 32:
        raise ValueError('RANK72 design exceeds the NPZ member limit')
    return x


@torch.no_grad()
def prepare(root, work, guard, grid_archive, stable, net, flow, axis, states_sha, prior_sha):
    from scripts.stable72_fit_risk import baseline
    plan = read_json(PLAN)
    out = root/'design'
    out.mkdir()
    cfg, meta, grid, shared, device, lock, cores = setup(stable, net)
    sites = stations(axis)
    base = baseline(net, flow, cfg, grid, shared, device)
    windows = states(work, meta, lock, states_sha)
    prob = pinned(stable/'probability.json', plan['probability'])
    prior = pinned(work/'prior/samples/index.json', prior_sha)
    if prior['archives'] != plan['guard_archive'] or prior['test_read'] is not False:
        raise ValueError('Changed archive')
    item, extra = historical(guard, guard/'replay', 'train', plan['guard_train'])
    expanded = [w for w in prior['windows'] if w['issue'] in item['issues']]
    if len(expanded) != 72 or len(set(w['issue'] for w in expanded)) != 72:
        raise ValueError('Missing auxiliary forecasts')
    archived = inputs(grid_archive, plan['grid_inputs'])
    checks, files = {}, {}
    for split in ('train', 'validation'):
        blocks = []
        val = split == 'validation'
        cases = windows[split] + ([] if val else expanded)
        for i, w in enumerate(cases):
            added = i >= 72
            folder = work/'prior/samples' if added else work/'states'
            a = load(local_path(folder, w['file']), w['digest'])
            name = 'new' if val else 'aux'
            _, wind, uv = forecast(grid, cores[name], a, device)
            if added:
                record = item['issues'][w['issue']]
                expected = record['uv']
            else:
                record = prob['forecasts'][split][i]
                if record['issue'] != w['issue'] or record['window'] != w['parent']:
                    raise ValueError('Wrong archived issue')
                expected = record['uv_sha256'][name]
            if uv != expected or utc(a['issue']) != utc(w['issue']) or w['issue'] in checks:
                raise ValueError('Changed or repeated STABLE72 trajectory')
            thermal = wind
            if val:
                _, thermal, h = forecast(grid, base, a, device)
                if h != record['uv_sha256']['base']:
                    raise ValueError('Changed FLOW72 thermal forecast source')
            field = thermal_mask(wind, thermal, cores[name].terrain)
            block = block_from_archive(grid, sites, a, field, extra if added else archived[split], i, record)
            blocks.append(block)
            checks[w['issue']] = dict(split=split, uv=uv, core=name, n=len(block['event']))
            del wind, thermal, field
            memory(device)
            if i % 8 == 0:
                print(split, i, w['issue'], uv, flush=True)
        data = stack(blocks)
        path = out/(split+'.npz')
        write_arrays(path, **data)
        files[split] = dict(sha256=sha256(path), pairs=len(data['event']), events=int(data['event'].sum()),
                            issues=len(cases))
    atomic_json(out/'index.json', dict(plan=sha256(PLAN), commit=revision(), states=states_sha, prior=prior_sha,
                                       axis=STATIONS, checks=checks, files=files, test_read=False,
                                       device=str(device), **memory(device)))
    print('Design', sha256(out/'index.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'guard', 'grid_archive', 'stable', 'net', 'flow', 'axis'):
        parser.add_argument(key, type=Path)
    parser.add_argument('states_sha')
    parser.add_argument('prior_sha')
    prepare(**vars(parser.parse_args()))
