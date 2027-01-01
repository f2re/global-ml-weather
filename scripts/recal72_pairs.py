"""Match issued RECAL72 fields to the unchanged GRID72 and LOSS72 control samples."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from global_weather.grid import build_grid
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.energy_issuance import HOUR, stamp
from scripts.flow72_validate import revision
from scripts.grid72_report import stack
from scripts.grid72_stencil import stencil
from scripts.high72_map_check import _interpolate
from scripts.meteo_verify import sample
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_issue import CALENDARS, PLAN, SEALS, check_field, frozen
from scripts.recal72_metrics import PREVIOUS
from scripts.recal72_validate import mapped
from scripts.score_wind_extremes import verified
from scripts.season72_verify import _fields


def matched(folder, panels, key, cohort):
    """Use the complete sealed intersection. Never discard a row to accommodate a new model."""
    vectors = ['obs', 'base', 'noaa', 'persistence'] + ([] if cohort == 'late' else ['gfs'])
    blocks = []
    for panel, receipt in panels.items():
        item = receipt['cases'][key]
        arrays = read_arrays(verified(folder/panel/(key+'.npz'), item['sha256']), limit=32*1024**2)
        block = {k: arrays[k] for k in vectors}
        block['stable'] = arrays['new' if cohort == 'high' else 'stable']
        n = item['n']
        if (not n or any(v.shape != (n, 2) or not np.isfinite(v).all() for v in block.values())
                or arrays['coords'].shape != (n, 4) or not np.isfinite(arrays['coords']).all()):
            raise ValueError('Incomplete archived panel')
        blocks.append(dict(**block, coords=arrays['coords']))
    return stack(blocks)


def wind(grid, t, old, field, coords, expected):
    """Apply the same local ENU rotation and temporal brackets as the parent runs."""
    rows = [dict(latitude=lat, longitude=lon, pressure_pa=pa, observed_at=t+h*HOUR,
                 variable=v, units='m s-1') for lat, lon, pa, h in coords.tolist() for v in ('u', 'v')]
    values = sample(grid, t, dict(stable=old, new=field), rows)
    error = float(np.max(np.abs(values['stable'].reshape(-1, 2)-expected)))
    if not np.isfinite(error) or error > 2.e-5 or not np.isfinite(values['new']).all():
        raise ValueError(f'Changed vector operator or coverage: {error}')
    return values['new'].reshape(-1, 2).astype(float), error


def one(grid, t, batch, field, old, risk, model, cal, cut):
    check_field(field, old)
    coords = batch['coords']
    uv, difference = wind(grid, t, old, field, coords, batch['stable'])
    p = mapped(model, cal, t, stencil(grid, field[..., 2:4], coords))
    p['stable'] = mapped(model, cal, t, stencil(grid, old[..., 2:4], coords))['raw']
    actual = _interpolate(grid, risk, coords)
    delta = float(np.max(np.abs(actual-p['seasonal'])))
    if (not np.isfinite(delta) or delta > 1.e-12
            or not np.array_equal(actual >= cut, p['seasonal'] >= cut)):
        raise ValueError('Changed seasonal probability map')
    p['seasonal'] = actual
    result = dict(u=batch['obs'][:, 0], v=batch['obs'][:, 1], lat=coords[:, 0], pressure=coords[:, 2]/100.,
                  lead=(3*np.ceil(coords[:, 3]/3)).astype(int), **p)
    for k in ('stable', 'base', 'persistence', 'noaa', 'gfs', 'new'):
        if k in batch or k == 'new':
            name = 'flow' if k == 'base' else k
            result[name+'_u'], result[name+'_v'] = (uv if k == 'new' else batch[k]).T
    return result, dict(n=len(coords), stable_max_abs_ms=difference, map_max_abs=delta)


def compare(root, cohort, controls, original, issued):
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    cuts, cal, model = frozen(root, seal['thresholds'])
    if (seal['test_read'] is not False or seal['grid'] != grid.fingerprint or seal['plan'] != sha256(PLAN)
            or any(cuts[k] != seal[k] for k in ('selection', 'calibration'))):
        raise ValueError('Different issued forecasts')
    previous = PLAN.parent/PREVIOUS[cohort]
    result = read_json(previous/'results.json')
    refs = result['panel_hashes' if cohort == 'high' else 'panels_sha256']
    panels = {k: pinned(controls/k/'index.json', v) for k, v in refs.items()}
    dates = list(map(utc, read_json(PLAN.with_name(CALENDARS[cohort]+'.json'))['issues']))
    keys = {stamp(t, 'both') for t in dates}
    if any(v['issued'] != result['issued'] or set(v['cases']) != keys or v['panel'] != k
           for k, v in panels.items()):
        raise ValueError('Changed control panel')
    parent = read_json(PLAN.parent/SEALS[cohort]/'issued/issued.json')
    name = 'new' if cohort == 'high' else 'stable'
    out = root/'pairs'/cohort
    out.mkdir()
    files, checks = {}, {}
    for t in dates:
        key = stamp(t, 'both')
        case = seal['cases'][key]
        ref = parent['cases'][key]
        if (case['cohort'] != cohort or case['reference'] != ref['files'][name]
                or case['input_sites'] != ref['input_sites'] or case['initial'] != parent['initial']):
            raise ValueError('Mismatched paired analysis')
        old = _fields(original/'issued'/key, ref, grid, (name,))[name]
        field = _fields(root/'issued'/key, case, grid, ('new',))['new']
        risk = np.load(verified(root/'issued'/key/'seasonal.npy', case['files']['seasonal']),
                       mmap_mode='r', allow_pickle=False)
        data = matched(controls, panels, key, cohort)
        block, checks[key] = one(grid, t, data, field, old, risk, model, cal, cuts['thresholds']['seasonal'])
        path = out/f'{t:%Y%m%dT%H}.npz'
        with path.open('xb') as f:
            np.savez(f, **block)
        files[cohort+'/'+path.name] = sha256(path)
        print(cohort, key, checks[key], flush=True)
    return files, checks


def run(root, stable, archive, loss, issued):
    seal = pinned(root/'issued/issued.json', issued)
    out = root/'pairs'
    out.mkdir()
    files, checks = {}, {}
    groups = [('exchange', archive, archive), ('high', loss/'paired', stable),
              ('late', archive/'late', archive/'late')]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context('spawn')) as pool:
        tasks = [pool.submit(compare, root, *args, issued) for args in groups]
        for task in tasks:
            artifacts, trace = task.result()
            files.update(artifacts)
            checks.update(trace)
    if set(checks) != set(seal['cases']) or len(files) != 22:
        raise ValueError('Changed issue calendar')
    atomic_json(out/'index.json', dict(commit=revision(), plan=sha256(PLAN), thresholds=seal['thresholds'],
                                      issued=issued, files=files, checks=checks))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'stable', 'archive', 'loss'):
        parser.add_argument(key, type=Path)
    parser.add_argument('issued')
    run(**vars(parser.parse_args()))
