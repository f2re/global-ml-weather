"""Freeze and compare corrected probability maps on unmodified STABLE72 winds."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256 as hash_bytes
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from global_weather.grid import build_grid, latlon
from global_weather.observations import utc
from global_weather.pipeline.io import artifact, atomic_json, read_arrays, read_json, sha256
from scripts.cross72_metrics import PLAN
from scripts.cross72_validate import inputs
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.high72_map_check import _interpolate
from scripts.loss72_export import probabilities
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_calibrate import apply
from scripts.recal72_issue import CALENDARS, SEALS
from scripts.recal72_metrics import PREVIOUS
from scripts.recal72_pairs import matched
from scripts.season72_verify import _fields


def maps(field, grid, t, model, calibration):
    raw = probabilities(field, latlon(grid.xyz), t, model)
    expected = np.isfinite(field[..., 2:4]).all(-1)
    expected[0] = False
    result = {k: apply(raw, t, calibration[k]) for k in ('global', 'seasonal')}
    if any(not np.array_equal(np.isfinite(v), expected) or np.isinf(v).any()
           or np.any((v < 0) | (v > 1)) for v in result.values()):
        raise ValueError('Invalid probability mask')
    return result


def issue(source, cohort, grid, t, model, calibration):
    key = stamp(t, 'both')
    ref = read_json(PLAN.parent/SEALS[cohort]/'issued/issued.json')
    if (ref['grid'] != grid.fingerprint or ref['choice'] != calibration['choice']
            or ref['test_read'] is not False):
        raise ValueError('Wrong baseline')
    name = 'new' if cohort == 'high' else 'stable'
    case = ref['cases'][key]
    field = _fields(source/'issued'/key, case, grid, (name,))[name]
    result = maps(field, grid, t, model, calibration)
    hashes = {k: hash_bytes(np.ascontiguousarray(v, dtype='<f8')).hexdigest() for k, v in result.items()}
    return result, dict(wind=case['files'][name], maps=hashes, cohort=cohort)


def frozen(root):
    h = sha256(PLAN.parent/'cross72/thresholds.json')
    cuts = pinned(root/'thresholds.json', h)
    if cuts['test_read'] is not False or cuts['plan'] != sha256(PLAN):
        raise ValueError('Unfrozen thresholds')
    return h


def times(cohort):
    return list(map(utc, read_json(PLAN.with_name(CALENDARS[cohort]+'.json'))['issues']))


def seal(root, recal, stable, archive):
    """Compute all map hashes before opening any paired 2026 observations."""
    dest = root/'issued.json'
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    h = frozen(root)
    model, cal, _ = inputs(recal, stable)
    grid = build_grid(4)
    cases = {}
    for cohort, source in [('exchange', archive), ('high', stable), ('late', archive/'late')]:
        for t in times(cohort):
            key = stamp(t, 'both')
            _, cases[key] = issue(source, cohort, grid, t, model['model'], cal)
            print(key, cases[key]['maps']['seasonal'], flush=True)
    if len(cases) != 22:
        raise ValueError('Changed release set')
    atomic_json(dest, dict(commit=revision(), plan=sha256(PLAN), thresholds=h, cases=cases,
                           encoding='C-contiguous float64 little endian, including NaNs', test_read=False))
    print('Issued', sha256(dest), flush=True)


def compare(root, recal, stable, cohort, source, panel_root, receipt):
    prior = pinned(recal/'pairs/index.json', read_json(PLAN)['pairs'])
    seal_record = pinned(root/'issued.json', receipt)
    if (seal_record['test_read'] is not False or seal_record['thresholds'] != frozen(root)
            or seal_record['plan'] != sha256(PLAN)):
        raise ValueError('Unsealed probability forecast')
    prob, cal, _ = inputs(recal, stable)
    grid = build_grid(4)
    parent = read_json(PLAN.parent/PREVIOUS[cohort]/'results.json')
    refs = parent['panel_hashes' if cohort == 'high' else 'panels_sha256']
    panels = {k: pinned(panel_root/k/'index.json', h) for k, h in refs.items()}
    out = root/'pairs'/cohort
    out.mkdir()
    files = {}
    for t in times(cohort):
        key = stamp(t, 'both')
        predictions, meta = issue(source, cohort, grid, t, prob['model'], cal)
        if meta != seal_record['cases'][key]:
            raise ValueError('Map replay failed')
        name = f'{cohort}/{t:%Y%m%dT%H}.npz'
        ref = artifact(recal/'pairs', dict(path=name, sha256=prior['files'][name]))
        x = read_arrays(ref, limit=64*1024**2)
        data = matched(panel_root, panels, key, cohort)
        if any(not np.array_equal(data[k], np.column_stack((x[u], x[v])))
               for k, u, v in [('obs', 'u', 'v'), ('stable', 'stable_u', 'stable_v'),
                               ('base', 'flow_u', 'flow_v')]):
            raise ValueError('Changed control rows')
        block = {k: x[k] for k in ('u', 'v', 'lat', 'lead', 'pressure', 'stable', 'flow_u', 'flow_v')}
        block['recal'] = x['seasonal']
        for k, field in predictions.items():
            block[k] = _interpolate(grid, field, data['coords'])
            if not np.isfinite(block[k]).all():
                raise ValueError('Lost probability support')
        path = root/'pairs'/name
        with path.open('xb') as f:
            np.savez(f, **block)
        files[name] = sha256(path)
        print(name, len(x['u']), flush=True)
    return files


def run(root, recal, stable, archive, loss, receipt):
    (root/'pairs').mkdir()
    folders = [('exchange', archive, archive), ('high', stable, loss/'paired'),
               ('late', archive/'late', archive/'late')]
    files = {}
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context('spawn')) as pool:
        jobs = [pool.submit(compare, root, recal, stable, *args, receipt) for args in folders]
        for job in jobs:
            files.update(job.result())
    if len(files) != 22:
        raise ValueError('Missing paired issues')
    atomic_json(root/'pairs/index.json', dict(commit=revision(), plan=sha256(PLAN), thresholds=frozen(root),
                                              issued=receipt, files=files))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'recal', 'stable', 'archive'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--loss', type=Path)
    parser.add_argument('--receipt')
    args = vars(parser.parse_args())
    if args['receipt'] and args['loss']:
        run(**args)
    elif not args['receipt'] and not args['loss']:
        seal(*(args[k] for k in ('root', 'recal', 'stable', 'archive')))
    else:
        parser.error('Supply both verification arguments or neither')
