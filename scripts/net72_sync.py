"""Independent synoptic analysis check, without changing NET72 forecast cycles."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.anomaly_core import AnomalyCore
from global_weather.grid import build_grid
from global_weather.joint_forecast_physics import G0
from global_weather.joint_monthly_verification import _climate_frame
from global_weather.joint_observation_data import admitted_profiles
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from scripts.anomaly_train import load
from scripts.bal72 import history
from scripts.energy_issuance import HOUR, checked_load, stamp, validate_history
from scripts.net72_calendar import PLAN, calendar
from scripts.net72_decode import extract
from scripts.net72_external import validate_sites
from scripts.net72_initial import assess, cohort
from scripts.net72_inputs import (INPUTS, check_context, counts, extra, unique, verify_pack)
from scripts.net72_train import SHARED
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import Replay
from scripts.score_wind_extremes import verified
from scripts.season72_prepare import analysis

SYNC = PLAN.with_name('net72-sync.json')


def origins():
    plan = read_json(SYNC)
    if plan['parent'] != sha256(PLAN) or plan['shift_hours'] != -6:
        raise ValueError('Unregistered synoptic analysis times')
    return [t - 6*HOUR for t in calendar(read_json(PLAN))]


def restage(root, work, dates, cfg):
    # The 06/18 archive slices have the wrong causal cutoff. Re-read the raw
    # input stations. Never open an evaluation station while building fields.
    expected = verify_pack(root, cfg, 'y2d', INPUTS)
    sources = pinned(root/'y2d/index.json', pinned(root/'pack-y2d/index.json', INPUTS)['sources'])
    (work/'y2d').mkdir()
    (work/'pack-y2d').mkdir()
    with ProcessPoolExecutor(max_workers=4) as workers:
        jobs = {}
        for site, item in sources['sources'].items():
            name = site+'.zip'
            (work/'y2d'/name).hardlink_to(local_path(root/'y2d', name))
            jobs[site] = workers.submit(extract, work, 'y2d', dates, site, item)
        index = {site: job.result() for site, job in jobs.items()}
    if {s: x['source'] for s, x in index.items()} != {s: x['source'] for s, x in expected.items()}:
        raise ValueError('Input archives changed')
    atomic_json(work/'pack-y2d/index.json', index)
    return index


def frame(net, a):
    # At i=0 the profile decoder uses only initial anomalies, background,
    # fixed scales and terrain. No learned tendency or surface readout feeds it.
    raw = net.decode(a['state'], a['delta'], a, 0)[0].cpu().numpy()
    if not np.isfinite(raw[..., :5]).all():
        raise ValueError('Nonfinite synoptic analysis')
    raw[raw[..., 4] < G0*net.terrain.cpu().numpy()[:, None]] = np.nan
    return raw


@torch.no_grad()
def build(root, old, train, wp, add, cache):
    if torch.cuda.is_available():
        raise ValueError('Synoptic check is CPU-only')
    cfg, dates = read_json(PLAN), origins()
    held = set(cfg['holdout'] + validate_sites(root))
    manifest = pinned(root/'cache/manifest.json', cache)
    if (manifest['shared'] != SHARED or manifest['config'] != sha256(PLAN)
            or manifest['test_read'] is not False):
        raise ValueError('Wrong development archive')
    work = root/'sync'
    source = work/'issued'
    source.mkdir(parents=True)
    index = restage(root, work, dates, cfg)
    ctx = checked_load(train, wp, add)
    model, data, climate, archive = ctx
    info = check_context(ctx, cfg, root, old)
    replay = Replay(data, archive)
    torch.manual_seed(cfg['seed'])
    net = AnomalyCore(model.grid, load(root/'cache/shared.pt', SHARED), True).eval()
    cases = {}
    for t in dates:
        key = stamp(t, 'both')
        folder = source/key
        folder.mkdir()
        x, mask, base, _ = history(replay, model, t, 2000, held)
        _, _, dense, _ = history(replay, model, t, cfg['max_inputs'], held)
        joined = dense + extra(work, 'y2d', index, t)
        unique(joined, held)
        wide = admitted_profiles(joined, cfg['max_inputs'], policy=model.physical_policy)
        validate_history(x, mask, wide, t)
        files, stats = {}, {}

        def save(name, raw):
            path = folder/(name+'.npy')
            with path.open('xb') as dest:
                np.save(dest, raw[None], allow_pickle=False)
            files[name] = sha256(path)

        bg = _climate_frame(model, t)
        save('noaa', np.where(bg.profile_variable_mask.numpy(), bg.profiles.numpy(), np.nan))
        for name, rows in [('base', base), ('dense', dense), ('wide', wide), ('cold', base)]:
            a, updates = analysis(model, data, climate, t, x, mask, rows, 'cold' if name == 'cold' else 'both')
            save(name, frame(net, a))
            stats[name] = dict(**counts([] if name == 'cold' else rows), updates=updates)
        # Match the shared initial-verification schema, not a second measurement.
        (folder/'new.npy').hardlink_to(folder/'wide.npy')
        files['new'] = files['wide']
        sites = sorted({s for v in stats.values() for s in v['sites']})
        cases[key] = dict(input_sites=sites, stats=stats, files=files)
        print(key, {k: r['inputs'] for k, r in stats.items()}, flush=True)
    replay.history.verify()
    model.climatology.verify_sources()
    atomic_json(source/'issued.json', dict(**info, cases=cases, cache=cache, sync=sha256(SYNC),
                inputs=sha256(work/'pack-y2d/index.json'), test_read=False, new_alias='wide',
                driver=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()))
    print('Synoptic', sha256(source/'issued.json'))


def read_frames(folder, case, grid, methods):
    if case['files']['wide'] != case['files']['new']:
        raise ValueError('Initial fields differ')
    out = {}
    for name in methods:
        path = verified(local_path(folder, name+'.npy'), case['files'][name])
        x = np.load(path, allow_pickle=False)
        if x.shape != (1, grid.n_cells, 37, 6) or x.dtype.kind != 'f' or np.isinf(x).any():
            raise ValueError('Expected one synoptic field')
        out[name] = x
    return out


def verify(root, old, train, issued, external=None):
    source = root/'sync/issued'
    dates, grid = origins(), build_grid(4)
    seal = pinned(source/'issued.json', issued)
    if seal['sync'] != sha256(SYNC) or seal['inputs'] != sha256(root/'sync/pack-y2d/index.json'):
        raise ValueError('Unmatched synoptic plan or inputs')
    cfg, holds, old, dest = cohort(root, old, read_json(PLAN), dates, seal, grid, external)
    (dest/'sync').mkdir(exist_ok=True)
    assess(source, old, train, dest/'sync', issued, cfg, dates, seal, holds, grid, read_frames)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for func in (build, verify):
        p = modes.add_parser(func.__name__)
        p.set_defaults(action=func)
        for name in ('root', 'old', 'train'):
            p.add_argument(name, type=Path)
        if func is build:
            p.add_argument('wp', type=Path)
            p.add_argument('add', type=Path)
            p.add_argument('cache')
        else:
            p.add_argument('issued')
            p.add_argument('--external')
    options = vars(parser.parse_args())
    options.pop('action')(**options)
