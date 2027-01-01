"""Forecast clean SEASON72/NET72 ablations. No observation store or archive is used."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from global_weather.grid import build_grid
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import load
from scripts.bal72 import simulate
from scripts.energy_issuance import stamp
from scripts.net72_calendar import PLAN, calendar
from scripts.net72_inputs import INPUTS, CALENDAR, ARMS
from scripts.net72_train import selected
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_issue import selected as previous

INITIAL = 'ad018e9c1303aea9009db6ff7643faadcba3adfac21ff6a6798f2b3eee644f24'
PERSIST = {'base': 'persistence', 'dense': 'dense_fixed', 'wide': 'wide_fixed', 'cold': 'cold_fixed'}
METHODS = (*ARMS, 'new', 'core', 'noaa', *PERSIST.values())


def check_dates(cfg, initial, grid):
    if (initial['plan'] != sha256(PLAN) or initial['calendar'] != CALENDAR or initial['inputs'] != INPUTS
            or initial['test_read'] is not False or initial['grid'] != grid.fingerprint
            or set(initial['cases']) != {stamp(t, 'both') for t in calendar(cfg)}):
        raise ValueError('Wrong NET72 analyses')
    for row in initial['cases'].values():
        if set(row['states']) != set(ARMS) or set(row['stats']) != set(ARMS):
            raise ValueError('Missing analysis')
        sites = {k: set(v['sites']) for k, v in row['stats'].items()}
        if (any(ids.intersection(cfg['holdout']) for ids in sites.values())
                or sites['cold'] or sites['base']-sites['dense'] or sites['dense']-sites['wide']
                or not sites['wide'].intersection(cfg['new_sites'])):
            raise ValueError('Unmatched or contaminated analyses')


def same_initial(raw, other):
    if not np.array_equal(raw[0, ..., :5], other[0, ..., :5], equal_nan=True):
        raise ValueError('Initialization changed across core ablation')


@torch.no_grad()
def issue(root, old, selection, cache):
    start = monotonic()
    cfg = read_json(PLAN)
    initial = pinned(root/'initial/index.json', INITIAL)
    grid = build_grid(4)
    check_dates(cfg, initial, grid)
    meta = pinned(root/'cache/manifest.json', cache)
    if (meta['calendar'] != CALENDAR or meta['config'] != sha256(PLAN) or meta['test_read'] is not False
            or any(meta[k] != initial[k] for k in ('norms', 'station_norms', 'torch', 'grid', 'terrain',
                                                 'encoder', 'shared', 'climate'))):
        raise ValueError('Incompatible cache and forecast inputs')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    shared = load(root/'cache/shared.pt', meta['shared'])
    old_net = previous(old/'fit', cfg['selection'], device, grid, shared, cfg['cache'])
    if pinned(old/'fit/selected.json', cfg['selection'])['selected']['expanded']['sha256'] != cfg['checkpoint']:
        raise ValueError('Wrong control weights')
    net = selected(root/'fit', selection, device, grid, shared, cache)
    model = SimpleNamespace(grid=grid, terrain_elevation_m=shared['terrain'])
    out = root/'issued'
    out.mkdir(exist_ok=False)
    cases = {}
    for t in calendar(cfg):
        key = stamp(t, 'both')
        item = initial['cases'][key]
        folder = out/key
        folder.mkdir()
        src = root/'initial'/key
        (folder/'noaa.npy').hardlink_to(verified(src/'noaa.npy', item['noaa']))
        files, stats = dict(noaa=item['noaa']), {}

        def save(k, x):
            f = folder/(k+'.npy')
            with f.open('xb') as dest:
                np.save(dest, x, allow_pickle=False)
            files[k] = sha256(f)

        for arm in ARMS:
            a = load(src/(arm+'.pt'), item['states'][arm])
            if utc(a['issue']) != t:
                raise ValueError('Shifted analysis')
            injection = np.zeros(tuple(a['delta'].shape[:-1])+(2,), dtype=np.float32)
            # cold uses the new network without observational input.
            field, diagnostics = simulate(net if arm == 'cold' else old_net, model, a,
                                          injection, 'off', diagnostics=arm in ('base', 'wide'))
            stats[arm] = dict(**item['stats'][arm], **diagnostics)
            save(arm, field)
            save(PERSIST[arm], np.broadcast_to(field[0], field.shape))
            if arm in ('base', 'wide'):
                name = 'new' if arm == 'wide' else 'core'
                alt, diag = simulate(net, model, a, injection, 'off', diagnostics=arm == 'wide')
                same_initial(field, alt)
                stats[name] = dict(**item['stats'][arm], **diag)
                save(name, alt)
                del alt
        sites = sorted({s for v in stats.values() for s in v['sites']})
        if set(files) != set(METHODS):
            raise ValueError('Incomplete forecast')
        cases[key] = dict(input_sites=sites, stats=stats, files=files)
        print(key, 'same_t0', len(sites), round(monotonic()-start, 1), flush=True)
    atomic_json(out/'issued.json', dict(plan=sha256(PLAN), grid=grid.fingerprint, initial=INITIAL, cache=cache,
                selection=selection, control=cfg['selection'], cases=cases, test_read=False,
                commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                device=str(device), seconds=monotonic()-start, parameters=sum(p.numel() for p in net.parameters())))
    print('Issued', sha256(out/'issued.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('old', type=Path)
    parser.add_argument('selection')
    parser.add_argument('cache')
    issue(**vars(parser.parse_args()))
