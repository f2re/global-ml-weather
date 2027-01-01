"""Reproducible NET72 analysis states. No held-out observation archive is opened."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.joint_monthly_verification import _climate_frame
from global_weather.joint_observation_data import admitted_profiles
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.bal72 import history
from scripts.energy_issuance import checked_load, HOUR, stamp, validate_history
from scripts.net72_calendar import calendar, PLAN
from scripts.net72_decode import classify, COLUMNS
from scripts.net72_fetch import roster
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import Replay
from scripts.score_wind_extremes import verified
from scripts.season72_prepare import analysis

CALENDAR = 'b57a3154378bb21689c5035a440f57f298b9c3eeda3ad5bf8d5641a0e1d89f32'
INPUTS = '909838393ac79cc9809d03443b09c3c2ce1cffa3d6733b461c2507e8f5859e91'
ARMS = ('base', 'dense', 'wide', 'cold')


def verify_pack(root, cfg, role, digest):
    cal = pinned(root/'calendar.json', CALENDAR)
    sites, excluded = roster(cfg, [])
    info = pinned(root/('pack-'+role)/'index.json', digest)
    sources = pinned(root/role/'index.json', info['sources'])
    if (cal['plan'] != sha256(PLAN) or info['plan'] != cal['plan'] or sources['plan'] != cal['plan']
            or info['calendar'] != CALENDAR or tuple(info['columns']) != COLUMNS
            or sources['excluded'] != excluded or set(info['sites']) != set(sources['sources'])
            or not info['sites'] or not set(info['sites']).issubset(sites)
            or any(r['source'] != sources['sources'][s]['sha256'] for s, r in info['sites'].items())):
        raise ValueError('Changed observation membership')
    return info['sites']


def extra(root, role, sites, t):
    rows = []
    key = t.strftime('%Y%m%dT%H.gz')
    for s, r in sorted(sites.items()):
        if key not in r['files']:
            continue
        file = verified(root/('pack-'+role)/s/key, r['files'][key])
        with gzip.open(file) as f:
            for item in json.load(f):
                row = dict(zip(COLUMNS, item, strict=True))
                if row['station_id'] != s or classify(t, row, role == 'history') is None:
                    raise ValueError('Cross-station or cross-window row')
                rows.append(row)
    return rows


def unique(rows, held):
    seen = set()
    for r in rows:
        key = r['observation_id']
        if not key or not r.get('station_id') or r['station_id'] in held or key in seen or not r['valid']:
            raise ValueError('Repeated, invalid, or held-out scalar')
        seen.add(key)


def check_context(ctx, cfg, root, old):
    model, data, climate, _ = ctx
    meta = pinned(old/'cache/manifest.json', cfg['cache'])
    cal = pinned(root/'calendar.json', CALENDAR)
    if (model.frozen_checkpoint_sha256 != cfg['frozen_encoder'] or data.fingerprint != cal['data']
            or model.grid.fingerprint != meta['grid'] or meta['torch'] != str(torch.__version__)
            or set(cfg['holdout']).intersection(s['id'] for s in data.surface.manifest['stations'])):
        raise ValueError('Changed frozen encoder, data, or held-out surface station')
    return dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                plan=sha256(PLAN), grid=meta['grid'], encoder=meta['encoder'], shared=meta['shared'],
                torch=meta['torch'], calendar=CALENDAR, climate=model.climatology.fingerprint,
                terrain=model.static_fingerprint, station_norms=model.frozen_metadata['identity']['station_climatology_sha256'],
                norms=model.frozen_metadata['identity']['norm_sha256'])


def counts(rows):
    return dict(inputs=len(rows), sites=sorted({r['station_id'] for r in rows}),
                time_basis=dict(Counter(r.get('time_basis', 'unknown') for r in rows)))


@torch.no_grad()
def run(root, old, train, wp, add):
    cfg = read_json(PLAN)
    sources = verify_pack(root, cfg, 'y2d', INPUTS)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    ctx = checked_load(train, wp, add)
    info = check_context(ctx, cfg, root, old)
    model, data, climate, archive = ctx
    replay = Replay(data, archive)
    out = root/'initial'
    out.mkdir(exist_ok=False)
    cases = {}
    for t in calendar(cfg):
        key = stamp(t, 'both')
        folder = out/key
        folder.mkdir()
        held = set(cfg['holdout'])
        x, mask, base, _ = history(replay, model, t, 2000, held)
        _, _, dense, _ = history(replay, model, t, cfg['max_inputs'], held)
        additional = extra(root, 'y2d', sources, t)
        unique(dense+additional, held)
        wide = admitted_profiles(dense+additional, cfg['max_inputs'], policy=model.physical_policy)
        validate_history(x, mask, wide, t)
        if not set(r['station_id'] for r in wide).intersection(sources):
            raise ValueError('No new contributing station')
        case = dict(states={}, stats={}, surface_values=int(mask.sum()))
        for arm, rows in [('base', base), ('dense', dense), ('wide', wide), ('cold', base)]:
            a, update = analysis(model, data, climate, t, x, mask, rows, 'cold' if arm == 'cold' else 'both')
            f = folder/(arm+'.pt')
            torch.save(a, f)
            case['states'][arm] = sha256(f)
            case['stats'][arm] = dict(**counts([] if arm == 'cold' else rows), innovations=a['counts'], updates=update)
        frames = [_climate_frame(model, t+i*HOUR) for i in range(0, 73, 3)]
        np.save(folder/'noaa.npy', np.stack([np.where(f.profile_variable_mask.numpy(), f.profiles.numpy(), np.nan)
                                             for f in frames]), allow_pickle=False)
        case['noaa'] = sha256(folder/'noaa.npy')
        cases[key] = case
        print(key, [(k, len(s['sites']), s['inputs']) for k, s in case['stats'].items()], flush=True)
    replay.history.verify()
    model.climatology.verify_sources()
    atomic_json(out/'index.json', dict(**info, inputs=INPUTS, test_read=False, cases=cases))
    print('Initial', sha256(out/'index.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'old', 'train', 'wp', 'add'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
