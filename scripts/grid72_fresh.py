"""Prepare six later GRID72 analyses from local archives without forecast targets."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather import observation_data as native
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import flow72_inputs, flow72_surface, high72_calendar
from scripts.energy_issuance import HOUR, stamp
from scripts.exchange72_availability import coverage
from scripts.flow72_issue import check_inputs
from scripts.prepare_qc_retraining import pinned

PLAN = high72_calendar.PLAN.with_name('grid72_fresh.json')
GUARD = (flow72_surface.WARMUP + 12 + 72)*HOUR


def schedule(cfg):
    grid = pinned(PLAN.with_name('grid72.json'), cfg['grid_plan'])
    high = pinned(high72_calendar.PLAN, cfg['high_plan'])
    exchange = pinned(high72_calendar.PREVIOUS, grid['exchange_plan'])
    groups = dict(high72_calendar.history(), exchange=list(map(utc, exchange['issues'])),
                  high=list(map(utc, high['issues'])))
    prior = set().union(*groups.values())
    dates = list(map(utc, cfg['issues']))
    if (len(prior) != 196 or GUARD != 108*HOUR or len(dates) != 6 or dates[0]-max(prior) <= GUARD
            or any(b-a <= GUARD for a, b in zip(dates, dates[1:]))
            or any(t != utc('2026-11-27T12:00:00Z')+120*i*HOUR for i, t in enumerate(dates))):
        raise ValueError('Changed or overlapping GRID72 fresh calendar')
    gaps = {t.isoformat(): {k: min((t-s)/HOUR for s in v) for k, v in groups.items()} for t in dates}
    return dates, gaps


def check_surface(index, refresh):
    if (index['sources'] != {k: v['sha256'] for k, v in refresh['sources'].items()}
            or index['receipt_sha256'] != refresh['receipt_sha256']
            or index['pressure_qc'] != flow72_surface.pressure.POLICY
            or index['station_qc'] != flow72_surface.other.POLICY
            or index['qc_warmup_hours'] != 24 or index['assumed_latency_minutes'] != 60
            or index['historical_receipts'] is not False or tuple(index['variables']) != native.NATIVE_VARIABLES
            or tuple(index['units']) != native.UNITS or index['parent'] != flow72_surface.MANIFEST):
        raise ValueError('Changed GHCNh archive, latency or QC')


def check_wind(values, mask, case):
    stats = coverage(mask, case['updates']['stations'])
    if (not stats['eligible'] or mask.sum() != case['station_values']
            or not np.isfinite(values[mask]).all()
            or np.any(values[..., 4][mask[..., 4]] <= 0)):
        raise ValueError('Missing station wind with pressure or invalid surface data')
    return stats


def run(root, net, old, train, wp, add, exchange):
    if torch.cuda.is_available():
        raise ValueError('CPU-only preparation required')
    cfg = read_json(PLAN)
    dates, gaps = schedule(cfg)
    pinned(flow72_inputs.NET, cfg['net_plan'])
    pinned(net/'y2d/index.json', cfg['igra'])
    high = pinned(high72_calendar.PLAN, cfg['high_plan'])
    prior = pinned(exchange/'surface/index.json', cfg['old_surface'])
    if high['old_surface'] != cfg['old_surface']:
        raise ValueError('Changed EXCHANGE72 surface receipt')
    root.mkdir()
    atomic_json(root/'calendar.json', dict(plan=sha256(PLAN), gaps=gaps, guard_hours=108))
    annual = exchange/'november/annual'
    flow72_surface.build(add, root/'surface', dates, refresh=(annual, prior['refresh']))
    surface = root/'surface/index.json'
    index = read_json(surface)
    check_surface(index, prior['refresh'])
    digest = sha256(surface)
    flow72_inputs.build(root, net, old, train, wp, add, digest, plan=PLAN, calendar=schedule)
    initial = root/'initial/index.json'
    record = read_json(initial)
    meta = pinned(net/'cache/manifest.json', high['cache'])
    check_inputs(cfg, record, meta, plan=PLAN, calendar=schedule)
    if record['surface'] != digest or sha256(surface) != digest or read_json(PLAN) != cfg:
        raise ValueError('Changed GRID72 input manifest')
    windows = {}
    for t in dates:
        key = stamp(t, 'both')
        values, mask = flow72_inputs.surface_history(root, index, t)
        windows[key] = check_wind(values, mask, record['cases'][key])
    atomic_json(root/'availability.json', dict(initial=sha256(initial), surface=digest,
                                              windows=windows, test_read=False))
    print('Verified initial', sha256(initial), 'availability', sha256(root/'availability.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'old', 'train', 'wp', 'add', 'exchange'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
