"""Freeze STRATA72 windows and keep the three later episodes separate."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import flow72_calendar as prior
from scripts import gfs_subset, season72_thermo_fetch
from scripts.aviation_panel_inputs import calendar as aviation
from scripts.energy_issuance import HOUR
from scripts.flow72_surface import build
from scripts.flow72_inputs import build as analyses

PLAN = prior.PLAN.with_name('strata72.json')


def schedule(cfg):
    dates = list(map(utc, cfg['issues']))
    # Compute proximity directly, without the previous experiment's >84 h
    # eligibility rule on the first six (explicitly exposed) episodes.
    flow, _ = prior.schedule(read_json(prior.PLAN))
    past = [*prior.ISSUES, utc('2026-01-20T06:00:00Z'), utc('2026-03-16T12:00:00Z'), *prior.origins(), *flow]
    for module in (prior.season72_fetch, prior.bal72_calendar, prior.net72_calendar):
        past.extend(module.calendar(read_json(module.PLAN)))
    past.extend(map(utc, read_json(PLAN.with_name('alert-season-stations.json'))['by_issue']))
    hist = read_json(PLAN.parent/'season72/calendar.json')
    av20 = list(map(utc, hist['issues']+hist['original']))
    first, hours = aviation(2026)
    panel = [first+int(h)*HOUR for h in hours]
    gaps = {t.isoformat(): {k: min(abs(t-s)/HOUR for s in group)
                            for k, group in [('prior', past), ('av20', av20), ('av20p', panel)]} for t in dates}
    if (len(gaps) != 9 or len(dates) != 9 or any(b-a <= 84*HOUR for a, b in zip(dates, dates[1:]))
            or any(t.year != 2026 or t.hour not in (6, 18) or t.minute or t.second or t.microsecond
                   or min(gaps[t.isoformat()].values()) <= 0 for t in dates)
            or sum(t.month >= 10 for t in dates) != 3
            or any(min(gaps[t.isoformat()].values()) <= 84 for t in dates[6:])):
        raise ValueError('Unregistered or overlapping STRATA72 issues')
    return dates, gaps


def run(root, mode, *, network=False, add=None, net=None, old=None, train=None, wp=None, surface=None):
    cfg = read_json(PLAN)
    dates, gaps = schedule(cfg)
    if mode == 'surface':
        return build(add, root/'surface', dates)
    if mode == 'inputs':
        return analyses(root, net, old, train, wp, add, surface, plan=PLAN, calendar=schedule)
    if not network or mode != 'gfs' or shutil.disk_usage(root).free < cfg['budget']['disk_gib']*2**30:
        raise ValueError('Missing network permission or insufficient space')
    record = root/'calendar.json'
    item = dict(plan=sha256(PLAN), gaps=gaps)
    if record.exists():
        if read_json(record) != item:
            raise ValueError('Calendar changed')
    else:
        atomic_json(record, item)
    if not (root/'gfs/index.json').exists():
        gfs_subset.main(root/'gfs', plan=PLAN, cycles=dates)
    season72_thermo_fetch.run(root, sha256(root/'gfs/index.json'), plan=PLAN, cycles=dates)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=['gfs', 'surface', 'inputs'])
    for k in ('net', 'old', 'train', 'wp', 'add'):
        parser.add_argument('--'+k, type=Path)
    parser.add_argument('--surface')
    parser.add_argument('--network', action='store_true')
    run(**vars(parser.parse_args()))
