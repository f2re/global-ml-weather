"""Register balanced 00/12 cycles and isolate late EXCHANGE72 episodes."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import flow72_calendar as prior
from scripts import gfs_subset, season72_thermo_fetch, strata72_calendar
from scripts.alert_metrics import SEASONS
from scripts.aviation_panel_inputs import calendar as aviation
from scripts.energy_issuance import HOUR
from scripts.flow72_inputs import build as analyses
from scripts.flow72_surface import build

PLAN = prior.PLAN.with_name('exchange72.json')


def history():
    """Only registered issue times. No observations or errors enter the calendar."""
    flow, _ = prior.schedule(read_json(prior.PLAN))
    strata, _ = strata72_calendar.schedule(read_json(strata72_calendar.PLAN))
    past = [*prior.ISSUES, utc('2026-01-20T06:00:00Z'), utc('2026-03-16T12:00:00Z'), *prior.origins(), *flow]
    for module in (prior.season72_fetch, prior.bal72_calendar, prior.net72_calendar):
        past.extend(module.calendar(read_json(module.PLAN)))
    past.extend(map(utc, read_json(PLAN.with_name('alert-season-stations.json'))['by_issue']))
    hist = read_json(PLAN.parent/'season72/calendar.json')
    first, hours = aviation(2026)
    return dict(prior=past, strata=strata, av20=list(map(utc, hist['issues']+hist['original'])),
                av20p=[first+int(h)*HOUR for h in hours])


def schedule(cfg):
    dates = list(map(utc, cfg['issues']))
    groups = history()
    gaps = {t.isoformat(): {name: min(abs(t-s)/HOUR for s in times) for name, times in groups.items()}
            for t in dates}
    # A 12-hour history and a 72-hour forecast must have disjoint support.
    # The first six cycles cover known weather. Only SON clears all past windows.
    if (len(dates) != 8 or len(gaps) != 8 or any(b-a <= 84*HOUR for a, b in zip(dates, dates[1:]))
            or any(t.year != 2026 or t.minute or t.second or t.microsecond
                   or min(gaps[t.isoformat()].values()) <= 0 for t in dates)
            or any(sorted(t.hour for t in dates if t.month in months) != [0, 12]
                   for months in SEASONS.values())
            or any(t.month not in (10, 11) or min(gaps[t.isoformat()].values()) <= 84 for t in dates[6:])):
        raise ValueError('Unbalanced or overlapping EXCHANGE72 cycles')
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
