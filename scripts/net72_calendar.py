"""NET72 held-out cycles. Check all historical cohort dates before archive acquisition."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

from global_weather.observations import utc
from global_weather.pipeline.io import read_json, sha256
from scripts import bal72_calendar, gfs_subset, season72_fetch, season72_thermo_fetch

PLAN = season72_fetch.PLAN.with_name('net72.json')


def calendar(cfg):
    dates = list(map(utc, cfg['issues']))
    old = season72_fetch.calendar(read_json(season72_fetch.PLAN))
    old += bal72_calendar.calendar(read_json(bal72_calendar.PLAN))
    if (len(dates) != 8 or any(t.year != 2026 or t.hour not in (6, 18) or t.minute or t.second
                               or t.microsecond for t in dates)
            or any((b-a).total_seconds() <= 84*3600 for a, b in zip(dates, dates[1:]))
            or any(abs((t-u).total_seconds()) <= 84*3600 for t in dates for u in old)):
        raise ValueError('Invalid or overlapping NET72 cycles')
    return dates


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--network', action='store_true', required=True)
    args = parser.parse_args()
    dates = calendar(read_json(PLAN))
    if shutil.disk_usage(args.root).free < 45*2**30:
        raise RuntimeError('Insufficient disk space')
    archive = args.root/'gfs/index.json'
    if not archive.exists():
        gfs_subset.main(args.root/'gfs', plan=PLAN, cycles=dates)
    season72_thermo_fetch.run(args.root, sha256(archive), plan=PLAN, cycles=dates)
