"""Freeze the forecast calendar and acquire only the matched GFS subset."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import bal72_calendar, gfs_subset, net72_calendar, season72_fetch, season72_thermo_fetch
from scripts.energy_issuance import HOUR
from scripts.net72_sync import origins
from scripts.prepare_qc_retraining import ISSUES

PLAN = net72_calendar.PLAN.with_name('flow72.json')


def schedule(cfg):
    dates = list(map(utc, cfg['issues']))
    prior = [*ISSUES, utc('2026-01-20T06:00:00Z'), utc('2026-03-16T12:00:00Z'), *origins()]
    for module in (season72_fetch, bal72_calendar, net72_calendar):
        prior += module.calendar(read_json(module.PLAN))
    prior += list(map(utc, read_json(PLAN.with_name('alert-season-stations.json'))['by_issue']))
    history = read_json(PLAN.parent/'season72/calendar.json')
    aviation = list(map(utc, history['issues']+history['original']))
    if (len(dates) != 9 or any(t.year != 2026 or t.month > 10 or t.hour not in (6, 18)
                              or t.minute or t.second or t.microsecond for t in dates)
            or any(b-a <= 84*HOUR for a, b in zip(dates, dates[1:]))
            or any(t in aviation or min(abs(t-s) for s in prior) <= 84*HOUR for t in dates)):
        raise ValueError('Reused or invalid forecast cycles')
    gaps = {t.isoformat(): {k: min(abs(t-s)/HOUR for s in group)
                           for k, group in [('prior', prior), ('av20', aviation)]} for t in dates}
    return dates, gaps


def acquire(root):
    cfg = read_json(PLAN)
    dates, gaps = schedule(cfg)
    if shutil.disk_usage(root).free < cfg['budget']['disk_gib']*2**30:
        raise RuntimeError('Insufficient disk')
    meta = dict(plan=sha256(PLAN), gaps=gaps)
    record = root/'calendar.json'
    if record.exists():
        if read_json(record) != meta:
            raise ValueError('Calendar changed')
    else:
        atomic_json(record, meta)
    archive = root/'gfs/index.json'
    if not archive.exists():
        gfs_subset.main(root/'gfs', plan=PLAN, cycles=dates)
    season72_thermo_fetch.run(root, sha256(archive), plan=PLAN, cycles=dates)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--network', action='store_true', required=True)
    acquire(parser.parse_args().root)
