"""HIGH72 held-out 06/18 cycles with late input windows outside previously reviewed episodes."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import gfs_subset, season72_thermo_fetch
from scripts.alert_metrics import SEASONS
from scripts.energy_issuance import HOUR
from scripts.exchange72_calendar import PLAN as PREVIOUS, history
from scripts.flow72_surface import build
from scripts.prepare_qc_retraining import pinned

PLAN = PREVIOUS.with_name('high72.json')


def schedule(cfg):
    dates = list(map(utc, cfg['issues']))
    groups = dict(history(), exchange=list(map(utc, read_json(PREVIOUS)['issues'])))
    gaps = {t.isoformat(): {name: min(abs(t-s)/HOUR for s in times) for name, times in groups.items()}
            for t in dates}
    # A 12-hour history and a 72-hour forecast must have disjoint support.
    # The first six cycles cover known weather. Only SON clears all past windows.
    if (len(dates) != 8 or len(gaps) != 8 or any(b-a <= 84*HOUR for a, b in zip(dates, dates[1:]))
            or any(t.year != 2026 or t.minute or t.second or t.microsecond
                   or min(gaps[t.isoformat()].values()) <= 0 for t in dates)
            or any(sorted(t.hour for t in dates if t.month in months) != [6, 18]
                   for months in SEASONS.values())
            or any(t.month not in (10, 11) or min(gaps[t.isoformat()].values()) <= 84 for t in dates[6:])):
        raise ValueError('Unbalanced or overlapping HIGH72 cycles')
    return dates, gaps


def run(root, mode, *, network=False, add=None, exchange=None):
    cfg = read_json(PLAN)
    dates, gaps = schedule(cfg)
    if mode == 'surface':
        record = pinned(exchange/'surface/index.json', cfg['old_surface'])
        return build(add, root/'surface', dates, refresh=(exchange/'november/annual', record['refresh']))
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
    parser.add_argument('mode', choices=['gfs', 'surface'])
    for k in ('exchange', 'add'):
        parser.add_argument('--'+k, type=Path)
    parser.add_argument('--network', action='store_true')
    run(**vars(parser.parse_args()))
