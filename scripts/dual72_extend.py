"""Complete the frozen 2022 test year on the remainder of the original GFS budget."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.pipeline.io import read_json
from scripts.dual72_fetch import PLAN
from scripts.dual72_gfs import INDEX, _cycles
from scripts.gfs_subset import main
from scripts.prepare_qc_retraining import pinned

ANNUAL = PLAN.with_name('dual72_annual.json')


def remaining():
    axis, existing = _cycles()
    previous = {t for _, t in existing.values()}
    dates = [t for t in axis if t.year == 2022 and t not in previous]
    if (len(dates) != 8 or {t.month for t in previous.union(dates)} != set(range(1, 13))
            or any(t.hour not in (0, 12) for t in dates)):
        raise ValueError('Incomplete extension')
    return dates


def download(work):
    pinned(work/'gfs/index.json', INDEX)
    used = sum(map(int, (work/'gfs/reserved.txt').read_text().split()))
    cap = read_json(ANNUAL)['budget']
    if used != cap['previous_reserved'] or used + cap['gfs_bytes'] > read_json(PLAN)['budget']['gfs_bytes']:
        raise ValueError('Transfer exceeds original allocation')
    main(work/'additional', plan=ANNUAL, cycles=remaining())


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    download(parser.parse_args().work)
