"""Additional confirmation dates registered after the first LAYER72 test."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from global_weather.pipeline.io import sha256
from scripts.anomaly_train import calendar_check
from scripts.aviation_archive import HOUR
from scripts.guard72_history import _prepare
from scripts.layer72_calendar import PLAN, guard, rank, short, times

PROTOCOL = PLAN.with_name('layer72_protected.json')


def confirmation():
    return [datetime(y, m, 23, (0, 9, 12, 21)[(y-2005+q) % 4], tzinfo=timezone.utc)
            for y in range(2005, 2023) for q, m in enumerate((3, 6, 9, 12))]


def independent(dates, previous):
    prior = [*previous, *guard(), *short(), *rank(), *times()]
    if (dates != confirmation() or len(dates) != 72
            or any(b-a <= 108*HOUR for a, b in zip(dates, dates[1:]))
            or any(abs(t-u) <= 108*HOUR for t in dates for u in prior)):
        raise ValueError('Incomplete or overlapping confirmation')
    for t in dates:
        calendar_check(t, 'train', historical=True)
    return [t.isoformat() for t in dates]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('work', 'net', 'old', 'train', 'wp', 'add', 'axis', 'inventory'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--stage', choices=('archives', 'samples'), required=True)
    parser.add_argument('--seal')
    _prepare(**vars(parser.parse_args()), dates=confirmation(), check_dates=independent,
             tags=dict(layer72=sha256(PLAN), confirmation=sha256(PROTOCOL)))
