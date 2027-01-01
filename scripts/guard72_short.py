"""Separate historical diagnostic for the +3 h GUARD72 lead, with frozen heads."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from scripts.anomaly_train import calendar_check
from scripts.aviation_archive import HOUR
from scripts.guard72_history import _prepare
from scripts.guard72_plan import times as original_times

HEADS = '2b94b06d07daca34b3b8d83ca38cca99e191fad992c8dc24ab8463a5935a7fc3'


def times():
    return [datetime(year, month, 21, (9, 21)[(year+i) % 2], tzinfo=timezone.utc)
            for year in range(2005, 2023) for i, month in enumerate((2, 5, 8, 11))]


def calendar(dates, previous):
    prior = [*previous, *original_times()]
    if (len(dates) != 72 or dates != times()
            or any(b-a <= 84*HOUR for a, b in zip(dates, dates[1:]))
            or any(abs(t-u) <= 84*HOUR for t in dates for u in prior)):
        raise ValueError('Missing, changed or overlapping GUARD72 short issue')
    for t in dates:
        calendar_check(t, 'train', historical=True)
    return [t.isoformat() for t in dates]


def run(work, net, old, train, wp, add, axis, inventory, stage, seal):
    return _prepare(work, net, old, train, wp, add, axis, inventory, stage, seal,
                    dates=times(), check_dates=calendar, tags=dict(short=True, heads=HEADS))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('work', 'net', 'old', 'train', 'wp', 'add', 'axis', 'inventory'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--stage', choices=('archives', 'samples'), required=True)
    parser.add_argument('--seal')
    run(**vars(parser.parse_args()))
