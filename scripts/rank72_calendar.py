"""New historical verification only. Never share a RANK72 label with a training window."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from global_weather.pipeline.io import sha256
from scripts.anomaly_train import calendar_check
from scripts.aviation_archive import HOUR
from scripts.guard72_history import _prepare
from scripts.guard72_plan import times as guard_times
from scripts.guard72_short import times as extra_times

PLAN = Path('experiments/measured-profile-scale/rank72.json')


def times():
    return [datetime(year, month, 26, (0, 9, 12, 21)[(year+i) % 4], tzinfo=timezone.utc)
            for year in range(2005, 2023) for i, month in enumerate((1, 4, 7, 10))]


def calendar(dates, previous):
    history = list(previous) + guard_times() + extra_times()
    if (len(dates) != 72 or dates != times() or any(b-a <= 84*HOUR for a, b in zip(dates, dates[1:]))
            or any(abs(t-u) <= 84*HOUR for t in dates for u in history)):
        raise ValueError('Overlapping or incomplete RANK72 holdout')
    for t in dates:
        calendar_check(t, 'train', historical=True)  # bounds of archive, no fit on these dates
    return [t.isoformat() for t in dates]


def run(work, net, old, train, wp, add, axis, inventory, stage, seal):
    return _prepare(work, net, old, train, wp, add, axis, inventory, stage, seal,
                    dates=times(), check_dates=calendar, tags=dict(rank72=sha256(PLAN), holdout=True))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('work', 'net', 'old', 'train', 'wp', 'add', 'axis', 'inventory'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--stage', choices=('archives', 'samples'), required=True)
    parser.add_argument('--seal')
    run(**vars(parser.parse_args()))
