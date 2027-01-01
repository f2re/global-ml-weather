"""Freeze the LAYER72 historical calibration and independent evaluation windows."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from global_weather.pipeline.io import sha256
from scripts.anomaly_train import calendar_check
from scripts.aviation_archive import HOUR
from scripts.guard72_history import _prepare
from scripts.guard72_plan import times as guard
from scripts.guard72_short import times as short
from scripts.rank72_calendar import times as rank

PLAN = Path('experiments/measured-profile-scale/layer72.json')


def times(split=None):
    if split not in (None, 'validation', 'test'):
        raise ValueError('Unknown LAYER72 split')
    output = []
    for y in range(2005, 2023):
        for m in range(1, 13):
            q, j = divmod(m-1, 3)
            kind = 'validation' if j == (y-2005) % 3 else 'test'
            if split in (None, kind):
                hour = (0, 9, 12, 21)[(y-2005+q+j) % 4]
                output.append(datetime(y, m, 20 if j == 0 else 14, hour, tzinfo=timezone.utc))
    return output


def calendar(dates, previous):
    prior = [*previous, *guard(), *short(), *rank()]
    if (dates != times() or len(dates) != 216
            or any(b-a <= 108*HOUR for a, b in zip(dates, dates[1:]))
            or any(abs(t-u) <= 108*HOUR for t in dates for u in prior)):
        raise ValueError('Overlapping or incomplete windows')
    for t in dates:
        calendar_check(t, 'train', historical=True)  # archive bounds only
    return [t.isoformat() for t in dates]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('work', 'net', 'old', 'train', 'wp', 'add', 'axis', 'inventory'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--stage', choices=('archives', 'samples'), required=True)
    parser.add_argument('--seal')
    _prepare(**vars(parser.parse_args()), dates=times(), check_dates=calendar,
             tags=dict(layer72=sha256(PLAN), validation=[t.isoformat() for t in times('validation')],
                       test=[t.isoformat() for t in times('test')]))
