"""Predeclared disjoint historical windows for GUARD72."""
from datetime import datetime, timezone
from pathlib import Path

PLAN = Path('experiments/measured-profile-scale/guard72.json')


def times(split=None):
    if split not in (None, 'train', 'reserve'):
        raise ValueError('Unknown historical partition')
    dates = []
    for year in range(2005, 2023):
        for i in range(6):
            part = 'reserve' if (i+(year-2005)//3) % 3 == 0 else 'train'
            if split in (None, part):
                hour = (0, 12, 18)[(year-2005+i) % 3]
                dates.append(datetime(year, 2+2*i, 7, hour, tzinfo=timezone.utc))
    return dates
