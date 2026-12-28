"""Expanding half-year splits for the 2023–2024 warning-head training archive."""
from datetime import datetime, timedelta, timezone
import re

import numpy as np


_KEY = re.compile(r'202[34][0-9]{4}T[0-9]{2}_both')
_HISTORY = timedelta(hours=12)
_HORIZON = timedelta(hours=72)
_BOUNDARIES = tuple(
    datetime(year, month, 1, tzinfo=timezone.utc)
    for year, month in ((2023, 1), (2023, 7), (2024, 1), (2024, 7), (2025, 1))
)


def _issue(key):
    if not isinstance(key, str) or _KEY.fullmatch(key) is None:
        raise ValueError('Expected a 2023–2024 UTC issue key YYYYMMDDTHH_both')
    return datetime.strptime(key, '%Y%m%dT%H_both').replace(tzinfo=timezone.utc)


def folds(issues):
    """Return three chronological (label, train_idx, valid_idx) row partitions.

    Both the history and target intervals are open on the left. A forecast
    issued at t therefore occupies (t-12h, t+72h]. Withhold straddling issues
    at the active boundaries. Previously withheld issues can be used for
    fitting in a later fold once their entire window falls in the past.
    Refit normalization and classifiers within each train partition.
    """
    values = np.asarray(issues)
    if values.ndim != 1 or not values.size or values.dtype.kind not in ('U', 'O'):
        raise ValueError('Expected one nonempty vector of issue strings')
    if values.dtype.kind == 'O' and not all(isinstance(x, str) for x in values):
        raise ValueError('Missing or non-string issue')
    keys, inverse = np.unique(values, return_inverse=True)
    dates = [_issue(k) for k in keys]
    if any(b - a < _HISTORY + _HORIZON for a, b in zip(dates, dates[1:])):
        raise ValueError('Distinct issue windows overlap within the training archive')
    result = []
    for start, stop in zip(_BOUNDARIES[1:-1], _BOUNDARIES[2:], strict=True):
        label = f'{start.year}H{1 if start.month == 1 else 2}'
        train = np.array([t - _HISTORY >= _BOUNDARIES[0] and t + _HORIZON <= start for t in dates])
        valid = np.array([t - _HISTORY >= start and t + _HORIZON <= stop for t in dates])
        if not train.any() or not valid.any():
            raise ValueError(f'Incomplete training or validation history for {label}')
        result.append((label, np.flatnonzero(train[inverse]), np.flatnonzero(valid[inverse])))
    return tuple(result)
