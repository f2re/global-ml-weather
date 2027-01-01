"""Date weights for STABLE72. Compute on the current fit fold only."""
from collections import Counter
from datetime import datetime
from numbers import Integral

import numpy as np

from global_weather.observations import utc


def weights(dates):
    """Give each occupied (UTC calendar year, season) cell equal total loss mass."""
    issues = []
    for date in dates:
        if not isinstance(date, (datetime, str)):
            raise ValueError('Expected timezone-aware issue times')
        issues.append(utc(date))
    if not issues or len(set(issues)) != len(issues):
        raise ValueError('Expected nonempty, distinct issue times')
    # HIGH72 convention: December belongs to DJF of its own calendar year.
    bins = [(t.year, t.month % 12 // 3) for t in issues]
    counts = Counter(bins)
    mass = len(issues) / len(counts)
    return np.array([mass / counts[key] for key in bins], dtype=np.float64)


def effective_size(values):
    """Kish effective number of weighted dates, ignoring weather autocorrelation."""
    x = np.asarray(values)
    if x.ndim != 1 or not x.size or x.dtype.kind not in 'fiu':
        raise ValueError('Expected a nonempty numeric vector')
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError('Weights must be finite and strictly positive')
    scaled = x / x.max()
    return float(scaled.sum() ** 2 / (scaled @ scaled))


def epoch_order(indices, n):
    """Validate full, without-replacement coverage in the fit fold's local index space."""
    if not isinstance(n, Integral) or isinstance(n, bool) or n <= 0:
        raise ValueError('Expected a positive fold size')
    order = tuple(indices)
    if (len(order) != n or any(not isinstance(i, Integral) or isinstance(i, bool)
                               or not 0 <= i < n for i in order) or len(set(order)) != n):
        raise ValueError('Expected each fold index exactly once')
    return np.asarray(order, dtype=np.int64)
