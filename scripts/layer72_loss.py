"""LAYER72. Pair observed hits with nearby false alarms from other issues."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from hashlib import sha256

import numpy as np

from global_weather.wind_probability import SPEED
from scripts.guard72_loss import LEADS, _vector
from scripts.rank72_loss import CAP, LAYERS, SEED, RankLoss


MAX_GAP = 2.  # m/s, inclusive


def _sample(hits, false, speed, issue, rng):
    """Sample eligible pairs uniformly without building a hits × false matrix.

    Each hit owns a contiguous interval in the speed-sorted false alarms after
    removing its own issue. Concatenating these intervals gives a virtual
    array of every eligible pair. Only the sampled indices need decoding.
    """
    false = false[np.argsort(speed[false], kind='stable')]
    blocked = defaultdict(list)
    for i, key in enumerate(issue[false]):
        blocked[key].append(i)

    v = speed[hits]
    lo, hi = v-MAX_GAP, v+MAX_GAP
    # Round inward if floating-point addition rounded an endpoint outward.
    lo = np.where(v-lo > MAX_GAP, np.nextafter(lo, np.inf), lo)
    hi = np.where(hi-v > MAX_GAP, np.nextafter(hi, -np.inf), hi)
    sorted_speed = speed[false]
    start = np.searchsorted(sorted_speed, lo)
    end = np.searchsorted(sorted_speed, hi, side='right')
    for i, key in enumerate(issue[hits]):
        own = blocked.get(key, ())
        start[i] -= bisect_left(own, start[i])
        end[i] -= bisect_left(own, end[i])

    cumulative = np.cumsum(end-start, dtype=np.int64)
    possible = int(cumulative[-1])
    flat = np.arange(possible) if possible <= CAP else rng.choice(possible, CAP, replace=False)
    row = np.searchsorted(cumulative, flat, side='right')
    rank = end[row] - (cumulative[row]-flat)
    # An excluded position b[j] leaves a hole after b[j]-j retained entries.
    # bisect_right includes all consecutive holes at the same retained rank.
    holes = {key: [b-j for j, b in enumerate(indices)] for key, indices in blocked.items()}
    for i, key in enumerate(issue[hits[row]]):
        rank[i] += bisect_right(holes.get(key, ()), rank[i])
    return hits[row], false[rank], possible


class NearLoss(RankLoss):
    """Freeze training pairs within one pressure layer and three-hour lead.

    Both forecast speeds must be at least 30 m/s and differ by at most 2 m/s.
    The event label comes only from the matched observation. RankLoss evaluates
    the weighted logistic penalty and its gradient. Here all sampled pairs
    have equal weight across the supplied training subset. No pairs gives zero.
    """

    def __init__(self, event, lead, pa, speed, issue):
        y = _vector(event, 'event', binary=True)
        h = _vector(lead, 'lead')
        p = _vector(pa, 'pa')
        v = _vector(speed, 'speed').astype(float, copy=False)
        ids = _vector(issue, 'issue')
        if any(a.shape != y.shape for a in (h, p, v, ids)):
            raise ValueError('Misaligned training vectors')
        if not np.isin(h, LEADS).all() or np.any((p < 100) | (p > 100000)):
            raise ValueError('Expected +3..72 h bins and pressures in 100..100000 Pa')
        if np.any(v < 0) or np.any(ids < 0) or (ids.dtype.kind == 'f' and np.any(ids != np.floor(ids))):
            raise ValueError('Expected nonnegative speeds and integer issue identifiers')

        self._size = len(y)
        alarm = v >= SPEED
        layer = np.searchsorted([10000., 30000., 70000.], p, side='left')
        records, blocks = [], []
        for hours in LEADS:
            for k, name in enumerate(LAYERS):
                ix = np.flatnonzero((h == hours) & (layer == k))
                alerts = ix[alarm[ix]]
                hits, false = alerts[y[alerts]], alerts[~y[alerts]]
                row = dict(lead=hours, layer=name, n=len(ix), events=int(y[ix].sum()),
                           issues=len(np.unique(ids[ix])), hits=len(hits), false=len(false),
                           possible=0, pairs=0)
                records.append(row)
                if not len(hits) or not len(false):
                    continue
                rng = np.random.default_rng([SEED, hours, k])
                a, b, possible = _sample(hits, false, v, ids, rng)
                if possible:
                    blocks.append((a, b))
                    row.update(possible=possible, pairs=len(a))

        if blocks:
            pos, neg = zip(*blocks)
            self._pos, self._neg = np.concatenate(pos), np.concatenate(neg)
            self._weight = np.full(len(self._pos), 1./len(self._pos))
        else:
            self._pos = self._neg = np.empty(0, dtype=np.intp)
            self._weight = np.empty(0, dtype=float)
        digest = sha256()
        for values, dtype in [(self._pos, '<i8'), (self._neg, '<i8'), (self._weight, '<f8')]:
            digest.update(np.ascontiguousarray(values, dtype=dtype))
        self.audit = dict(seed=SEED, cap_per_group=CAP, speed_ms=SPEED, max_gap_ms=MAX_GAP,
                          groups=records, active_groups=len(blocks), pairs=len(self._pos),
                          possible=sum(r['possible'] for r in records), sample_sha256=digest.hexdigest())
