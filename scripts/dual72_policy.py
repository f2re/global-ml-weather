"""Validate paired DUAL72 cuts independently in every pressure layer and lead."""
from fractions import Fraction

import numpy as np

from scripts.alert_metrics import SEASONS, counts
from scripts.guard72_loss import _vector
from scripts.layer72_policy import cells

# Resolve residual ties conservatively, disabled first, then higher thresholds.
GRID = (None, *(i/20 for i in range(19, 0, -1)))


def _inputs(lead, pa, base, p):
    h, pressure = _vector(lead, 'lead'), _vector(pa, 'pressure')
    probs = _vector(p, 'probability')
    if (np.ma.is_masked(base) or base.dtype != bool or probs.dtype != np.float64
            or not (h.shape == pressure.shape == base.shape == probs.shape)
            or np.any((probs < 0) | (probs > 1))):
        raise ValueError('Expected paired flags and event probabilities')
    return dict(cells(h, pressure))


def _actions(side, probability):
    return np.stack([np.zeros_like(side) if cut is None else side & (probability >= cut)
                     for cut in GRID])


def _choose(y, base, p, month, year):
    control = counts(y, base)
    row = dict(n=len(y), events=int(y.sum()), control=control, selected=control,
               detect=None, cancel=None, changed=0)
    if row['events'] < 10 or control['hits'] < 8 or control['false'] < 2:
        return dict(row, reason='insufficient_support')

    # Rows are detection thresholds, columns are cancellation thresholds.
    # The masks are disjoint, so counts are additive even at probability ties.
    add = _actions(~base, p)
    remove = _actions(base, 1.-p)

    def gain(mask):
        return add[:, mask].sum(axis=1)[:, None] - remove[:, mask].sum(axis=1)[None, :]

    hits = control['hits'] + gain(y)
    false = control['false'] + gain(~y)
    allowed = (hits >= control['hits']) & (false <= control['false']-2)
    groups = {key: np.isin(month, months) for key, months in SEASONS.items()}
    groups.update({'2013-14': year <= 2014, '2015-16': year >= 2015})
    gains = {key: gain(y & mask) for key, mask in groups.items()}
    for delta in gains.values():
        allowed &= delta >= 0
    if not allowed.any():
        return dict(row, reason='no_safe_cut')

    changed = add.sum(axis=1)[:, None] + remove.sum(axis=1)[None, :]

    def rank(pair):
        h, f = int(hits[pair]), int(false[pair])
        return Fraction(f, h+f), -h, int(changed[pair])

    i, j = min(zip(*np.nonzero(allowed)), key=rank)
    return dict(row, reason='validated', detect=GRID[i], cancel=GRID[j],
                selected=counts(y, (base | add[i]) & ~remove[j]), changed=int(changed[i, j]),
                delta_hits={k: int(g[i, j]) for k, g in gains.items()})


def calibrate(x, p):
    """Use validation only. The caller verifies the full 48-issue manifest."""
    groups = _inputs(x['lead'], x['pa'], x['base'], p)
    year, month = _vector(x['year'], 'year'), _vector(x['month'], 'month')
    event = x['event']
    if (np.ma.is_masked(event) or event.dtype != bool or not (year.shape == month.shape == event.shape == p.shape)
            or not np.isin(year, (2013, 2014, 2015, 2016)).all() or not np.isin(month, np.arange(1, 13)).all()):
        raise ValueError('Expected paired validation events from 2013-2016 only')
    return {key: _choose(event[ix], x['base'][ix], p[ix], month[ix], year[ix])
            for key, ix in groups.items()}


def apply(cuts, lead, pa, base, p):
    """Return complete alert masks for both actions and each single-action ablation."""
    groups = _inputs(lead, pa, base, p)
    if cuts.keys() != groups.keys():
        raise ValueError('Incomplete DUAL72 policy')
    add, remove = np.zeros_like(base), np.zeros_like(base)
    for key, ix in groups.items():
        row = cuts[key]
        detect, cancel = row['detect'], row['cancel']
        if detect is None and cancel is None:
            if row['reason'] not in ('insufficient_support', 'no_safe_cut'):
                raise ValueError('Invalid fallback')
            continue
        if row['reason'] != 'validated' or detect not in GRID or cancel not in GRID:
            raise ValueError('Unvalidated cut')
        if detect is not None:
            add[ix] = ~base[ix] & (p[ix] >= detect)
        if cancel is not None:
            remove[ix] = base[ix] & ((1.-p[ix]) >= cancel)
    return dict(dual=(base | add) & ~remove, detect=base | add, cancel=base & ~remove)
