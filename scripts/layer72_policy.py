"""Calibrate in validation only. An unsupported group retains the speed rule."""
from fractions import Fraction

import numpy as np

from scripts.alert_metrics import counts
from scripts.layer72_fit import ARMS, layers
from scripts.rank72_loss import LAYERS, LEADS


def cells(lead, pa):
    group = layers(pa)
    if lead.shape != group.shape or not np.isin(lead, LEADS).all():
        raise ValueError('Invalid lead')
    for h in LEADS:
        for j, name in enumerate(LAYERS):
            yield f'{h}/{name}', np.flatnonzero((lead == h) & (group == j))


def threshold(y, base, p):
    """Minimize FAR over complete ties. Prefer more hits at equal FAR."""
    if (p.ndim != 1 or not y.shape == base.shape == p.shape or y.dtype != bool or base.dtype != bool
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError('Invalid calibration arrays')
    control = counts(y, base)
    row = dict(n=len(y), events=int(y.sum()), control=control, cut=None, selected=control)
    if row['events'] < 10 or control['hits'] < 8 or control['false'] < 2:
        return dict(row, reason='insufficient_support')
    order = np.argsort(-p, kind='stable')
    end = np.r_[p[order][:-1] != p[order][1:], True]
    n = np.flatnonzero(end)+1
    hits = np.cumsum(y[order])[end]
    eligible = np.flatnonzero((hits >= control['hits']) & (n-hits <= control['false']-2))
    if not len(eligible):
        return dict(row, reason='no_safe_cut')
    best = max(eligible, key=lambda i: (Fraction(int(hits[i]), int(n[i])), int(hits[i])))
    cut = float(p[order[n[best]-1]])
    selected = counts(y, p >= cut)
    if selected['hits'] < control['hits'] or selected['false'] > control['false']-2:
        raise ValueError('Calibration constraint violated')
    return dict(row, cut=cut, selected=selected, reason='validated')


def calibrate(x):
    if not np.isin(LEADS, x['lead']).all():
        raise ValueError('Missing validation lead')
    return {name: {k: threshold(x['event'][ix], x['base'][ix], x[name][ix])
                   for k, ix in cells(x['lead'], x['pa'])} for name in ARMS}


def apply(policy, lead, pa, base, probabilities):
    """No event or truth argument. Decisions depend on issued forecasts only."""
    if base.shape != pa.shape or base.dtype != bool or set(policy) != set(ARMS):
        raise ValueError('Invalid policy')
    groups = dict(cells(lead, pa))
    alerts = {}
    for name in ARMS:
        p = probabilities[name]
        if (set(policy[name]) != groups.keys() or p.shape != base.shape or not np.isfinite(p).all()
                or np.any((p < 0) | (p > 1))):
            raise ValueError('Incomplete policy or forecasts')
        out = base.copy()
        for key, ix in groups.items():
            row = policy[name][key]
            cut = row['cut']
            if cut is not None:
                if not 0 <= cut <= 1 or row['reason'] != 'validated':
                    raise ValueError('Unvalidated cut')
                out[ix] = p[ix] >= cut
            elif row['reason'] not in ('no_safe_cut', 'insufficient_support'):
                raise ValueError('Unknown fallback')
        alerts[name] = out
    return alerts
