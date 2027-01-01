"""RANK72. Pairwise logistic loss for matched training forecasts only.

Every occupied (lead, pressure layer) with both observed classes contributes
one equal share. Freeze the sampled pairs before the first optimizer step.
The caller supplies a separate proper binary loss and keeps validation,
threshold selection and the final paired test outside this class.
"""
from hashlib import sha256

import numpy as np
from scipy.special import expit

from global_weather.wind_probability import SPEED
from scripts.guard72_loss import LEADS, _vector


SEED = 461
CAP = 4096
LAYERS = ('p_le_100', 'p_100_300', 'p_300_700', 'p_gt_700')


def _pairs(pos, neg, alarm, rng):
    """Sample unique Cartesian indices without constructing the full product.

    Split both classes at the frozen forecast threshold. Share the budget
    across the four pair types, redistributing unused slots from rare types.
    This preserves examples of misses and false alarms even in large groups.
    """
    strata = [(p, n) for p in (pos[alarm[pos]], pos[~alarm[pos]])
              for n in (neg[alarm[neg]], neg[~alarm[neg]]) if len(p) and len(n)]
    strata.sort(key=lambda pair: len(pair[0])*len(pair[1]))
    budget = CAP
    for i, (p, n) in enumerate(strata):
        size = len(p)*len(n)
        take = min(size, budget//(len(strata)-i))
        flat = np.arange(size) if take == size else rng.choice(size, take, replace=False)
        yield p[flat//len(n)], n[flat % len(n)]
        budget -= take


class RankLoss:
    """Use actual U/V event labels, lead bins in hours and pressure in Pa.

    speed is the frozen forecast wind magnitude (m/s). Each endpoint receives
    triangular emphasis from 1 to 3 within 5 m/s of the 30 m/s cut and a
    factor of 2 for a control error. Different releases get twice the weight
    of same-release pairs. Weights are normalized within each active group.
    Empty or single-class groups are audited and receive only the caller's BCE.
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
        focus = 1. + 2.*np.maximum(1.-np.abs(v-SPEED)/5., 0.)
        focus[alarm != y] *= 2.
        layer = np.searchsorted([10000., 30000., 70000.], p, side='left')
        records, blocks = [], []
        for hours in LEADS:
            for k, name in enumerate(LAYERS):
                ix = np.flatnonzero((h == hours) & (layer == k))
                pos, neg = ix[y[ix]], ix[~y[ix]]
                row = dict(lead=hours, layer=name, n=len(ix), events=len(pos),
                           issues=len(np.unique(ids[ix])), misses=int((~alarm[pos]).sum()),
                           false=int(alarm[neg].sum()), possible=len(pos)*len(neg),
                           pairs=0, cross_issue=0, with_miss=0, with_false=0, joint_errors=0)
                records.append(row)
                if not len(pos) or not len(neg):
                    continue
                rng = np.random.default_rng([SEED, hours, k])
                left, right = zip(*_pairs(pos, neg, alarm, rng))
                a, b = np.concatenate(left), np.concatenate(right)
                cross = ids[a] != ids[b]
                weights = focus[a]*focus[b]*np.where(cross, 2., 1.)
                blocks.append((a, b, weights/weights.sum()))
                row.update(pairs=len(a), cross_issue=int(cross.sum()), with_miss=int((~alarm[a]).sum()),
                           with_false=int(alarm[b].sum()), joint_errors=int((~alarm[a] & alarm[b]).sum()))

        if blocks:
            a, b, weight = zip(*blocks)
            self._pos, self._neg = np.concatenate(a), np.concatenate(b)
            self._weight = np.concatenate(weight)/len(blocks)
        else:
            self._pos = self._neg = np.empty(0, dtype=np.intp)
            self._weight = np.empty(0, dtype=float)
        digest = sha256()
        for values, dtype in [(self._pos, '<i8'), (self._neg, '<i8'), (self._weight, '<f8')]:
            digest.update(np.ascontiguousarray(values, dtype=dtype))
        self.audit = dict(seed=SEED, cap_per_group=CAP, groups=records, active_groups=len(blocks),
                          pairs=len(self._pos), sample_sha256=digest.hexdigest())

    def __call__(self, logits):
        """Return mean weighted softplus(z_negative - z_positive) and dL/dz."""
        z = _vector(logits, 'logits').astype(float, copy=False)
        if len(z) != self._size:
            raise ValueError('Misaligned training logits')
        if not len(self._pos):
            return 0., np.zeros_like(z)
        with np.errstate(over='raise'):
            gap = z[self._neg]-z[self._pos]
        value = np.sum(self._weight*np.logaddexp(0., gap))
        derivative = self._weight*expit(gap)
        grad = np.bincount(self._neg, weights=derivative, minlength=self._size)
        grad -= np.bincount(self._pos, weights=derivative, minlength=self._size)
        return float(value), grad
