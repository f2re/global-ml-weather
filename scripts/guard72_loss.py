"""Binary wind-event loss and paired diagnostics at +3, +6, ..., +72 h."""
from fractions import Fraction
from numbers import Real

import numpy as np
from scipy.special import expit, logit


LEADS = tuple(range(3, 73, 3))


def _vector(x, name, *, binary=False):
    a = np.asarray(x)
    if (np.ma.is_masked(x) or a.ndim != 1 or not a.size
            or a.dtype.kind not in ('biuf' if binary else 'iuf') or not np.isfinite(a).all()):
        raise ValueError(f'{name} must be a nonempty, unmasked, finite numeric vector')
    if binary:
        if not ((a == 0) | (a == 1)).all():
            raise ValueError(f'{name} must be binary')
        return a.astype(bool)
    return a


def _counts(events, alerts, hits):
    return dict(alerts=alerts, hits=hits, false=alerts-hits, misses=events-hits,
                far=(alerts-hits)/alerts if alerts else None, pod=hits/events if events else None)


def _gate(base, new, target):
    """Compare integer cross-products. Report changes in percentage points."""
    a, b = base['alerts'], new['alerts']
    if not a or not b or base['pod'] is None:
        return dict(status='undefined', reduction=None, change=None)
    gain = new['hits']*a - base['hits']*b
    ok = gain*target.denominator >= target.numerator*a*b and new['hits'] >= base['hits']
    return dict(status='pass' if ok else 'fail', reduction=100*gain/(a*b),
                change=100*(new['pod']-base['pod']))


class LeadLoss:
    """Full-batch BCE plus separate squared FAR and POD violations per lead.

    Pass only matched training pairs when optimizing. Inputs must be aligned
    one-dimensional vectors of truth, three-hour lead bins and control alarms.
    The control defines the POD floor and FAR ceiling minus an absolute
    reduction (0.05 means 5 pp). Each eligible lead has equal penalty weight.
    Set both weights to zero for plain, unweighted BCE. Soft constraints do
    not certify the hard gates or guarantee calibrated probabilities.
    """

    def __init__(self, event, lead, control, *, threshold=.5, temperature=.25,
                 far_weight=1., recall_weight=1., reduction=.05):
        params = threshold, temperature, far_weight, recall_weight, reduction
        if (any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v)
                for v in params) or not 0 < threshold < 1 or temperature <= 0
                or min(far_weight, recall_weight) < 0 or not 0 < reduction <= 1):
            raise ValueError('Invalid loss parameters')
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.far_weight = float(far_weight)
        self.recall_weight = float(recall_weight)
        self._target = Fraction(str(reduction))
        self._cut = logit(self.threshold)
        y = self._event = _vector(event, 'event', binary=True)
        c = self._control = _vector(control, 'control', binary=True)
        h = _vector(lead, 'lead')
        if not y.shape == h.shape == c.shape or not np.isin(h, LEADS).all():
            raise ValueError('Expected aligned pairs and lead bins +3, +6, ..., +72 h')
        self._index = h.astype(np.intp)//3 - 1
        self._sign = np.where(y, -1., 1.)
        self._n = np.bincount(self._index, minlength=len(LEADS))
        self._events = self._count(y)
        self._alerts = self._count(c)
        self._hits = self._count(c & y)
        self._pod_active = self._events > 0
        self._far_active = self._pod_active & (self._alerts > 0)
        self._den = np.maximum(self._events, 1)
        self._pod_floor = self._hits/self._den
        self._far_cap = (self._alerts-self._hits)/np.maximum(self._alerts, 1) - float(self._target)
        self._far_scale = self.far_weight/max(1, self._far_active.sum())
        self._pod_scale = self.recall_weight/max(1, self._pod_active.sum())

    def _count(self, mask):
        return np.bincount(self._index[mask], minlength=len(LEADS))

    def _logits(self, logits):
        z = _vector(logits, 'logits').astype(float, copy=False)
        if z.shape != self._event.shape:
            raise ValueError('Misaligned logits')
        return z

    def _penalties(self, z):
        """Return soft alarms and per-lead violations with their derivatives."""
        s = expit((z-self._cut)/self.temperature)
        k, y = self._index, self._event
        hits = np.bincount(k, weights=s*y, minlength=len(LEADS))
        false = np.bincount(k, weights=s*~y, minlength=len(LEADS))
        alarms = hits + false
        # Below one expected alarm, add a smooth false-alarm mass. Sending
        # all scores to -infinity gives FAR=1, never a spurious perfect FAR.
        u = np.maximum(1.-alarms, 0.)
        # The 1/2 keeps d(denom)/d(alarms) nonnegative even below 0.5.
        denom = alarms + .5*u*u
        far = (false + .5*u*u)/denom
        far_excess = self._far_active * np.maximum(far-self._far_cap, 0.)
        pod_deficit = self._pod_active * np.maximum(self._pod_floor-hits/self._den, 0.)
        # dFAR/ds for a non-event. For an event subtract 1 / denom.
        slope = (1.-far)*(1.-u)/denom
        return s, far_excess, pod_deficit, slope, denom

    def __call__(self, logits):
        """Return loss and analytical d(loss)/d(logits), both in float64."""
        z = self._logits(logits)
        signed = self._sign*z
        bce = np.logaddexp(0., signed).mean()
        grad = self._sign*expit(signed)/z.size
        if not self.far_weight and not self.recall_weight:
            return float(bce), grad
        s, excess, deficit, slope, denom = self._penalties(z)
        loss = bce + self._far_scale*(excess @ excess) + self._pod_scale*(deficit @ deficit)
        d_far = 2.*self._far_scale*excess
        negative = d_far*slope
        positive = negative - d_far/denom - 2.*self._pod_scale*deficit/self._den
        k = self._index
        grad += np.where(self._event, positive[k], negative[k])*s*(1.-s)/self.temperature
        return float(loss), grad

    def summary(self, logits):
        """Audit hard decisions on these pairs, including unsupported leads."""
        z = self._logits(logits)
        alert = expit(z) >= self.threshold
        alerts = self._count(alert)
        hits = self._count(alert & self._event)
        lost = self._count(~alert & self._control & self._event)
        _, excess, deficit, _, _ = self._penalties(z)
        target = self._target
        result = {'by_lead': {}, 'pass': [], 'fail': [], 'undefined': [],
                  'impossible': [], 'lost_hits': [], 'threshold': self.threshold,
                  'temperature': self.temperature, 'reduction_pp': 100*float(target),
                  'far_weight': self.far_weight, 'recall_weight': self.recall_weight,
                  'bce': float(np.logaddexp(0., self._sign*z).mean()),
                  'far_penalty': float(self._far_scale*(excess @ excess)),
                  'recall_penalty': float(self._pod_scale*(deficit @ deficit))}
        for i, h in enumerate(LEADS):
            e = int(self._events[i])
            base = _counts(e, int(self._alerts[i]), int(self._hits[i]))
            new = _counts(e, int(alerts[i]), int(hits[i]))
            gate = _gate(base, new, target)
            result[gate['status']].append(h)
            delta = new['hits'] - base['hits']
            if delta < 0:
                result['lost_hits'].append(h)
            if base['false']*target.denominator < base['alerts']*target.numerator:
                result['impossible'].append(h)
            result['by_lead'][str(h)] = dict(
                n=int(self._n[i]), events=e, base=base, new=new, gate=gate,
                lost=int(lost[i]), gained=int(lost[i])+delta,
                soft_far_excess=float(excess[i]) if self._far_active[i] else None,
                soft_pod_deficit=float(deficit[i]) if self._pod_active[i] else None)
        result['all_pass'] = len(result['pass']) == len(LEADS)
        return result
