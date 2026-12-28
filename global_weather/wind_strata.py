"""Validation-only calibration and 5 pp FAR screening of frozen wind forecasts.

The pressure coordinate is the requested model pressure in Pa. No observed
heights, verification labels or fitting state are required by predict().
The 3000 Pa guard is a pressure proxy, not verification above 25 km.
"""
from __future__ import annotations

import numpy as np

_SCHEMA = "wind-strata-5pp-v1"
_LEADS = tuple(range(3, 73, 3))
_EDGES_PA = (3000, 10000, 30000)
_MIN_SUPPORT = 10
_HALF_PRIOR = 128
_SPEED = 30.


def _inputs(prob, speed, lead, month, pressure):
    p, s, h, m, pa = arrays = [np.asarray(a, dtype=np.float64)
                               for a in (prob, speed, lead, month, pressure)]
    if p.ndim != 1 or any(a.shape != p.shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected aligned finite vectors")
    if ((p < 0).any() or (p > 1).any() or (s < 0).any() or not np.isin(h, _LEADS).all()
            or not np.isin(m, np.arange(1, 13)).all() or (pa < 100).any() or (pa > 100000).any()):
        raise ValueError("Invalid probability, speed, lead, issue month or pressure in Pa")
    return p, s, h.astype(int), m.astype(int), pa


def _groups(h, month, pa, stratified):
    """Global, 24 h window, pressure zone and issue season, nested in that order."""
    yield 1, np.zeros_like(h)
    if stratified:
        day = (h - 1) // 24
        yield 3, day
        zone = day*4 + np.searchsorted(_EDGES_PA, pa, side="left")
        yield 12, zone
        yield 48, zone*4 + (month % 12)//3


def _shift(p, delta):
    # Odds multiplier. Exact input endpoints remain fixed.
    return p / (p + (1.-p)*np.exp(-delta))


def _calibrate(p, h, m, pa, y, stratified):
    tables = []
    for size, key in _groups(h, m, pa, stratified):
        n = np.bincount(key, minlength=size)
        events = np.bincount(key, weights=y, minlength=size)
        expected = np.bincount(key, weights=p, minlength=size)

        # Identical pseudo-counts on both odds shrink small-group *corrections*
        # towards zero. Empty strata inherit the parent's probability exactly.
        def log_odds(count):
            return np.log((count + _HALF_PRIOR)/(n-count + _HALF_PRIOR))

        delta = log_odds(events) - log_odds(expected)
        p = _shift(p, delta[key])
        tables.append(dict(pairs=n.tolist(), events=events.astype(int).tolist(), shift=delta.tolist()))
    return p, tables


def _policy(p, speed, upper, y):
    old = speed >= _SPEED
    hits = int((old & y).sum())
    n, events = int(old.sum()), int(y.sum())
    upper_events, upper_alerts = int((upper & y).sum()), int((upper & old).sum())
    upper_hits = int((upper & old & y).sum())
    result = dict(pairs=len(p), events=events, reference_alerts=n, reference_hits=hits,
                  upper_events=upper_events, upper_reference_alerts=upper_alerts,
                  upper_reference_hits=upper_hits, upper_hits=upper_hits,
                  alerts=n, hits=hits, threshold=None, retain_upper=True)
    if not n or not events:
        return dict(result, status="undefined")
    if min(n, events) < _MIN_SUPPORT:
        return dict(result, status="sparse")

    # With insufficient upper support, never suppress an existing upper warning.
    modes = (True,) if min(upper_events, upper_alerts) < _MIN_SUPPORT else (True, False)
    best = None
    for k in range(1, 100):
        threshold = k/100.
        flagged = p >= threshold
        for retain in modes:
            new = flagged | (upper & old) if retain else flagged
            a, b = int(new.sum()), int((new & y).sum())
            # Precision gain >= 1/20, including the exact boundary.
            if not a or b < hits or 20*(b*n - hits*a) < n*a:
                continue
            top = int((new & y & upper).sum())
            if top < upper_hits:
                continue
            margin = min(b/a-hits/n-.05, (b-hits)/events)
            rank = (margin, b/a, b, retain, -abs(k-50))
            if best is None or rank > best:
                best = rank
                result.update(alerts=a, hits=b, upper_hits=top, threshold=threshold, retain_upper=retain)
    return dict(result, status="selected" if best is not None else "infeasible")


def fit(prob, speed, lead, month, pressure, y, *, stratified: bool) -> dict:
    """Use validation pairs only. The caller must isolate all test windows."""
    p, s, h, m, pa = _inputs(prob, speed, lead, month, pressure)
    truth = np.asarray(y)
    if type(stratified) is not bool or not len(p) or truth.shape != p.shape or not np.isin(truth, [0, 1]).all():
        raise ValueError("Expected a boolean mode and nonempty paired binary events")
    truth = truth.astype(bool)
    calibrated, tables = _calibrate(p, h, m, pa, truth, stratified)
    policy = {}
    for hour in _LEADS:
        keep = h == hour
        policy[str(hour)] = _policy(calibrated[keep], s[keep], pa[keep] <= _EDGES_PA[0], truth[keep])
    return dict(schema=_SCHEMA, stratified=stratified, calibration=tables, policy=policy,
                raw_brier=float(np.mean((p-truth)**2)), brier=float(np.mean((calibrated-truth)**2)))


def predict(model, prob, speed, lead, month, pressure):
    """Return calibrated probabilities and boolean warnings, with interface fallback."""
    p, s, h, m, pa = _inputs(prob, speed, lead, month, pressure)
    if model.get("schema") != _SCHEMA or type(model.get("stratified")) is not bool:
        raise ValueError("Incompatible calibration")
    groups = _groups(h, m, pa, model["stratified"])
    for (size, key), table in zip(groups, model["calibration"], strict=True):
        delta = np.asarray(table["shift"], dtype=float)
        if delta.shape != (size,) or not np.isfinite(delta).all() or (np.abs(delta) > 100).any():
            raise ValueError("Corrupt calibration table")
        p = _shift(p, delta[key])
    alerts = s >= _SPEED
    for hour in _LEADS:
        rule = model["policy"][str(hour)]
        t, retain = rule["threshold"], rule["retain_upper"]
        if rule["status"] == "selected":
            if type(t) is not float or not 0 < t < 1 or type(retain) is not bool:
                raise ValueError("Invalid wind threshold")
            keep = h == hour
            if retain:
                keep &= ~((pa <= _EDGES_PA[0]) & alerts)
            alerts[keep] = p[keep] >= t
        elif rule["status"] not in ("sparse", "undefined", "infeasible") or t is not None:
            raise ValueError("Invalid fallback")
    return p, alerts
