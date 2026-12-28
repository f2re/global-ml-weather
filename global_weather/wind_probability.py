"""Probabilities of profile winds >=30 m/s on a frozen joint forecast.

The caller binds the ordered causal feature schema, common masks, units and
disjoint issue manifests to the JSON artifact. No state or gradient is shared
with the dynamic core. Validation selects a global calibration and a separate
alert rule per lead. Unqualified leads retain the deterministic forecast.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

LEADS = tuple(range(3, 73, 3))
SPEED = 30.0
RIDGE = 0.001
MIN_SUPPORT = 10


def _inputs(x, speed, lead):
    x, speed, lead = (np.asarray(a, dtype=np.float64) for a in (x, speed, lead))
    if (x.ndim != 2 or speed.shape != (len(x),) or lead.shape != speed.shape
            or not np.isfinite(x).all() or not np.isfinite(speed).all()
            or (speed < 0).any() or not np.isin(lead, LEADS).all()):
        raise ValueError("Invalid forecast features, speed or three-hour lead")
    return np.column_stack((speed, lead, x)), speed, lead


def _sample(x, speed, lead, y):
    raw, speed, lead = _inputs(x, speed, lead)
    y = np.asarray(y)
    if not len(raw) or y.shape != speed.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected paired binary wind events")
    return raw, speed, lead, y.astype(bool)


def _basis(raw, model):
    mean, std = (np.asarray(model[k]) for k in ("mean", "std"))
    if (mean.shape != (raw.shape[1],) or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 0).any()):
        raise ValueError("Incompatible training statistics")
    # Train-constant columns contribute zero even if future values change.
    z = np.divide(raw - mean, std, out=np.zeros_like(raw), where=std > 0).clip(-5, 5)
    hinges = np.maximum((raw[:, :1] - [20., 30., 40.]) / 10., 0.)
    return np.column_stack((np.ones(len(raw)), z, z*z, z[:, :1]*z[:, 1:], hinges))


def _weights(design, y):
    if y.all() or not y.any():
        raise ValueError("Both wind classes are required for training")

    def objective(w):
        logits = design @ w
        loss = np.logaddexp(0., logits).mean() - (y*logits).mean()
        grad = design.T @ (expit(logits) - y) / len(y)
        grad[1:] += RIDGE*w[1:]
        return loss + 0.5*RIDGE*(w[1:] @ w[1:]), grad

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 300, "gtol": 1e-7})
    if not result.success or not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise RuntimeError(f"Wind classifier failed: {result.message}")
    return result.x.tolist()


def _calibration(logits, y):
    """Select a monotone transform by validation Brier score, without gradients."""
    def brier(a, b):
        return float(np.square(expit(a*logits+b) - y).mean())

    score, scale, offset = brier(1., 0.), 1., 0.
    if min(y.sum(), (~y).sum()) >= MIN_SUPPORT:
        for a in (1., .8, 1.25, .64, 1.5625):
            for b in (0., -.25, .25, -.5, .5):
                value = brier(a, b)
                if value < score:
                    score, scale, offset = value, a, b
    return dict(scale=scale, offset=offset, brier=score, raw_brier=brier(1., 0.))


def _policy(p, speed, truth):
    """Meet the paired FAR/POD constraints, or explicitly keep interface."""
    old = speed >= SPEED
    n, hits, obs = int(old.sum()), int(truth[old].sum()), int(truth.sum())
    rule = dict(pairs=len(p), events=obs, reference_alerts=n, reference_hits=hits,
                alerts=n, hits=hits, threshold=None)
    if not obs or not n:
        return dict(rule, status="undefined")
    if min(n, obs) < MIN_SUPPORT:
        return dict(rule, status="sparse")

    # A coarse fixed grid avoids fitting arbitrary boundaries between tied or
    # nearly identical scores. Integer arithmetic includes exactly 2 pp.
    best = None
    for k in range(1, 40):
        threshold = k/40
        mask = p >= threshold
        m, h = int(mask.sum()), int(truth[mask].sum())
        if not m or h < hits or 50*(h*n - hits*m) < n*m:
            continue
        # Maximize the smaller safety margin, then precision and recall.
        margin = min((h-hits)/obs, h/m - hits/n - .02)
        rank = (margin, h/m, h, -abs(threshold-.5))
        if best is None or rank > best:
            best = rank
            rule.update(alerts=m, hits=h, threshold=threshold)
    return dict(rule, status="selected" if best is not None else "infeasible")


def fit(train, validation) -> dict:
    """Fit on train only. Each split is (X[n,d], speed[n], lead[n], binary y[n])."""
    raw, _, _, y = _sample(*train)
    model = dict(mean=raw.mean(axis=0).tolist(), std=raw.std(axis=0).tolist(),
                 train_pairs=len(raw), train_events=int(y.sum()))
    model["weights"] = _weights(_basis(raw, model), y)
    val, speed, lead, truth = _sample(*validation)
    logits = _basis(val, model) @ model["weights"]
    calibration = _calibration(logits, truth)
    model["calibration"] = calibration
    probability = expit(calibration["scale"]*logits + calibration["offset"])
    policy = {}
    for h in LEADS:
        keep = lead == h
        policy[str(h)] = _policy(probability[keep], speed[keep], truth[keep])
    model["policy"] = policy
    return model


def predict(model: dict, x, speed, lead) -> tuple[np.ndarray, np.ndarray]:
    """Return calibrated probability and deployed alert, including fallbacks."""
    raw, speed, lead = _inputs(x, speed, lead)
    logits = _basis(raw, model) @ model["weights"]
    c = model["calibration"]
    logits = c["scale"]*logits + c["offset"]
    if logits.shape != speed.shape or not np.isfinite(logits).all() or c["scale"] <= 0:
        raise ValueError("Invalid wind probability model")
    prob = expit(logits)
    alert = speed >= SPEED
    for h in LEADS:
        rule = model["policy"][str(h)]
        t = rule["threshold"]
        if rule["status"] == "selected" and t is not None and 0 < t < 1:
            keep = lead == h
            alert[keep] = prob[keep] >= t
        elif rule["status"] not in ("undefined", "sparse", "infeasible") or t is not None:
            raise ValueError("Invalid wind alert policy")
    return prob, alert
