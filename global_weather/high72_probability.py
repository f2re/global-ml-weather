"""HIGH72. Postprocess physical wind forecasts into P(speed >= 30 m/s).

All rows must already share the observation/terrain support. The caller binds
forecast and label manifests and enforces the 12+72 h split guard. Calibration
holds out entire training issues from the logistic fit, not from the wind core.
Validation chooses one alert threshold and never changes predicted probabilities.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

SCHEMA = "high72-profile-wind-30-v1"
INPUTS = ("u", "v", "pa", "lat", "hours", "month")
LEADS = tuple(range(3, 73, 3))
RIDGE = 0.001
FOLDS = 4
SEED = 461


def _numeric(x, key):
    a = np.asarray(x[key])
    if a.ndim != 1 or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite numeric vector for {key}")
    return a.astype(np.float64, copy=False)


def _features(x):
    """Use only issued vectors (m/s), pressure (Pa), latitude (degrees) and time."""
    u, v, pa, lat, hours, month = (_numeric(x, k) for k in INPUTS)
    if (any(a.shape != u.shape for a in (v, pa, lat, hours, month))
            or np.any((pa < 100) | (pa > 100000)) or np.any(np.abs(lat) > 90)
            or np.any((hours < 3) | (hours > 72))
            or not np.isin(month, np.arange(1, 13)).all()):
        raise ValueError("Invalid pressure, latitude, lead, month or feature lengths")

    # Fixed physical scales, no statistics from the forecast batch. Allow the
    # speed response to vary with layer, latitude, season and forecast age.
    s = (np.hypot(u, v) - 30.) / 15.
    z = np.log(100000. / pa)
    jet = np.exp(-.5 * (np.log(pa / 25000.) / .55)**2)
    upper = expit(np.log(5000. / pa) / .35)
    y = np.sin(np.deg2rad(lat))
    t = hours / 72.
    phase = (month - 1.) * np.pi / 6.
    winter = y * np.cos(phase)
    spring = y * np.sin(phase)
    design = np.column_stack((
        np.ones_like(s), s, np.tanh(s), u/30., v/30., z/3., jet, upper,
        y, y*y, t, np.cos(phase), np.sin(phase), winter, spring,
        s*jet, s*upper, s*t, s*y*y, s*winter, jet*y*y, jet*winter,
        upper*winter, upper*spring, upper*y*y,
    ))
    if not np.isfinite(design).all():
        raise ValueError("Nonfinite classifier features")
    return design


def _split(x):
    design = _features(x)
    year, issue = (_numeric(x, key) for key in ("year", "issue"))
    event, base = (np.asarray(x[key]) for key in ("event", "base"))
    if (not len(design) or any(a.shape != (len(design),) for a in (event, base, year, issue))
            or event.dtype != np.bool_ or base.dtype != np.bool_
            or np.any(year != np.floor(year)) or np.any(issue != np.floor(issue))):
        raise ValueError("Expected binary labels and integral issue identifiers")
    # Preserve the physical lead for the features. These bins reproduce the
    # common verification intervals (h-3,h] intersected with [3,72].
    lead = (3 * np.ceil(np.asarray(x["hours"], dtype=float) / 3)).astype(int)
    month = np.asarray(x["month"], dtype=int)
    groups = dict(year=year.astype(int), season=(month % 12)//3,
                  north=np.asarray(x["lat"]) >= 0, lead=lead)
    return design, event, base, groups, issue


def _balance(groups):
    """Four bounded raking passes over observed marginals. Never balance on labels."""
    w = np.ones(len(groups["year"]))
    bins = {}
    for name, values in groups.items():
        labels, group = np.unique(values, return_inverse=True)
        bins[name] = labels, group.ravel()
    for _ in range(4):
        for labels, group in bins.values():
            mass = np.bincount(group, weights=w)
            w *= (len(w) / len(labels) / mass)[group]
            np.clip(w, .25, 4., out=w)
    # Restore unit mean inside the box. Clipped marginals generally cannot
    # all be exactly uniform, so record achieved masses alongside counts.
    lo, hi = .25, 4.
    for _ in range(45):
        scale = (lo + hi)/2
        if np.clip(w * scale, .25, 4.).mean() < 1:
            lo = scale
        else:
            hi = scale
    w = np.clip(w * scale, .25, 4.)
    margins = {}
    for name, (labels, group) in bins.items():
        margins[name] = dict(labels=labels.tolist(), counts=np.bincount(group).tolist(),
                             mass=np.bincount(group, weights=w).tolist())
    return w, dict(minimum=float(w.min()), maximum=float(w.max()),
                   effective_n=float(w.sum()**2 / (w @ w)), margins=margins)


def _logistic(design, y, weights, *, calibrate=False):
    if not y.any() or y.all():
        raise ValueError("Both wind classes required in every training fit")
    w = weights / weights.sum()
    ridge = 1.e-5 if calibrate else RIDGE

    def objective(beta):
        logits = design @ beta
        loss = w @ (np.logaddexp(0., logits) - logits*y)
        grad = design.T @ (w * (expit(logits) - y))
        grad[1:] += ridge * beta[1:]
        return loss + .5 * ridge * (beta[1:] @ beta[1:]), grad

    # A nonnegative Platt slope prevents reversing the ranking on noisy folds.
    bounds = [(None, None), (0., None)] if calibrate else None
    opt = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B",
                   jac=True, bounds=bounds, options={"maxiter": 400, "ftol": 1.e-11})
    if not opt.success or not np.isfinite(opt.x).all() or not np.isfinite(opt.fun):
        raise RuntimeError(f"HIGH72 logistic fit failed: {opt.message}")
    return opt.x


def _calibrate(design, y, groups, issue):
    ids, index = np.unique(np.column_stack((groups["year"], issue)), axis=0, return_inverse=True)
    if len(ids) < FOLDS:
        raise ValueError("Insufficient training issues for grouped calibration")
    allocation = np.random.default_rng(SEED).permutation(len(ids)) % FOLDS
    folds = allocation[index.ravel()]
    scores = np.empty(len(y))
    for f in range(FOLDS):
        train = folds != f
        weights, _ = _balance({k: v[train] for k, v in groups.items()})
        beta = _logistic(design[train], y[train], weights)
        scores[~train] = design[~train] @ beta
    offset, slope = _logistic(np.column_stack((np.ones(len(y)), scores)), y,
                              np.ones(len(y)), calibrate=True)
    return dict(offset=float(offset), slope=float(slope), seed=SEED,
                issues_per_fold=np.bincount(allocation).tolist(),
                rows_per_fold=np.bincount(folds).tolist())


def _threshold(y, base, lead, p):
    """Minimize pooled validation FAR subject to no lost hits at any lead."""
    if not y.any():
        raise ValueError("No validation events for threshold selection")
    ceiling = 1.
    rows = {}
    for h in LEADS:
        group = lead == h
        observed = y & group
        required = int((base & observed).sum())
        if required:
            # Highest threshold retaining at least the required hit count.
            ceiling = min(ceiling, float(np.partition(p[observed], -required)[-required]))
        rows[str(h)] = dict(n=int(group.sum()), events=int(observed.sum()),
                            base_alerts=int(base[group].sum()), base_hits=required)

    order = np.argsort(-p, kind="stable")
    sorted_p = p[order]
    # Evaluate whole ties only. Compare precision by exact cross multiplication.
    hits = np.cumsum(y[order])
    ends = np.flatnonzero(np.r_[sorted_p[1:] != sorted_p[:-1], True] & (sorted_p <= ceiling))
    best = int(ends[0])
    for j in ends[1:].tolist():
        lhs, rhs = int(hits[j])*(best+1), int(hits[best])*(j+1)
        if lhs > rhs or (lhs == rhs and hits[j] > hits[best]):
            best = j
    threshold = float(sorted_p[best])
    alert = p >= threshold
    for h in LEADS:
        group = lead == h
        rows[str(h)].update(alerts=int(alert[group].sum()), hits=int((alert & y & group).sum()))
        if rows[str(h)]["hits"] < rows[str(h)]["base_hits"]:
            raise RuntimeError("Validation hit constraint violated")
    return threshold, dict(n=len(y), events=int(y.sum()), base_alerts=int(base.sum()),
                           base_hits=int((base & y).sum()), alerts=int(alert.sum()),
                           hits=int((alert & y).sum()), by_lead=rows)


def fit(train, validation) -> dict:
    """Use only training labels for the classifier and its calibration."""
    design, y, _, groups, issue = _split(train)
    val, target, base, val_groups, _ = _split(validation)
    if groups["year"].max() >= val_groups["year"].min():
        raise ValueError("Expected validation in later years than training")
    weights, balance = _balance(groups)
    calibration = _calibrate(design, y, groups, issue)
    beta = _logistic(design, y, weights)
    model = dict(schema=SCHEMA, coefficients=beta.tolist(), calibration=calibration,
                 balance=balance, train_pairs=len(y), train_events=int(y.sum()))
    p = _probabilities(model, val)
    model["threshold"], model["validation"] = _threshold(target, base, val_groups["lead"], p)
    return model


def _probabilities(model, design):
    beta = np.asarray(model["coefficients"], dtype=float)
    slope, offset = (float(model["calibration"][k]) for k in ("slope", "offset"))
    if (model["schema"] != SCHEMA or beta.shape != (design.shape[1],)
            or not np.isfinite(beta).all() or not np.isfinite([slope, offset]).all() or slope < 0):
        raise ValueError("Invalid HIGH72 probability model")
    # Fix reduction order even when the forecast is evaluated in tiles.
    logits = slope * np.einsum("ij,j->i", design, beta, optimize=False) + offset
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite HIGH72 score")
    return expit(logits)


def predict(model, x) -> np.ndarray:
    """Return one calibrated probability per supported forecast location."""
    return _probabilities(model, _features(x))


def decide(model, x) -> np.ndarray:
    threshold = float(model["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid alert threshold")
    return predict(model, x) >= threshold


def metrics(y_bool, probabilities) -> dict:
    """Unweighted paired scores. Empty bins have no reliability estimate."""
    y = np.asarray(y_bool)
    p = np.asarray(probabilities, dtype=float)
    if (y.ndim != 1 or (len(y) and y.dtype != np.bool_) or p.shape != y.shape
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("Expected aligned binary labels and finite probabilities")
    bins = np.minimum((p * 10).astype(int), 9)
    reliability = []
    error = 0.
    for j in range(10):
        keep = bins == j
        count = int(keep.sum())
        pred = float(p[keep].mean()) if count else None
        obs = float(y[keep].mean()) if count else None
        if count:
            error += count * abs(pred - obs)
        reliability.append(dict(lower=j/10, upper=(j+1)/10, count=count, predicted=pred, observed=obs))
    q = np.clip(p, 1.e-12, 1.-1.e-12)
    return dict(n=len(y), events=int(y.sum()), reliability=reliability,
                brier=float(np.square(p-y).mean()) if len(y) else None,
                logloss=float(-np.where(y, np.log(q), np.log1p(-q)).mean()) if len(y) else None,
                ece=error/len(y) if len(y) else None)
