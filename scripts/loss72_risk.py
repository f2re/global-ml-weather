"""LOSS72 paired ablations for the 30 m/s profile alert.

The caller supplies the common STABLE72 mask and held-out auxiliary forecasts.
Only the alert threshold sees validation labels. No features use the control,
target wind, station identifier or statistics computed over the forecast batch.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from global_weather import high72_probability as reference

EXPANDED_SCHEMA = "loss72-profile-wind-30-interactions-v1"
VARIANTS = ("bce", "mixed", "expanded_bce", "expanded")


def _expand(design):
    """Append 24 dimensionless interactions to the fixed HIGH72 basis."""
    if design.shape[1] != 25 or reference.SCHEMA != "high72-profile-wind-30-v1":
        raise ValueError("Changed HIGH72 feature basis")
    # Reuse the exact transformations of forecast speed, pressure, latitude,
    # lead and issue month used by the paired reference.
    s, tanh_s, jet, upper, y2, t, winter = design[:, [1, 2, 6, 7, 9, 10, 13]].T
    contexts = (jet*y2, jet*winter, upper*winter, upper*y2, t*y2, t*winter)
    responses = (tanh_s, np.exp(-.5*(s/.5)**2), t)
    # First four plain contexts already occur in the reference.
    interactions = [context*response for context in contexts for response in responses]
    return np.column_stack((design, *contexts[4:], *interactions, jet*t, upper*t, t*t, s*t*t))


def _mixed_objective(beta, design, event, mass, brier_weight):
    """BCE plus a forecast-dependent Brier penalty, with analytic derivative."""
    logits = design @ beta
    p = expit(logits)
    error = p - event
    loss = mass @ (np.logaddexp(0., logits) - logits*event + brier_weight*error**2)
    grad = design.T @ (mass*error*(1. + 2.*brier_weight*p*(1.-p)))
    grad[1:] += reference.RIDGE * beta[1:]
    return loss + .5*reference.RIDGE*(beta[1:] @ beta[1:]), grad


def _estimate(design, event, weights, mixed):
    if not mixed:
        return reference._logistic(design, event, weights)
    if event.all() or not event.any():
        raise ValueError("Both wind classes required in every training fit")
    # Column 1 = (forecast speed in m/s - 30)/15. Both labels receive the
    # same multiplier for any given input, preserving the proper scoring rule.
    brier_weight = 2. * (1. + 2.*np.exp(-.5*(design[:, 1]*15./6.)**2))
    opt = minimize(_mixed_objective, np.zeros(design.shape[1]),
                   args=(design, event, weights / weights.sum(), brier_weight),
                   method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1.e-11})
    if (not opt.success or not np.isfinite(opt.fun) or not np.isfinite(opt.x).all()
            or not np.isfinite(opt.jac).all()):
        raise RuntimeError(f"LOSS72 mixed fit failed: {opt.message}")
    return opt.x


def _calibrate(design, event, groups, issue, mixed):
    """Reuse the HIGH72 issue allocation and Platt fit for both objectives."""
    ids, index = np.unique(np.column_stack((groups["year"], issue)), axis=0, return_inverse=True)
    if len(ids) < reference.FOLDS:
        raise ValueError("Insufficient training issues for grouped calibration")
    allocation = np.random.default_rng(reference.SEED).permutation(len(ids)) % reference.FOLDS
    folds = allocation[index.ravel()]
    scores = np.empty(len(event))
    for fold in range(reference.FOLDS):
        train = folds != fold
        weights, _ = reference._balance({k: v[train] for k, v in groups.items()})
        beta = _estimate(design[train], event[train], weights, mixed)
        scores[~train] = design[~train] @ beta
    ones = np.ones(len(event))
    offset, slope = reference._logistic(np.column_stack((ones, scores)), event, ones, calibrate=True)
    return dict(offset=float(offset), slope=float(slope), seed=reference.SEED,
                issues_per_fold=np.bincount(allocation).tolist(), rows_per_fold=np.bincount(folds).tolist())


def predict(model, x) -> np.ndarray:
    """One probability per supported forecast. Accept frozen STABLE72 too."""
    if model.get("schema") == reference.SCHEMA:
        return reference.predict(model, x)
    if model.get("schema") != EXPANDED_SCHEMA:
        raise ValueError("Unknown LOSS72 wind classifier")
    design = _expand(reference._features(x))
    beta = np.asarray(model["coefficients"], dtype=float)
    slope, offset = (float(model["calibration"][key]) for key in ("slope", "offset"))
    if (beta.shape != (design.shape[1],) or not np.isfinite(beta).all()
            or not np.isfinite([slope, offset]).all() or slope < 0):
        raise ValueError("Invalid LOSS72 probability model")
    scores = slope * np.einsum("ij,j->i", design, beta, optimize=False) + offset
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite LOSS72 score")
    return expit(scores)


def fit(train, validation, *, variant="mixed") -> dict:
    """Factorial comparison of the loss and interactions on fixed issue sets."""
    if variant not in VARIANTS:
        raise ValueError("Unknown LOSS72 variant")
    design, y, _, groups, issue = reference._split(train)
    _, event, base, val_groups, _ = reference._split(validation)
    if (np.any((groups["year"] < 2005) | (groups["year"] > 2022))
            or np.any(val_groups["year"] != 2025)):
        raise ValueError("Expected held-out 2005–2022 training and 2025 validation")
    if variant == "bce":
        return reference.fit(train, validation)
    expanded = variant in ("expanded", "expanded_bce")
    mixed = variant in ("mixed", "expanded")
    if expanded:
        design = _expand(design)
    calibration = _calibrate(design, y, groups, issue, mixed)
    weights, balance = reference._balance(groups)
    beta = _estimate(design, y, weights, mixed)
    model = dict(schema=EXPANDED_SCHEMA if expanded else reference.SCHEMA, variant=variant,
                 coefficients=beta.tolist(), calibration=calibration, balance=balance,
                 train_pairs=len(y), train_events=int(y.sum()))
    model["threshold"], model["validation"] = reference._threshold(
        event, base, val_groups["lead"], predict(model, validation))
    return model
