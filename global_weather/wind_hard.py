"""GS5. Train-only logistic boosting for measured profile winds >=30 m/s.

The caller supplies frozen forecast features at the requested coordinates.
The classifier has no coupling to the dynamics or access to validation labels.
Thresholds and calibration are separate decisions outside this module.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from .wind_probability import SPEED, _inputs, _sample

SCHEMA = "wind-hard-1"
FEATURES = ("speed", "lead", "u", "v", "du", "dv", "sin_lat", "sin_lon", "cos_lon",
            "log_pa", "sin_year", "cos_year")
ROUNDS, DEPTH, BINS, SAMPLE, SEED = 96, 5, 64, 65536, 461
RIDGE, RATE, MAX_STEP = 5., .10, 2.


def _weights(speed, y, hard):
    """Weight actual negatives near the forecast threshold, undo the odds shift.

    Conditional on the inputs, weighted cross-entropy is optimized at odds
    p/((1-p)*w). Using z-log(w) for both classes in the loss therefore targets
    z=logit(p). Predictions use z directly, subject to external calibration.
    """
    scale = 1 + 2*np.maximum(1 - np.abs(speed-SPEED)/5, 0) if hard else np.ones_like(speed)
    return np.where(y, 1., scale), np.log(scale)


def _bin(raw):
    """Quantile cuts depend only on train. Equality goes to the higher bin."""
    cuts = []
    bins = np.empty((raw.shape[1], len(raw)), dtype=np.uint8)
    levels = np.arange(1, BINS)/BINS
    for j, column in enumerate(raw.T):
        edges = np.quantile(column, levels, method="nearest")
        if j == 0:
            edges = np.append(edges, SPEED)
        edges = np.unique(edges)
        edges = edges[(edges > column.min()) & (edges <= column.max())]
        cuts.append(edges)
        bins[j] = np.searchsorted(edges, column, side="right")
    return cuts, bins


def _split(bins, cuts, leaf, size, grad, hess):
    """Choose one feature and cut across all current leaves by Newton gain."""
    best = None
    gain = 1.e-10
    for j, edges in enumerate(cuts):
        if not len(edges):
            continue
        width = len(edges)+1
        key = width*leaf + bins[j]
        g = np.bincount(key, grad, minlength=size*width).reshape(size, width).cumsum(1)
        h = np.bincount(key, hess, minlength=size*width).reshape(size, width).cumsum(1)
        parent_g, parent_h = g[:, -1:], h[:, -1:]
        left_g, left_h = g[:, :-1], h[:, :-1]
        scores = (left_g**2/(left_h+RIDGE)
                  + (parent_g-left_g)**2/(parent_h-left_h+RIDGE)
                  - parent_g**2/(parent_h+RIDGE)).sum(0)
        k = int(np.argmax(scores))
        if scores[k] > gain:
            gain = scores[k]
            best = (j, k)
    return best


def fit(x, speed, lead, y, *, hard: bool) -> dict:
    """Fit one ablation on training examples only. Save ordinary JSON numbers."""
    raw, speed, _, truth = _sample(x, speed, lead, y)
    if type(hard) is not bool or raw.shape[1] != len(FEATURES):
        raise ValueError("Expected alert_season features and a boolean variant")
    if truth.all() or not truth.any():
        raise ValueError("Both event classes are required")
    weights, offset = _weights(speed, truth, hard)
    initial = float(logit(truth.mean()))
    logits = np.full(len(raw), initial)
    cuts, bins = _bin(raw)
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(ROUNDS):
        sample = (rng.choice(len(raw), SAMPLE, replace=False)
                  if len(raw) > SAMPLE else np.arange(len(raw)))
        subset = np.ascontiguousarray(bins[:, sample])
        p = expit(logits[sample]-offset[sample])
        grad = weights[sample]*(truth[sample]-p)
        hess = weights[sample]*p*(1-p)
        leaf = np.zeros(len(sample), dtype=np.intp)
        ids = np.zeros(len(raw), dtype=np.uint8)
        splits = []
        for depth in range(DEPTH):
            split = _split(subset, cuts, leaf, 1 << depth, grad, hess)
            if split is None:
                break
            j, k = split
            leaf = 2*leaf + (subset[j] > k)
            ids = 2*ids + (bins[j] > k)
            splits.append([j, float(cuts[j][k])])
        size = 1 << len(splits)
        residual = np.bincount(leaf, grad, minlength=size)
        curvature = np.bincount(leaf, hess, minlength=size)
        update = RATE*np.clip(residual/(curvature+RIDGE), -MAX_STEP, MAX_STEP)
        if not np.isfinite(update).all():
            raise FloatingPointError("Nonfinite wind tree")
        logits += update[ids]
        trees.append(dict(splits=splits, values=update.tolist()))
    return dict(schema=SCHEMA, features=list(FEATURES), hard=hard, seed=SEED, initial=initial,
                train_pairs=len(raw), train_events=int(truth.sum()), sample=min(len(raw), SAMPLE),
                upweighted=int((weights > 1).sum()), trees=trees)


def predict(model, x, speed, lead) -> np.ndarray:
    """Replay serialized cut points on frozen features, without label-dependent inputs."""
    raw, _, _ = _inputs(x, speed, lead)
    if (raw.shape[1] != len(FEATURES) or model["schema"] != SCHEMA
            or model["features"] != list(FEATURES) or len(model["trees"]) != ROUNDS
            or type(model["hard"]) is not bool or not np.isfinite(model["initial"])):
        raise ValueError("Incompatible wind classifier")
    logits = np.full(len(raw), model["initial"], dtype=float)
    for tree in model["trees"]:
        splits = tree["splits"]
        values = np.asarray(tree["values"], float)
        if (len(splits) > DEPTH or values.shape != (1 << len(splits),)
                or not np.isfinite(values).all() or (np.abs(values) > MAX_STEP*RATE).any()):
            raise ValueError("Invalid wind tree")
        ids = np.zeros(len(raw), dtype=np.uint8)
        for j, cut in splits:
            if type(j) is not int or not 0 <= j < len(FEATURES) or not np.isfinite(cut):
                raise ValueError("Invalid wind split")
            ids = 2*ids + (raw[:, j] >= cut)
        logits += values[ids]
    if not np.isfinite(logits).all():
        raise FloatingPointError("Nonfinite wind scores")
    return expit(logits)
