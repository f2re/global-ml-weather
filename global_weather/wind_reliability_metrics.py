"""WR-20261215 paired warning scores and IGRA vector errors in m/s."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np


_CORE = ("control", "old", "new")
_REFERENCES = ("noaa", "persistence")
_MASKS = {"common": (), "noaa": ("noaa",), "persistence": ("persistence",), "both": _REFERENCES}
_DRAWS = 10_000
_SEED = 20261207
_TAIL = 0.05 / (2 * 5)


def _columns(data, fields, flags):
    """Reject broken pairs. Only optional reference winds can be missing."""
    columns = {}
    lead = np.asarray(data["lead"])
    if lead.ndim != 1 or not np.isin(lead, np.arange(3, 73, 3)).all():
        raise ValueError("Expected 1D leads in hours from +3 to +72.")
    columns["lead"] = lead
    for name in fields:
        x = np.asarray(data[name])
        if x.shape != lead.shape or x.dtype.kind not in "buif":
            raise ValueError(f"Invalid paired column {name}.")
        if name in flags:
            if not np.isin(x, (0, 1)).all():
                raise ValueError(f"Invalid indicator {name}.")
            x = x.astype(bool, copy=False)
        elif name in ("old", "new"):
            if not ((x >= 0) & (x <= 1)).all():
                raise ValueError(f"Invalid probability {name}.")
        elif np.isinf(x).any() or (not name.startswith(("noaa_", "persistence_")) and np.isnan(x).any()):
            raise ValueError(f"Invalid wind {name}.")
        columns[name] = x
    return columns


def _empty_stats():
    # Add counts and sums over issues before computing ratios and square roots.
    stats = {}
    for model in ("old", "new", "persistence"):
        stats["events", model] = np.zeros(5)  # TN, FP, FN, TP, sum of Brier losses
        stats["bins", model] = np.zeros((3, 10))  # counts, sum of p, count of positives
    for layer in ("all", "high"):
        for support, extra in _MASKS.items():
            for model in _CORE + extra:
                stats[layer, support, model] = np.zeros(3)  # paired count, SSE U, SSE V
    return stats


def _accumulate(stats, events, wind, thresholds, lead, endpoint_guard=False):
    e = slice(None) if lead is None else events["lead"] == lead
    truth = events["truth"][e]
    for model, cutoff in thresholds.items():
        p = events[model][e].astype(float, copy=False)
        if endpoint_guard and model == "new":
            cutoff = np.where(events["lead"][e] == 72, thresholds["old"], cutoff)
        cells = 2 * truth.astype(int) + (p >= cutoff)
        stats["events", model][:4] += np.bincount(cells, minlength=4)
        stats["events", model][4] += np.square(p - truth).sum()
        index = np.minimum((10 * p).astype(int), 9)
        for i, weight in enumerate((None, p, truth)):
            stats["bins", model][i] += np.bincount(index, weights=weight, minlength=10)

    w = slice(None) if lead is None else wind["lead"] == lead
    high = wind["high"][w]
    errors = {
        model: tuple(np.square(wind[f"{model}_{c}"][w].astype(float) - wind[c][w]) for c in "uv")
        for model in _CORE + _REFERENCES
    }
    paired = {m: np.isfinite(errors[m][0]) & np.isfinite(errors[m][1]) for m in _REFERENCES}
    for layer, selected in (("all", np.ones_like(high)), ("high", high)):
        for support, extra in _MASKS.items():
            valid = selected.copy()
            for m in extra:
                valid &= paired[m]
            count = valid.sum()
            for model in _CORE + extra:
                u, v = errors[model]
                stats[layer, support, model] += (count, u[valid].sum(), v[valid].sum())


def _ratio(num, den):
    return np.divide(num, den, out=np.full_like(den, np.nan, dtype=float), where=den > 0)


def _scores(cells):
    tn, fp, fn, tp, loss = cells.T
    return dict(far=_ratio(fp, tp + fp), pod=_ratio(tp, tp + fn), csi=_ratio(tp, tp + fp + fn),
                brier=_ratio(loss, tn + fp + fn + tp))


def _number(value):
    return float(value) if np.isfinite(value) else None


def _calibration(count, total, positive):
    return dict(count=int(count), mean_probability=float(total / count) if count else None,
                observed_rate=float(positive / count) if count else None)


def _wind_scores(count, u, v):
    return dict(count=int(count), rmse_u=float(np.sqrt(u / count)) if count else None,
                rmse_v=float(np.sqrt(v / count)) if count else None,
                rmse_vector=float(np.sqrt((u + v) / count)) if count else None)


def _summary(stats, thresholds):
    events = {}
    for model, cutoff in thresholds.items():
        cells, bins = stats["events", model], stats["bins", model]
        tn, fp, fn, tp = map(int, cells[:4])
        calibration = [
            dict(lower=i / 10, upper=(i + 1) / 10, **_calibration(*values))
            for i, values in enumerate(bins.T)
        ]
        events[model] = dict(
            threshold=cutoff, tn=tn, fp=fp, fn=fn, tp=tp, calibration=calibration,
            **_calibration(*bins.sum(axis=1)), **{k: _number(v) for k, v in _scores(cells).items()},
        )
    wind = {
        layer: {
            support: {m: _wind_scores(*stats[layer, support, m]) for m in _CORE + extra}
            for support, extra in _MASKS.items()
        }
        for layer in ("all", "high")
    }
    return dict(events=events, wind=wind)


def _bootstrap(blocks):
    """Use the same issue draws for all five contrasts. Row zero is the point estimate."""
    n = len(blocks)
    rng = np.random.default_rng(_SEED)
    draws = rng.integers(n, size=(_DRAWS, n)) if n else np.empty((0, 0), dtype=int)
    indices = np.vstack((np.arange(n), draws))

    def pooled(key, width):
        values = np.asarray([b[key] for b in blocks]).reshape(n, width)
        return values[indices].sum(axis=1)

    def upper_v(model):
        count, _, v = pooled(("high", "common", model), 3).T
        return np.sqrt(_ratio(v, count))

    new = _scores(pooled(("events", "new"), 5))
    old = _scores(pooled(("events", "old"), 5))
    changes = {k: new[k] - old[k] for k in new}
    changes["v_high"] = upper_v("new") - upper_v("control")
    result = dict(
        seed=_SEED, draws=len(draws), issues=n, unit="issue", method="paired_percentile_bonferroni",
        family_confidence=0.95, comparisons=5, quantiles=[_TAIL, 1 - _TAIL],
        events_contrast="new-old", v_high_contrast="new-control", scientific_acceptance=False,
        limitations=[
            "Независимость погодных эпизодов по датам выпуска не установлена.",
            "Границы рассчитаны по повторам с определёнными обеими оценками. "
            "При неполной поддержке вывод по семейству не подтверждён.",
        ],
    )
    if n <= 3:
        result["limitations"].append(
            "При трёх выпусках или меньше возможно не более 27 упорядоченных выборок. "
            "Интервалы служат только для описания этих дат."
        )
    for key, series in changes.items():
        valid = series[1:][np.isfinite(series[1:])]
        bounds = np.quantile(valid, result["quantiles"]) if valid.size else (None, None)
        result[key] = dict(delta=_number(series[0]), supported=int(valid.size),
                           lower=float(bounds[0]) if valid.size else None,
                           upper=float(bounds[1]) if valid.size else None)
    return result


def report(cases, *, endpoint_guard=False):
    """Score one cohort. Truth is strict p95 exceedance, decisions use p >= threshold.

    Events and IGRA rows have independent supports. A row in wind must pair both
    components of one sounding level. Calibration bins are left-closed and the
    last includes 1. Persistence warnings are deterministic probabilities.
    """
    totals = {lead: _empty_stats() for lead in (None, 24, 48, 72)}
    thresholds = dict(old=0.05, new=None, persistence=0.5)
    blocks = {}
    issues = {}
    vectors = [f"{model}_{c}" for model in _CORE + _REFERENCES for c in "uv"]
    for case in cases:
        issue = case["issue"]
        stamp = datetime.fromisoformat(issue.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        if stamp in blocks:
            raise ValueError("Duplicate issue.")
        threshold = np.asarray(case["events"]["threshold"])
        if threshold.ndim or not 0 <= float(threshold) <= 1:
            raise ValueError("Invalid WR threshold.")
        if thresholds["new"] is not None and thresholds["new"] != float(threshold):
            raise ValueError("WR threshold changed between issues.")
        thresholds["new"] = float(threshold)
        events = _columns(case["events"], ("old", "new", "truth", "persistence"), ("truth", "persistence"))
        if endpoint_guard:
            end = events["lead"] == 72
            if not np.array_equal(events["old"][end], events["new"][end]):
                raise ValueError("Endpoint guard did not reproduce WE probabilities")
        wind = _columns(case["wind"], ("u", "v", "high", *vectors), ("high",))
        block = _empty_stats()
        for lead, total in totals.items():
            if lead is None:
                _accumulate(block, events, wind, thresholds, lead, endpoint_guard)
                for key, value in block.items():
                    total[key] += value
            else:
                _accumulate(total, events, wind, thresholds, lead, endpoint_guard)
        blocks[stamp] = block
        issues[issue] = _summary(block, thresholds)

    result = {str(lead or "all"): _summary(total, thresholds) for lead, total in totals.items()}
    result["issues"] = issues
    if endpoint_guard:
        for entry in [result["all"], *issues.values()]:
            entry["events"]["new"]["threshold_at_72h"] = thresholds["old"]
        result["72"]["events"]["new"]["threshold"] = thresholds["old"]
    result["bootstrap"] = _bootstrap([blocks[key] for key in sorted(blocks)])
    return result
