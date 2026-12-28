"""WT-20261220 paired station warnings and IGRA wind scores at all 24 leads."""

from datetime import datetime, timezone

import numpy as np

from .wind_reliability_metrics import (
    _MASKS, _calibration, _columns, _number, _ratio, _scores, _wind_scores,
)

_LEADS = tuple(range(3, 73, 3))
_EVENTS = ("we", "wg", "raw", "new", "persistence")
_WIND = ("control", "we", "wg", "new")
_DRAWS = 10_000
_SEED = 20261207
_COMPARISONS = 2 * len(_LEADS) + 1
_TAIL = .05 / (2 * _COMPARISONS)


def _by_lead(lead, *columns):
    """One row of additive counts or sums per lead, including empty leads."""
    index = lead.astype(int) // 3 - 1
    return np.column_stack([np.bincount(index, weights=x, minlength=len(_LEADS)) for x in columns])


def _warnings(data, cuts):
    fields = ("truth", *_EVENTS, "wg_cut", "new_cut", "raw_cut")
    e = _columns(data, fields, ("truth", "persistence"))
    for name in fields:
        if not ((e[name] >= 0) & (e[name] <= 1)).all():
            raise ValueError(f"Invalid probability or cutoff {name}")
    lead, truth = e["lead"], e["truth"]
    endpoint = lead == 72
    if not np.array_equal(e["wg"][endpoint], e["we"][endpoint]) or not (e["wg_cut"][endpoint] == .05).all():
        raise ValueError("WG must reproduce WE at +72 h")

    result = {}
    for name in _EVENTS:
        p = e[name].astype(float)
        cutoff = {"we": .05, "persistence": .5}.get(name)
        if cutoff is None:
            cutoff = e[name + "_cut"].astype(float)
            for hour in np.unique(lead):
                observed = cutoff[lead == hour]
                frozen = cuts.setdefault((name, int(hour)), float(observed[0]))
                if not (observed == frozen).all():
                    raise ValueError(f"{name} threshold changed at +{hour} h")
        alarm = p >= cutoff
        result[name] = _by_lead(lead, ~truth & ~alarm, ~truth & alarm, truth & ~alarm, truth & alarm,
                                np.square(p - truth), p)
        # Calibration is descriptive over all leads. Keep raw probabilities intact.
        bins = np.minimum((10 * p).astype(int), 9)
        result["bins", name] = np.column_stack(
            [np.bincount(bins, weights=w, minlength=10) for w in (None, p, truth)]
        )
    return result


def _winds(data):
    names = {"control": "control", "we": "old", "wg": "wg", "new": "new",
             "noaa": "noaa", "persistence": "persistence"}
    vectors = [f"{m}_{c}" for m in names.values() for c in "uv"]
    w = _columns(data, ("u", "v", "high", *vectors), ("high",))
    errors = {name: np.stack([w[f"{field}_{c}"].astype(float) - w[c] for c in "uv"])
              for name, field in names.items()}
    result = {}
    for layer, eligible in (("all", np.ones_like(w["high"])), ("high", w["high"])):
        for support, references in _MASKS.items():
            paired = eligible.copy()
            for ref in references:
                paired &= np.isfinite(errors[ref]).all(axis=0)
            lead = w["lead"][paired]
            for name in _WIND + references:
                u, v = errors[name][:, paired]
                result[layer, support, name] = _by_lead(
                    lead, np.ones(len(lead)), u**2, v**2, np.abs(u), np.abs(v), u, v
                )
    return result


def _wind_summary(values):
    n, u2, v2, abs_u, abs_v, u, v = values
    return dict(**_wind_scores(n, u2, v2), mae_u=float(abs_u / n) if n else None,
                mae_v=float(abs_v / n) if n else None, bias_u=float(u / n) if n else None,
                bias_v=float(v / n) if n else None)


def _contrast(new, base):
    delta = {k: new[k] - base[k] if None not in (new[k], base[k]) else None for k in ("far", "pod")}
    # Compare counts exactly at the two-percentage-point boundary.
    alarms = new["tp"] + new["fp"]
    prior = base["tp"] + base["fp"]
    gain = base["fp"] * alarms - new["fp"] * prior
    delta["pass"] = (None not in delta.values() and new["tp"] >= base["tp"]
                     and 50 * gain >= alarms * prior)
    return delta


def _summary(block, i=None):
    def row(key):
        return block[key].sum(axis=0) if i is None else block[key][i]

    events = {}
    for name in _EVENTS:
        values = row(name)
        tn, fp, fn, tp = map(int, values[:4])
        events[name] = dict(tn=tn, fp=fp, fn=fn, tp=tp,
                            **_calibration(tn + fp + fn + tp, values[5], fn + tp),
                            **{k: _number(v) for k, v in _scores(values[:5]).items()})
        if i is None:
            events[name]["calibration"] = [
                dict(lower=j / 10, upper=(j + 1) / 10, **_calibration(*v))
                for j, v in enumerate(block["bins", name])
            ]
    wind = {
        layer: {support: {m: _wind_summary(row((layer, support, m))) for m in _WIND + refs}
                for support, refs in _MASKS.items()}
        for layer in ("all", "high")
    }
    return dict(events=events, wind=wind, vs_wg=_contrast(events["new"], events["wg"]),
                vs_we=_contrast(events["new"], events["we"]))


def _interval(delta, draws):
    valid = draws[np.isfinite(draws)]
    bounds = np.quantile(valid, [_TAIL, 1 - _TAIL]) if valid.size else [np.nan, np.nan]
    return dict(delta=_number(delta), supported=int(valid.size),
                lower=_number(bounds[0]), upper=_number(bounds[1]))


def _bootstrap(blocks):
    """Identical issue draws across leads, methods and both observing networks."""
    n = len(blocks)
    draws = np.random.default_rng(_SEED).integers(n, size=(_DRAWS, n))
    # One multiplicity matrix avoids expanding the station and IGRA observations.
    weights = np.zeros((_DRAWS + 1, n))
    weights[0] = 1
    np.add.at(weights, (np.arange(1, _DRAWS + 1)[:, None], draws), 1)

    def rates(name):
        cells = np.stack([b[name] for b in blocks])
        fp, fn, tp = (weights @ cells[:, :, i] for i in (1, 2, 3))
        return {"far": _ratio(fp, tp + fp), "pod": _ratio(tp, tp + fn)}

    def upper_v(name):
        stats = np.stack([b["high", "common", name].sum(axis=0) for b in blocks])
        return np.sqrt(_ratio(weights @ stats[:, 2], weights @ stats[:, 0]))

    new, wg = rates("new"), rates("wg")
    v = upper_v("new") - upper_v("we")
    result = dict(seed=_SEED, draws=_DRAWS, issues=n, unit="issue",
                  method="paired_percentile_bonferroni", family_confidence=.95,
                  comparisons=_COMPARISONS, quantiles=[_TAIL, 1 - _TAIL], events_contrast="new-wg",
                  v_high_contrast="new-we", v_high=_interval(v[0], v[1:]),
                  scientific_acceptance=False)
    full = result["v_high"]["supported"] == _DRAWS
    for key in new:
        diff = new[key] - wg[key]
        result[key] = {str(h): _interval(diff[0, i], diff[1:, i]) for i, h in enumerate(_LEADS)}
        full &= all(entry["supported"] == _DRAWS for entry in result[key].values())
    result["full_support"] = full
    return result


def summarize(cases):
    """Compare frozen decisions on paired rows. All differences are new minus reference.

    The point criteria are descriptive. Intervals condition on whole issues and
    defined ratios. Sparse or correlated issues cannot establish generalization.
    Each IGRA row represents one paired measurement, with speed errors in m/s.
    """
    cuts, issues = {}, {}
    for case in cases:
        key = case["issue"]
        stamp = datetime.fromisoformat(key.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        if stamp in issues:
            raise ValueError("Duplicate issue")
        issues[stamp] = (key, _warnings(case["events"], cuts) | _winds(case["wind"]))
    if not issues:
        raise ValueError("Empty cohort")
    blocks = dict(issues[t] for t in sorted(issues))
    ordered = list(blocks.values())
    totals = {key: np.sum([b[key] for b in ordered], axis=0) for key in ordered[0]}
    result = {str(h): _summary(totals, i) for i, h in enumerate(_LEADS)}
    result["all"] = _summary(totals)
    result["issues"] = {key: _summary(block) for key, block in blocks.items()}
    result["thresholds"] = {m: {str(h): cuts.get((m, h)) for h in _LEADS} for m in ("wg", "raw", "new")}
    result["bootstrap"] = _bootstrap(ordered)
    missed = [h for h in _LEADS if not result[str(h)]["vs_wg"]["pass"]]
    high = result["all"]["wind"]["high"]["common"]
    better = high["new"]["count"] > 0 and all(high["new"]["rmse_v"] < high[m]["rmse_v"]
                                               for m in ("control", "we", "wg"))
    result["criteria"] = dict(missed_leads=missed, all_leads=not missed, upper_v=better)
    result["scientific_acceptance"] = False
    return result
