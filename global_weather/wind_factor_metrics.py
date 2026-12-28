"""Paired WF diagnostics. No thresholds are selected by this module."""
from itertools import product

import numpy as np

from .tail_metrics import _contrast
from .wind_factors import CODES
from .wind_reliability_metrics import _number, _ratio, _scores

HOURS = tuple(range(3, 73, 3))


def tables(y, mask, prob, cut):
    """Return additive rows for one issue, retaining empty leads."""
    if (y.shape != mask.shape or prob.shape != y.shape or y.dtype != bool or mask.dtype != bool
            or y.shape[0] != 24 or np.shape(cut) != (24, 1)
            or any(not np.isfinite(a).all() or (a<0).any() or (a>1).any() for a in (prob, cut))):
        raise ValueError("Bad event support, probabilities or thresholds")
    p = prob.astype(float)
    alarm = p >= cut
    return np.stack([(mask & a).sum(1) for a in (~y & ~alarm, ~y & alarm, y & ~alarm, y & alarm)]
                    + [np.where(mask, np.square(p-y), 0.).sum(1)], 1)


def summary(row):
    events = {}
    for name, counts in row.items():
        tn, fp, fn, tp = map(int, counts[:4])
        events[name] = dict(tn=tn, fp=fp, fn=fn, tp=tp, count=tn+fp+fn+tp,
                            **{k: _number(v) for k, v in _scores(counts).items()})
    support = {(v["count"], v["tp"]+v["fn"]) for v in events.values()}
    if len(support) != 1:
        raise ValueError("Incompatible denominators")
    vs = {k: _contrast(events[k], events["wg"]) for k in CODES}
    effects = {}
    for i, name in enumerate("ABC"):
        pairs = [(k, k[:i]+"1"+k[i+1:]) for k in CODES if k[i]=="0"]
        effects[name] = {}
        for metric in ("far", "pod", "brier"):
            if any(events[k][metric] is None for k in CODES):
                effects[name][metric] = None
            else:
                effects[name][metric] = float(np.mean([events[b][metric]-events[a][metric] for a, b in pairs]))
    return dict(events=events, vs_wg=vs, effects=effects)


def bootstrap(blocks):
    """Paired resampling by issue. Any undefined draw prevents confirmation."""
    n = len(blocks)
    seed, size = 20261207, 10_000
    draws = np.random.default_rng(seed).integers(n, size=(size, n))
    w = np.zeros((size, n))
    np.add.at(w, (np.arange(size)[:, None], draws), 1)
    rates = {}
    for name in ("111", "wg"):
        counts = np.stack([b[name] for b in blocks])
        fp, fn, tp = (w@counts[:, :, j] for j in (1, 2, 3))
        rates[name] = {"far": _ratio(fp, tp+fp), "pod": _ratio(tp, tp+fn)}
    alpha = .05/(2*48)
    ci = {str(h): {} for h in HOURS}
    for j, metric in product(range(24), ("far", "pod")):
        diff = rates["111"][metric][:, j]-rates["wg"][metric][:, j]
        valid = diff[np.isfinite(diff)]
        lower, upper = np.quantile(valid, [alpha, 1-alpha]) if len(valid) else (np.nan, np.nan)
        passed = len(valid)==size and (upper <= -.02 if metric=="far" else lower >= 0)
        ci[str(HOURS[j])][metric] = dict(lower=_number(lower), upper=_number(upper),
                                         supported=len(valid), confirmed=bool(passed))
    return dict(seed=seed, draws=size, issues=n, family=48, unit="issue", alpha=alpha, intervals=ci)


def reachable(prob, truth, base):
    """Post-hoc bound on ranking only. Return no thresholds, rules or fitted decisions."""
    if base["far"] is None or base["pod"] is None:
        return None
    order = np.argsort(-prob, kind="stable")
    last = np.r_[np.diff(prob[order]) != 0, True]
    hits = truth[order].cumsum()
    eligible = np.flatnonzero(last & (hits>=base["tp"]))
    best = eligible[np.argmax(hits[eligible]/(eligible+1))]
    alerts = base["tp"]+base["fp"]
    gain = int(hits[best])*alerts-base["tp"]*int(best+1)
    return dict(max_far_reduction=float(gain/((best+1)*alerts)), feasible=bool(50*gain>=(best+1)*alerts))


def paired(blocks, rankings):
    if not blocks or len(blocks)!=len(rankings):
        raise ValueError("Missing paired issues")
    counts = {k: np.stack([b[k] for b in blocks]).sum(0) for k in blocks[0]}
    ci = bootstrap(blocks)
    leads = {}
    for j, h in enumerate(HOURS):
        result = summary({k: v[j] for k, v in counts.items()})
        p, y, mask = (np.concatenate([r[i][j] for r in rankings]) for i in range(3))
        result["ranking_bound"] = reachable(p[mask], y[mask], result["events"]["wg"])
        leads[str(h)] = result
    return dict(leads=leads, pooled=summary({k: v.sum(0) for k, v in counts.items()}),
                bootstrap=ci, passes={k: sum(r["vs_wg"][k]["pass"] for r in leads.values()) for k in CODES},
                confirmed=sum(all(a["confirmed"] for a in v.values()) for v in ci["intervals"].values()))
