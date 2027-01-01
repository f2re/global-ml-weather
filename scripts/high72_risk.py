"""HIGH72 wind probabilities on exactly the common season72_score wind mask."""
from datetime import datetime, timedelta
from math import fsum

import numpy as np

from global_weather.high72_probability import LEADS, metrics, predict
from global_weather.pipeline.io import digest
from scripts.alert_metrics import SEASONS, counts
from scripts.gs5_score import gate


def evaluate(data, dates, keep, model):
    """Return sufficient statistics for one UTC issue, including empty strata."""
    valid = np.asarray(keep)
    if (len(dates) != 1 or dates[0].utcoffset() != timedelta(0)
            or valid.dtype != np.bool_ or valid.ndim != 1
            or data["cycle"].shape != valid.shape or np.any(data["cycle"] != 0)
            or data["coords"].shape != (len(valid), 4) or data["z"].shape != valid.shape):
        raise ValueError("Expected one matching UTC cycle and boolean comparison mask")
    for key in ("obs", "base", "new", "gfs"):
        if data[key].shape != (len(valid), 2) or not np.isfinite(data[key][valid]).all():
            raise ValueError("Missing common forecast or observation")
    if np.any(data["underground"][valid]) or np.isinf(data["z"][valid]).any():
        raise ValueError("Unsupported pressure or height")

    issue = dates[0]
    lat, _, pa, hours = data["coords"][valid].T
    u, v = data["new"][valid].T
    x = dict(u=u, v=v, pa=pa, lat=lat, hours=hours, month=np.full(len(pa), issue.month))
    p = predict(model, x)
    threshold = float(model["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid frozen threshold")
    alert = p >= threshold
    base = np.hypot(*data["base"][valid].T) >= 30.
    truth = np.hypot(*data["obs"][valid].T) >= 30.
    lead = 3 * np.ceil(hours / 3)
    above = data["z"][valid] > 25000.

    def group(mask):
        y = truth[mask]
        old = counts(y, base[mask])
        new = counts(y, alert[mask])
        return dict(**metrics(y, p[mask]), base=old, new=new, gate=gate(old, new),
                    base_brier=float(np.mean(base[mask] != y)) if len(y) else None)

    return dict(issue=issue.isoformat(), model_sha256=digest(model), threshold=threshold,
                total=group(np.ones_like(truth)), upper=group(above),
                by_lead={str(h): group(lead == h) for h in LEADS},
                upper_by_lead={str(h): group(above & (lead == h)) for h in LEADS})


def _merge(rows):
    """Aggregate by pairs and bin mass. ECE cannot be averaged across issues."""
    n = sum(r["n"] for r in rows)
    events = sum(r["events"] for r in rows)

    def alerts(key):
        hits = sum(r[key]["hits"] for r in rows)
        count = sum(r[key]["alerts"] for r in rows)
        if not (0 <= hits <= events <= n and hits <= count <= hits+n-events):
            raise ValueError("Invalid pooled alert counts")
        return dict(hits=hits, false=count-hits, misses=events-hits, alerts=count,
                    far=(count-hits)/count if count else None, pod=hits/events if events else None)

    base, new = alerts("base"), alerts("new")
    reliability = []
    error = 0.
    for j in range(10):
        bins = [r["reliability"][j] for r in rows]
        count = sum(b["count"] for b in bins)
        predicted = observed = None
        if count:
            predicted = fsum(b["predicted"]*b["count"] for b in bins if b["count"]) / count
            observed = fsum(b["observed"]*b["count"] for b in bins if b["count"]) / count
            error += count * abs(predicted - observed)
        reliability.append(dict(lower=j/10, upper=(j+1)/10, count=count,
                                predicted=predicted, observed=observed))
    if sum(b["count"] for b in reliability) != n:
        raise ValueError("Mismatched calibration bins")

    def mean(key):
        return fsum(r[key]*r["n"] for r in rows if r["n"]) / n if n else None

    return dict(n=n, events=events, base=base, new=new, gate=gate(base, new),
                brier=mean("brier"), logloss=mean("logloss"), ece=error/n if n else None,
                reliability=reliability, base_brier=(base["false"]+base["misses"])/n if n else None)


def _panel(issues):
    panel = {name: _merge([r[name] for r in issues]) for name in ("total", "upper")}
    for name, total in (("by_lead", "total"), ("upper_by_lead", "upper")):
        rows = {str(h): _merge([r[name][str(h)] for r in issues]) for h in LEADS}
        summary = panel[total]
        for key in ("n", "events"):
            if sum(r[key] for r in rows.values()) != summary[key]:
                raise ValueError("Lead samples disagree with pooled population")
        for k in ("base", "new"):
            for key in ("hits", "alerts"):
                if sum(r[k][key] for r in rows.values()) != summary[k][key]:
                    raise ValueError("Lead alerts disagree with pooled population")
        panel[name] = rows
    panel["passes"] = [int(h) for h, r in panel["by_lead"].items() if r["gate"]["status"] == "pass"]
    return panel


def pool(by_issue):
    """Combine JSON results keyed by canonical UTC ISO strings without reopening labels."""
    if not by_issue:
        raise ValueError("Missing HIGH72 evaluation issues")
    first = next(iter(by_issue.values()))
    grouped = {k: [] for k in SEASONS}
    for key, row in by_issue.items():
        issue = datetime.fromisoformat(key)
        if (issue.utcoffset() != timedelta(0) or issue.isoformat() != key or row["issue"] != key
                or row["model_sha256"] != first["model_sha256"] or row["threshold"] != first["threshold"]):
            raise ValueError("Different issue, classifier or threshold")
        for season, months in SEASONS.items():
            if issue.month in months:
                grouped[season].append(row)
    return dict(**_panel(list(by_issue.values())), threshold=first["threshold"],
                model_sha256=first["model_sha256"], issues=sorted(by_issue),
                seasons={s: _panel(rows) for s, rows in grouped.items()}, scientific_acceptance=False)
