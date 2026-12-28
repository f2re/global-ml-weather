"""Train-only matched pressure on wind scores near a fixed boundary."""
import numpy as np
import torch
from torch.nn import functional as F

from .wind_factors import choose


def strata(score, observed, valid, lead, year, hours=range(3, 73, 3)):
    """Choose a within-lead recall boundary on the other training year, including ties."""
    if (score.ndim != 1 or any(x.shape != score.shape for x in (observed, valid, lead, year))
            or observed.dtype != bool or valid.dtype != bool or not np.isfinite(score).all()
            or not np.isin(year, [2023, 2024]).all() or not np.isin(lead, list(hours)).all()):
        raise ValueError("Invalid training support")
    groups, counts = [], {}
    for h in hours:
        rows = np.flatnonzero(valid & (lead == h))
        for current in (2023, 2024):
            reference = rows[(year[rows] != current) & observed[rows]]
            if not len(reference):
                raise ValueError("No other-year events")
            k = (65*len(reference)+99)//100
            boundary = np.partition(score[reference], -k)[-k]
            idx = rows[year[rows] == current]
            delta = score[idx].astype(float) - float(boundary)
            alarm = (delta >= 0) & (delta <= .6)
            hit = idx[alarm & observed[idx]]
            miss = idx[(delta < 0) & (delta >= -.6) & observed[idx]]
            false = idx[alarm & ~observed[idx]]
            if not min(len(hit), len(miss), len(false)):
                raise ValueError("Empty pair stratum")
            groups.append((hit, miss, false))
            counts[f"{h}/{current}"] = dict(cut_logit=float(boundary), positives=len(reference),
                                          hits=len(hit), misses=len(miss), false=len(false))
    return groups, counts


def sample(groups, rng, steps, *, only_hits=False):
    result = np.empty((steps, 2, len(groups), 16), np.int64)
    for i, (hit, miss, false) in enumerate(groups):
        result[:, 0, i, :8] = rng.choice(hit, (steps, 8))
        result[:, 0, i, 8:] = rng.choice(hit if only_hits else miss, (steps, 8))
        result[:, 1, i] = rng.choice(false, (steps, 16))
    return result.reshape(steps, 2, -1)


def pair_loss(scores):
    if scores.ndim != 2 or scores.shape[0] != 2 or not scores.shape[1]:
        raise ValueError("Expected matched logits")
    return F.softplus(scores[1]-scores[0]).mean()


def validation_rules(p, y, wg, leads, cutoff):
    rules, gains = {}, []
    passed = 0
    for h in range(3, 73, 3):
        subset = leads == h
        r = choose(p[subset], y[subset], wg[subset], .05 if h==72 else cutoff)
        n, m = r["alerts"], r["wg_alerts"]
        gain = r["hits"]*m - r["wg_hits"]*n
        passed += int(50*gain >= n*m)
        gains.append(gain/(n*m))
        rules[str(h)] = r
    brier = float(np.square(p.astype(float)-y).mean())
    return rules, dict(passed=passed, worst=min(gains), mean=float(np.mean(gains)),
                       best=max(gains), brier=brier)


def preference(record):
    return (record["passed"], record["worst"], record["mean"], -record["brier"], -record["epoch"])


def checked_step(model, loss):
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
    return model.active()
