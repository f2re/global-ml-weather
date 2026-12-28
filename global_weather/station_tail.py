"""Causal features, residual logits and per-lead decisions for WT-20261220."""
from datetime import timedelta

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .wind_warning import LEADS


def regional_weights(latlon):
    """Exclude self. Missing neighbours have no weight, including beyond 1200 km."""
    lat, lon = np.deg2rad(np.asarray(latlon, dtype=float)).T
    xyz = np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))
    distance = 6371 * np.arccos(np.clip(xyz @ xyz.T, -1, 1))
    w = np.where(distance <= 1200, np.exp(-distance/450), 0.)
    np.fill_diagonal(w, 0)
    return w


def hourly_context(data, start, stop, limits):
    """Train-only 2023/24 hourly means, speed spread, tail frequency and support."""
    times = [start + timedelta(hours=i) for i in range(1, stop)]
    year, month, hour = np.array([(t.year-2023, t.month-1, t.hour) for t in times]).T
    if year.min() != 0 or year.max() != 1:
        raise ValueError("Context must be fitted only on 2023-24")
    index = year, month, hour
    m = data.mask[1:stop, :, 2:4].all(-1) & np.isfinite(limits[month, :, 2])
    u, v = data.values[1:stop, :, 2:4].astype(float).transpose(2, 0, 1)
    speed = np.where(m, np.hypot(u, v), 0.)
    def aggregate(a):
        z = np.zeros((2, 12, 24, u.shape[1]))
        np.add.at(z, index, a)
        # Adjacent months, same UTC hour. No contributions across years.
        return z + .5 * (np.roll(z, 1, 1) + np.roll(z, -1, 1))
    count = aggregate(m)
    denominator = np.where(count > 0, count, 1.)
    mean = aggregate(speed)/denominator
    spread = np.sqrt(np.maximum(0., aggregate(speed**2)/denominator - mean**2))
    hit = aggregate(m & (speed > limits[month, :, 2]))
    return np.stack((mean, spread, (hit+1)/(count+20), np.log1p(count)), -1).astype(np.float32)


def context_for_hour(hourly, t):
    x = hourly[:, t.month-1, t.hour]
    if t.year in (2023, 2024):
        return x[2024-t.year]
    supported = x[..., 3:4] > 0
    count = supported.sum(0)
    return np.divide(np.where(supported, x, 0.).sum(0), count, out=np.zeros_like(x[0]), where=count > 0)


def extra(raw, mask, issue, climate, limits, hourly, weights):
    """Masked local peak versus sustained signal, pressure and surrounding weather."""
    values = np.where(mask, raw, 0.).astype(float)
    valid = mask[..., 2:4].all(-1)
    speed = np.hypot(values[..., 2], values[..., 3])
    n = valid.sum(0)
    peak = np.where(valid, speed, 0.).max(0)
    second = np.partition(np.where(valid, speed, 0.), -2, axis=0)[-2]
    mean = (speed * valid).sum(0)/np.maximum(n, 1)
    speed_scale = np.hypot(*climate.std[2:4])
    months = [(issue-timedelta(hours=i)).month-1 for i in range(11, -1, -1)]
    ref = climate.monthly[months]
    anomaly = np.where(mask, (values-ref)/climate.std, 0.)
    # Latest and previous six hours must both have observations for a change.
    parts = [np.where(n >= 2, peak-second, 0.)/speed_scale, n >= 2, second/speed_scale]
    neighbour = []
    for x, m in [(speed/speed_scale, valid)] + [(anomaly[..., i], mask[..., i]) for i in (0, 1, 4, 5)]:
        def block(a, b):
            count = m[a:b].sum(0)
            avg = np.where(m[a:b], x[a:b], 0.).sum(0)/np.maximum(count, 1)
            return avg, count > 0
        prev, left = block(0, 6)
        recent, right = block(6, 12)
        for signal, ok in ((recent, right), (recent-prev, left & right)):
            parts.extend([np.where(ok, signal, 0.), ok])
            den = weights @ ok.astype(float)
            val = (weights @ np.where(ok, signal, 0.))/np.maximum(den, 1e-8)
            neighbour.extend((val, np.log1p(den)))
    fixed = np.column_stack(parts + neighbour)
    times = [issue + timedelta(hours=h) for h in LEADS]
    use = np.stack([context_for_hour(hourly, t) for t in times])
    cut = limits[[t.month-1 for t in times]]
    slack = (np.nan_to_num(cut[..., 2])-use[..., 0])/np.maximum(use[..., 1], .5)
    last = np.take_along_axis(values[..., 0], (11-mask[::-1, :, 0].argmax(0))[None], axis=0)[0]
    t_ok = mask[..., 0].any(0) & np.isfinite(cut[..., :2]).all(-1)
    margin = np.where(t_ok[..., None], (last[None, :, None]-cut[..., :2])/climate.std[0], 0.)
    features = np.concatenate((np.broadcast_to(fixed, (*use.shape[:2], fixed.shape[-1])),
                               use, slack[..., None], ((mean-use[..., 0])/speed_scale)[..., None],
                               margin, t_ok[..., None]), axis=-1)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite context")
    return features.astype(np.float32)


class TailHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 4))
        with torch.no_grad():
            self.layers[-1].bias.copy_(torch.tensor([0., -3., -3., -2.]))

    def forward(self, x, offset):
        correction, cold, heat, excess = self.layers(x).unbind(-1)
        return torch.stack((offset+correction, cold, heat, F.softplus(excess)), -1)


def objective(pred, target, valid):
    """Event probabilities and unconditional positive speed excess in m/s."""
    ce = F.binary_cross_entropy_with_logits(pred[:, :3], target[:, :3], reduction="none")
    error = F.smooth_l1_loss(pred[:, 3:], target[:, 3:], reduction="none")
    parts = (torch.cat((ce, error), 1)*valid).sum(0)/valid.sum(0).clamp_min(1)
    return parts[0] + .2*(parts[1]+parts[2]) + .1*parts[3]


def choose(prob, truth, old, cutoff):
    """Keep ties intact. Select on validation only. Fallback never counts as a gain."""
    if (prob.ndim != 1 or prob.shape != truth.shape or old.shape != truth.shape or truth.dtype != bool
            or not truth.any() or truth.all() or not 0 <= cutoff <= 1
            or any(not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() for p in (old, prob))):
        raise ValueError("Invalid validation support")
    base = old.astype(float) >= cutoff
    if not base.any():
        raise ValueError("Undefined WG FAR")
    idx = np.argsort(-prob, kind="stable")
    hits = truth[idx].cumsum()
    pod, far = hits/truth.sum(), 1-hits/np.arange(1, len(idx)+1)
    recall = (truth & base).sum()/truth.sum()
    old_far = 1 - (truth & base).sum()/base.sum()
    last = np.r_[prob[idx][1:] != prob[idx][:-1], True]
    candidates = np.flatnonzero(last & (pod >= min(recall+.02, 1.)))
    best = candidates[np.lexsort((-pod[candidates], far[candidates]))[0]]
    return dict(raw_cut=float(prob[idx[best]]), wg_cut=float(cutoff),
                replace=bool(far[best] < old_far and pod[best] >= recall+.02),
                wg_far=float(old_far), wg_pod=float(recall), raw_far=float(far[best]), raw_pod=float(pod[best]),
                count=len(prob), observed=int(truth.sum()))
