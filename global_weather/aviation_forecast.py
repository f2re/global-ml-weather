"""Observation-only AV20 companion decoder for airport products.

Array order for y and forecasts: issue/station, lead, channel. Weather-code
probabilities are *conditional on known reports*. An absent report is unknown.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CONTINUOUS = ("cloud_base_m", "ceiling_m", "visibility_m", "precipitation_1h_mm",
              "precipitation_3h_mm", "precipitation_6h_mm", "cloud_cover_okta", "gust_ms")
EVENTS = ("visibility_lt_1000m", "ceiling_lt_300m", "wet_1h")
VARIANTS = ("six", "aviation", "joint")
LEADS = np.array([1, 2, 3, 4, 5, 6, *range(9, 73, 3)])


def expand(y, mask):
    """Derived binary labels use the same measured sample as their parent."""
    extra = np.stack([y[..., 2] < 1000, y[..., 1] < 300, y[..., 3] > 0], axis=-1)
    return np.concatenate([y, extra], -1), np.concatenate([mask, mask[..., [2, 1, 3]]], -1)


def accumulation_mask(ready, indices, leads):
    # Source times include the declared 1 h delivery delay. At :56 a nominal
    # 1 h report for lead +1 starts before issue, so it cannot be a target.
    duration = np.array([1, 3, 6])
    return ((leads[:, None, None] > duration)
            | ((leads[:, None, None] == duration)
               & (ready[..., 3:6] >= (indices[:, None, None]+1)*3600)))


def fit_norm(values, valid, month, train):
    """Fit masked station-month means and within-group scales on train hours once."""
    if (values.shape != valid.shape or valid.dtype != bool or train.dtype != bool
            or train.shape != month.shape or month.shape != values.shape[:1]):
        raise ValueError("Invalid station axes")
    shape = (12, *values.shape[1:])
    mean = np.zeros(shape, np.float32)
    count = np.zeros(shape, np.int32)
    ss = np.zeros(values.shape[-1], float)
    for m in range(12):
        rows = train & (month == m)
        v, ok = values[rows], valid[rows]
        if not np.isfinite(v[ok]).all():
            raise ValueError("Nonfinite training data")
        count[m] = ok.sum(0)
        mean[m] = np.where(ok, v, 0).sum(0, dtype=float) / count[m].clip(1)
        ss += np.square(np.where(ok, v-mean[m], 0.), dtype=float).sum((0, 1))
    std = np.sqrt(ss / count.sum((0, 1)).clip(1)).astype(np.float32)
    return mean, std, count


def history(values, mask, ready, month, h, norm, durations=None):
    """Use only 12 complete hourly positions and reports received by issue."""
    if not 11 <= h < len(values):
        raise ValueError("Bad history")
    ids = slice(h-11, h+1)
    mu, std, count = norm
    m = month[ids]
    keep = mask[ids] & (ready[ids] <= 3600*h) & (count[m] > 0)
    if durations is not None:
        d = np.array(durations)
        keep &= (d == 0) | (ready[ids] >= (h-12+1+d)*3600)
    x = np.where(keep, (values[ids]-mu[m])/np.where(std > 0, std, 1), 0.)
    last = 11 - keep[::-1].argmax(0)
    prior = np.take_along_axis(values[ids], last[None], axis=0)[0]
    prior = np.where(keep.any(0), prior, np.nan)
    return np.concatenate([np.arcsinh(x), keep], -1).transpose(1, 0, 2), prior


def lead_support(y, mask):
    """Require both weather classes at the actual lead, not just somewhere in train."""
    support = mask.any((0, 2))
    for v in (0, 1):
        support[:, 8:] &= (mask[..., 8:] & (y[..., 8:] == v)).any((0, 2))
    return support


class AirportDecoder(nn.Module):
    """Shared temporal encoder, independent lead outputs and masked IGRA context."""
    def __init__(self, surface_width, profile_width, channels):
        super().__init__()
        self.encoder = nn.GRU(surface_width, 64, batch_first=True)
        self.decoder = nn.Sequential(nn.Linear(64+profile_width+5, 128), nn.SiLU(),
                                     nn.Linear(128, len(LEADS)*channels))

    def forward(self, surface, context):
        _, state = self.encoder(surface)
        raw = self.decoder(torch.cat([state[0], context], -1))
        return raw.view(len(surface), len(LEADS), -1)


def physical(out, norm, std):
    """Add anomalies to train station-month normals. Events use log-odds offsets."""
    k = len(CONTINUOUS)
    level = (norm[..., :k] + std[:k]*out[..., :k]).clamp_min(0)
    level = torch.cat([level[..., :6], level[..., 6:7].clamp_max(8), level[..., 7:]], -1)
    p = (torch.logit(norm[..., k:], eps=.001)+out[..., k:]).sigmoid()
    return torch.cat([level, p], -1)


def loss(out, target, keep, norm, std):
    k = len(CONTINUOUS)
    z = (target[..., :k]-norm[..., :k])/std[:k].clamp_min(1e-8)
    mse = (out[..., :k]-z).square()
    bce = F.binary_cross_entropy_with_logits(
        torch.logit(norm[..., k:], eps=.001)+out[..., k:], target[..., k:], reduction="none")
    per = torch.cat([mse, bce], -1)
    n = keep.sum((0, 1))
    return (per.masked_fill(~keep, 0).sum((0, 1))/n.clamp_min(1)).sum() / (n > 0).sum().clamp_min(1)
