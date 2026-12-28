"""Matched wind, cold and heat classifiers with optional conditional intensity."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .wind_factor_profiles import FEATURES
from .wind_factor_transport import Transport

CODES = ("000", "100", "010", "001", "110", "101", "011", "111")
QUANTILES = (.5, .9, .95)
ENDS = tuple(i for i, k in enumerate(FEATURES) if k.endswith("_mask"))


def profiles(x, norm=None):
    """Fit each scalar on observed training support only. Preserve flags and structural zeros."""
    if not np.isfinite(x).all():
        raise ValueError("Invalid profile")
    z = x.copy()
    result = {}
    start = 0
    for end in ENDS:
        ok = x[:, end].astype(bool)
        key = FEATURES[end]
        v = x[ok, start:end]
        if norm is None:
            if not len(v):
                raise ValueError("Missing train support")
            result[key] = np.stack([v.mean(0), v.std(0).clip(.01)])
        else:
            result[key] = norm[key]
        center, scale = result[key]
        z[:, start:end] = 0
        z[ok, start:end] = np.arcsinh((v-center)/scale)
        start = end+1
    return z, result


class Factors(nn.Module):
    def __init__(self, width, code):
        super().__init__()
        if code not in CODES:
            raise ValueError("Unknown factorial cell")
        self.code = code
        self.width = width
        self.body = nn.Sequential(nn.Linear(width+len(FEATURES)+8, 64), nn.SiLU(),
                                  nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 15))
        # Allocate the same tensors before drawing transport weights in every cell.
        # Remove unused quantiles without drawing a second set of biases.
        if code[0]=="0":
            last = self.body[-1]
            last.weight = nn.Parameter(last.weight[:6].detach().clone())
            last.bias = nn.Parameter(last.bias[:6].detach().clone())
            last.out_features = 6
        self.transport = Transport() if code[2]=="1" else None

    def forward(self, x, b, c, offset):
        msg = self.transport(c) if self.transport is not None else x.new_zeros((len(x), 8))
        z = self.body(torch.cat([x, b if self.code[1]=="1" else torch.zeros_like(b), msg], 1))
        logits = torch.cat([z[:, :1]+offset[:, None], z[:, 1:3]], 1)
        mag = F.softplus(z[:, 3:6])
        if self.code[0]=="0":
            return logits, mag, None
        quantiles = F.softplus(z[:, 6:].reshape(-1, 3, 3)).cumsum(-1)
        return logits, mag, quantiles

    def active(self):
        grad = self.body[0].weight.grad.abs()
        flags = [grad[:, :self.width].sum()>0, *(self.body[-1].weight.grad.abs().sum(1)>0).unbind()]
        if self.code[1]=="1":
            flags.append(grad[:, self.width:-8].sum()>0)
        if self.transport is not None:
            flags.extend([grad[:, -8:].sum()>0, *(p.grad.abs().sum()>0 for p in self.transport.parameters())])
        return torch.stack(flags)


def objective(out, y, mask):
    logits, mag, quantiles = out
    truth, amount = y[:, :3], y[:, 3:]
    weights = logits.new_tensor([1., .2, .2])
    loss = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    base = (loss*mask).sum(0)/mask.sum(0).clamp_min(1)
    if quantiles is None:
        reg = F.smooth_l1_loss(mag, amount, reduction="none")
        keep = mask
    else:
        keep = mask & (truth > 0)
        diff = amount[..., None]-quantiles
        q = logits.new_tensor(QUANTILES)
        pinball = torch.maximum(q*diff, (q-1)*diff)
        reg = (mag-amount).square() + pinball.mean(-1)
    return ((base + .01*(reg*keep).sum(0)/keep.sum(0).clamp_min(1))*weights).sum()


def choose(p, truth, wg, cut):
    """Validation only. Keep tied probabilities together and require at least WG hits."""
    if (p.ndim != 1 or truth.shape != p.shape or wg.shape != p.shape or truth.dtype != bool
            or not truth.any() or not 0 <= cut <= 1
            or any(not np.isfinite(v).all() or (v<0).any() or (v>1).any() for v in (p, wg))):
        raise ValueError("Bad validation pairs")
    old = wg.astype(float) >= cut
    if not old.any():
        raise ValueError("Undefined FAR")
    minimum = int(truth[old].sum())
    order = np.argsort(-p, kind="stable")
    hits = truth[order].cumsum()
    last = np.r_[np.diff(p[order]) != 0, True]
    candidates = np.flatnonzero(last & (hits >= minimum))
    precision = hits[candidates]/(candidates+1)
    best = candidates[np.lexsort((-hits[candidates], -precision))[0]]
    return dict(cut=float(p[order[best]]), wg_cut=float(cut), events=int(truth.sum()),
                wg_hits=minimum, wg_alerts=int(old.sum()), hits=int(hits[best]), alerts=int(best+1))
