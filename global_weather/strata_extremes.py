"""Auxiliary STRATA72 objective on observed wind pairs, evaluated after H."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
import math

import torch
from torch.nn import functional as F

from .anomaly_extremes import THRESHOLD
from .joint_forecast_physics import G0
from .observations import utc
from .profile_physics import _collocation


@dataclass(frozen=True)
class WindPairs:
    size: int
    indices: torch.Tensor
    truth: torch.Tensor
    event: torch.Tensor
    high: torch.Tensor
    lead: torch.Tensor
    ranking: torch.Tensor

    def to(self, device):
        return WindPairs(self.size, *(x.to(device) for x in (
            self.indices, self.truth, self.event, self.high, self.lead, self.ranking)))


def _measured(row, units):
    if row['units'] != units or not math.isfinite(row['value']):
        raise ValueError('Expected a finite observation in '+units)
    return row['value']


def prepare_pairs(rows, issue, device='cpu'):
    """Index each segment once, relative to the original issue, before optimization.

    Use the verification bins (h-3,h] intersected with [3,72] hours. Keep the
    original measurement precision for class and altitude decisions. Never
    substitute pressure or predicted geopotential for an observed height.
    """
    t = utc(issue)
    groups = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        if r['variable'] in ('u', 'v', 'geopotential') and (key := _collocation(r)) is not None:
            groups[key][r['variable']].append(i)
    indices, truth, events, high, lead = [], [], [], [], []
    near = defaultdict(lambda: ([], []))
    step = timedelta(hours=3)
    for key, group in groups.items():
        if len(group['u']) != 1 or len(group['v']) != 1:
            continue
        u, v = group['u'][0], group['v'][0]
        if not all(rows[j].get('valid', True) for j in (u, v)):
            continue
        elapsed = key[2]-t
        if not timedelta(0) < elapsed <= 24*step:
            raise ValueError('Wind outside the forecast horizon')
        if elapsed < step:
            continue
        h = math.ceil(elapsed/step)-1
        wind = tuple(_measured(rows[j], 'm s-1') for j in (u, v))
        speed = math.hypot(*wind)
        height = group['geopotential']
        upper = False
        if len(height) == 1 and (z := rows[height[0]]).get('valid', True):
            upper = _measured(z, 'm2 s-2') / G0 > 25000
        if abs(speed-THRESHOLD) <= 5:
            near[h][int(speed >= THRESHOLD)].append(len(indices))
        indices.append((u, v))
        truth.append(wind)
        events.append(speed >= THRESHOLD)
        high.append(upper)
        lead.append(h)
    ranking = [(p, n) for quiet, strong in near.values() for p in strong for n in quiet]
    return WindPairs(len(rows), torch.tensor(indices, dtype=torch.long).reshape(-1, 2),
                     torch.tensor(truth, dtype=torch.float32).reshape(-1, 2),
                     torch.tensor(events, dtype=torch.bool), torch.tensor(high, dtype=torch.bool),
                     torch.tensor(lead, dtype=torch.long),
                     torch.tensor(ranking, dtype=torch.long).reshape(-1, 2)).to(device)


def _huber(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction='none')


def _mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1)


def strata_loss(predicted, valid, pairs):
    """Return a dimensionless scalar and [24,3] counts of pairs, events, upper pairs.

    Compute separate class means within each lead. Penalize the worst supported
    miss term in this segment as well. This is a surrogate for the recall guard,
    which still requires actual hit counts on independent forecasts. Differences
    in speed and V are in m/s. No dynamic indexing or host reads in the step.
    """
    if (predicted.shape != (pairs.size,) or not predicted.is_floating_point()
            or valid.shape != predicted.shape or valid.dtype != torch.bool
            or predicted.device != valid.device or predicted.device != pairs.indices.device):
        raise ValueError('Incompatible predictions, wind pairs or masks')
    keep = valid[pairs.indices].all(1)
    wind = torch.where(keep[:, None], predicted[pairs.indices], 0.)
    if wind.dtype in (torch.float16, torch.bfloat16):
        wind = wind.float()
    speed = torch.linalg.vector_norm(wind, dim=1)
    target = torch.linalg.vector_norm(pairs.truth, dim=1)
    lead = torch.arange(24, device=wind.device)[:, None]
    active = (lead == pairs.lead) & keep
    event = active & pairs.event
    quiet = active & ~pairs.event
    upper = active & pairs.high
    counts = torch.stack((active.sum(1), event.sum(1), upper.sum(1)), dim=1)

    # A margin shortened to the observation makes a perfect vector cost zero.
    # The vector term supplies a descent direction even at zero forecast speed.
    miss = _huber(F.relu(target.clamp_max(THRESHOLD+1)-speed)/10)
    miss = miss + .1*_huber((wind-pairs.truth)/10).mean(1)
    alarm = _huber(F.relu(speed-target.clamp_min(THRESHOLD-1))/5)
    pos = (event*miss).sum(1)/counts[:, 1].clamp_min(1)
    neg = (quiet*alarm).sum(1)/quiet.sum(1).clamp_min(1)
    v = (upper*_huber((wind[:, 1]-pairs.truth[:, 1])/5)).sum(1)/counts[:, 2].clamp_min(1)

    # Rank positive/negative pairs from the same lead, both within 5 m/s.
    p, n = pairs.ranking.unbind(1)
    margin = (target[p]-target[n]).clamp(0, 2)
    order = _huber(F.relu(margin-speed[p]+speed[n])/5)
    matched = (lead == pairs.lead[p]) & keep[p] & keep[n]
    rank = (matched*order).sum(1)/matched.sum(1).clamp_min(1)
    loss = (_mean(pos, counts[:, 1] > 0) + .25*pos.amax() + _mean(neg, quiet.any(1))
            + .25*_mean(rank, matched.any(1)) + .5*_mean(v, counts[:, 2] > 0))
    return loss, counts
