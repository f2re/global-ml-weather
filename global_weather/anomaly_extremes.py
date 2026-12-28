"""Auxiliary training loss for observed IGRA wind vectors in m/s."""
from collections import defaultdict
import math

import torch
from torch.nn import functional as F

from .profile_physics import _collocation

THRESHOLD = 30.0
MARGIN = 1.0
ERROR_SCALE = 10.0


def extreme_loss(predicted, valid, rows):
    """Return a dimensionless loss, supported pair count and observed event count.

    Pair *before* masking so a duplicate cannot become unique when unsupported.
    Use only admitted measurements, never invent a missing wind component.
    Each present class contributes its mean, independent of class imbalance.
    The one-sided Huber penalties target a 1 m/s margin around 30 m/s,
    shortened when the observation lies closer. The event vector term also
    supplies a direction of descent at zero predicted speed.
    """
    if (predicted.shape != (len(rows),) or valid.shape != predicted.shape
            or valid.dtype != torch.bool or not predicted.is_floating_point()
            or predicted.device != valid.device):
        raise ValueError("Expected aligned floating predictions and boolean support")
    groups = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        if row['variable'] in ('u', 'v') and (key := _collocation(row)) is not None:
            groups[key][row['variable']].append(i)

    support = valid.tolist()
    indices, values, speeds = [], [], []
    for group in groups.values():
        if len(group['u']) != 1 or len(group['v']) != 1:
            continue
        u, v = group['u'][0], group['v'][0]
        if not (support[u] and support[v] and rows[u].get('valid', True) and rows[v].get('valid', True)):
            continue
        if any(rows[i]['units'] != 'm s-1' for i in (u, v)):
            raise ValueError("Wind targets must be in m s-1")
        uv = (rows[u]['value'], rows[v]['value'])
        speed = math.hypot(*uv)
        if not math.isfinite(speed):
            raise ValueError("Nonfinite admitted wind target")
        indices.append((u, v))
        values.append(uv)
        speeds.append(speed)

    if not indices:
        # Retain a gradient path without evaluating masked NaNs, even at zero weight.
        return predicted[:0].sum(), 0, 0
    wind = predicted[torch.as_tensor(indices, device=predicted.device)]
    if not torch.isfinite(wind).all():
        raise FloatingPointError("Nonfinite supported wind prediction")
    if wind.dtype in (torch.float16, torch.bfloat16):
        wind = wind.float()
    speed = torch.linalg.vector_norm(wind, dim=-1)
    observed = wind.new_tensor(speeds)
    # Classify before conversion to model precision, as in verification.
    labels = [s >= THRESHOLD for s in speeds]
    event = torch.as_tensor(labels, device=predicted.device)
    count = sum(labels)
    miss = F.relu(observed.clamp_max(THRESHOLD + MARGIN) - speed)
    alarm = F.relu(speed - observed.clamp_min(THRESHOLD - MARGIN))
    distance = torch.where(event, miss, alarm) / ERROR_SCALE
    penalty = F.smooth_l1_loss(distance, torch.zeros_like(distance), reduction='none')
    vector = F.smooth_l1_loss(wind / ERROR_SCALE, wind.new_tensor(values) / ERROR_SCALE,
                              reduction='none').mean(dim=-1)
    positive = ((penalty + 0.25 * vector) * event).sum() / max(count, 1)
    negative = (penalty * ~event).sum() / max(len(indices) - count, 1)
    return positive + negative, len(indices), count
