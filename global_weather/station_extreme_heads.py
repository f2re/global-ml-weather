"""Station-local corrections and event logits for frozen joint forecasts."""
from __future__ import annotations

from calendar import isleap
from datetime import datetime, timedelta
import math

import numpy as np
import torch
from torch import nn

from .observations import utc


EVENTS = ("cold", "heat", "wind")
LEADS = tuple(range(3, 73, 3))


def _history(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-channel latest departure, age, availability, trend and fixed lags."""
    count = mask.sum(axis=0)
    age = mask[::-1].argmax(axis=0)
    last = np.take_along_axis(z, (11 - age)[None], axis=0)[0]

    # Least-squares anomaly change per three hours on actual observed bins.
    hours = np.arange(-11, 1)[:, None, None]
    centre = (hours * mask).sum(axis=0) / np.maximum(count, 1)
    dt = (hours - centre) * mask
    trend = np.divide(3 * (dt * z).sum(axis=0), (dt * dt).sum(axis=0),
                      out=np.zeros_like(centre), where=count > 1)
    blocks = [last, age / 11, count > 0, trend, count > 1, count / 12]
    for lag in (3, 6, 9):
        blocks.extend((z[11 - lag], mask[11 - lag]))
    return np.concatenate(blocks, axis=-1)


def _speed_departure(values, reference, scales):
    """Use the magnitude of the monthly mean vector as a vector reference."""
    speed = np.hypot(values[..., 2], values[..., 3])
    centre = np.hypot(reference[..., 2], reference[..., 3])
    return (speed - centre) / np.hypot(scales[2], scales[3])


def features(raw: np.ndarray, mask: np.ndarray, base: np.ndarray, latlon: np.ndarray,
             monthly: np.ndarray, scales: np.ndarray, issue: datetime) -> np.ndarray:
    """Build [24, stations, features] using only issue-time data and calendar.

    The caller admits hourly bins ending at issue-11 through issue by receipt
    time. The six native channels are T, Td, U, V, station pressure and MSLP.
    Base contains the frozen forecast at +3 through +72 h without lead zero.
    """
    issue = utc(issue)
    if issue.minute or issue.second or issue.microsecond:
        raise ValueError("Station history must end on an integer UTC hour.")
    raw, mask, base, latlon, monthly, scales = map(np.asarray, (raw, mask, base, latlon, monthly, scales))
    if (raw.ndim != 3 or raw.shape != (12, raw.shape[1], 6) or not raw.shape[1]
            or mask.dtype != bool or mask.shape != raw.shape or monthly.shape != raw.shape
            or base.shape != (len(LEADS), *raw.shape[1:]) or latlon.shape != (raw.shape[1], 2)
            or scales.shape != (6,)):
        raise ValueError("Incompatible history, mask, forecast, geometry or station norms.")
    if (not all(np.isfinite(a).all() for a in (raw[mask], base, latlon, monthly, scales))
            or (scales <= 0).any() or (np.abs(latlon) > [90, 180]).any()):
        raise ValueError("Invalid station measurements, forecast, coordinates or scales.")

    times = [issue + timedelta(hours=lead) for lead in LEADS]
    reference = monthly[[(issue - timedelta(hours=h)).month - 1 for h in range(11, -1, -1)]]
    future = monthly[[ts.month - 1 for ts in times]]
    clean = np.where(mask, raw, 0.)
    z = np.where(mask, (clean - reference) / scales, 0.)
    history = _history(z, mask)
    # Never form a speed from U and V observed in different hours.
    paired = mask[..., 2] & mask[..., 3]
    speed = np.where(paired, _speed_departure(clean, reference, scales), 0.)
    latest = np.take_along_axis(speed, (11 - paired[::-1].argmax(axis=0))[None], axis=0)[0]
    peak = np.where(paired, speed, -np.inf).max(axis=0)
    available = paired.any(axis=0)

    latitude, longitude = np.deg2rad(latlon.astype(np.float64)).T
    local_issue = longitude + issue.hour * math.tau / 24
    static = np.column_stack((history, latest, np.where(available, peak, 0.), available,
                              np.sin(latitude), np.cos(latitude), np.sin(local_issue), np.cos(local_issue)))
    lead = np.asarray(LEADS)[:, None]
    local_valid = local_issue + lead * math.tau / 24
    season = np.array([(ts.timetuple().tm_yday - 1 + ts.hour / 24) / (365 + isleap(ts.year))
                       for ts in times])[:, None] * math.tau
    time_features = np.stack(np.broadcast_arrays(lead / 72, np.sin(local_valid), np.cos(local_valid),
                                                 np.sin(season), np.cos(season)), axis=-1)
    result = np.concatenate((np.broadcast_to(static, (len(LEADS), *static.shape)),
                             (base - future) / scales, _speed_departure(base, future, scales)[..., None],
                             time_features), axis=-1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite station features.")
    return result


class StationHeads(nn.Module):
    """Predict anomaly increments and three separate, unthresholded logits."""

    def __init__(self, n_features: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_features, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.correction = nn.Linear(32, 4)
        self.events = nn.Linear(32, len(EVENTS))
        # Start near the base forecast and nominal 5% tail probability, while
        # preserving a gradient to the encoder on the first optimisation step.
        nn.init.normal_(self.correction.weight, std=0.01)
        nn.init.zeros_(self.correction.bias)
        nn.init.normal_(self.events.weight, std=0.01)
        nn.init.constant_(self.events.bias, math.log(0.05 / 0.95))

    def forward(self, x: torch.Tensor, base: torch.Tensor,
                scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if base.shape != (*x.shape[:-1], 6) or scales.shape != (6,):
            raise ValueError("Misaligned station features, baseline or anomaly scales.")
        encoded = self.encoder(x)
        physical = base[..., :4] + self.correction(encoded) * scales[:4]
        t, td, u, v = physical.unbind(-1)
        floor = torch.finfo(physical.dtype).tiny
        t = t.clamp_min(floor)
        td = torch.minimum(t, td.clamp_min(floor))
        corrected = torch.cat((torch.stack((t, td, u, v), dim=-1), base[..., 4:]), dim=-1)
        return corrected, self.events(encoded)
