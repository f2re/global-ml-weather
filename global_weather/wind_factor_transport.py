"""WF-20261220. Learn a directional context from the 12 hours available at issue.

This is a constant-velocity prior on messages between surface stations. It
neither updates the atmospheric state nor implies a conserved physical flux.
"""
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from .station_climatology import StationClimatology
from .wind_warning import LEADS

K = 4
WIDTH = 16
_RADIUS_KM = 1200.


@lru_cache(maxsize=2)
def _geometry(coordinates: bytes):
    """Rows are targets, columns are sources. Project onto each source's tangent plane."""
    lat, lon = np.deg2rad(np.frombuffer(coordinates, dtype=np.float64).reshape(-1, 2)).T
    east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lat)))
    xyz = np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))
    north = np.cross(xyz, east)
    e, n = xyz @ east.T, xyz @ north.T
    sine = np.hypot(e, n)
    km = 6371. * np.arctan2(sine, xyz @ xyz.T)
    # No self or co-located sources. The bearing there is undefined.
    allowed = (km >= .001) & (km <= _RADIUS_KM)
    divisor = np.where(allowed, sine, 1.)
    order = np.argsort(np.where(allowed, km, np.inf), axis=1, kind="stable")
    return km, e/divisor, n/divisor, allowed, order


def _change(signal, valid):
    """Difference of six-hour means, available only with support in both halves."""
    use = valid.reshape(2, 6, -1)
    count = use.sum(1)
    mean = np.where(use, signal.reshape(use.shape), 0.).sum(1)/np.maximum(count, 1)
    ok = (count > 0).all(0)
    return np.where(ok, mean[1]-mean[0], 0.), ok


def features(raw: np.ndarray, mask: np.ndarray, latlon: np.ndarray, issue: datetime,
             climate: StationClimatology) -> np.ndarray:
    """Dimensionless [lead, target, neighbour, channel] context, with no target data.

    Channels: support, prior, distance, age, along/cross miss, along/cross wind,
    speed, paired coverage, change in speed and flag, temperature anomaly and
    flag at wind time, change in station pressure and flag. Caller masks late
    reports before entry. Missing edges and unavailable signals are zero.
    """
    coords = np.asarray(latlon, dtype=np.float64)
    size = len(coords)
    if (not size or coords.shape != (size, 2) or not np.isfinite(coords).all()
            or (np.abs(coords[:, 0]) > 90).any() or raw.shape != (12, size, 6)
            or mask.shape != raw.shape or mask.dtype != bool or climate.monthly.shape != raw.shape):
        raise ValueError("Invalid station history, mask, coordinates or climatology")
    values = np.where(mask, raw, 0.).astype(float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite observed station history")
    paired = mask[..., 2:4].all(-1)
    age = paired[::-1].argmax(0)
    row = np.arange(size)
    last = 11-age, row
    km, east, north, allowed, order = _geometry(coords.tobytes())
    # Filter before truncating so a missing near station cannot hide a valid one.
    available = allowed & paired.any(0)[None, :]
    ranked = available[row[:, None], order]
    rank = np.argsort(~ranked, axis=1, kind="stable")[:, :K]
    src = order[row[:, None], rank]
    edge = row[:, None], src
    ok = available[edge]
    d, e, n = km[edge], east[edge], north[edge]
    u, v = values[last][:, 2:4].T
    along = u[src]*e + v[src]*n
    cross = v[src]*e - u[src]*n  # positive to the left of the source-target bearing
    hours = np.asarray(LEADS)[:, None, None] + age[src]
    spread = 350. + 10.*hours  # prescribed uncertainty radius in km
    along_miss = (d - 3.6*along*hours)/spread
    cross_miss = -3.6*cross*hours/spread
    prior = np.exp(-d/_RADIUS_KM - age[src]/12 - .5*(along_miss**2 + cross_miss**2))

    scale = np.hypot(*climate.std[2:4])
    speed = np.hypot(values[..., 2], values[..., 3])/scale
    ds, ds_ok = _change(speed, paired)
    dp, dp_ok = _change(values[..., 4]/climate.std[4], mask[..., 4])
    months = np.array([(issue-timedelta(hours=h)).month-1 for h in range(12)])
    reference = months[age], row, 0
    t_ok = mask[last][:, 0]
    if climate.monthly_counts is not None:
        t_ok &= climate.monthly_counts[reference] > 0
    temp = (values[last][:, 0]-climate.monthly[reference])/climate.std[0]
    out = np.zeros((len(LEADS), size, K, WIDTH), dtype=np.float32)
    static = np.column_stack((speed[last], paired.mean(0), ds, ds_ok, np.where(t_ok, temp, 0.),
                              t_ok, dp, dp_ok))
    view = out[:, :, :src.shape[1]]
    view[..., 0] = ok
    view[..., 1] = prior
    view[..., 2] = d/_RADIUS_KM
    view[..., 3] = age[src]/12
    view[..., 4] = np.arcsinh(along_miss)
    view[..., 5] = np.arcsinh(cross_miss)
    view[..., 6] = along/scale
    view[..., 7] = cross/scale
    view[..., 8:] = static[src]
    view *= ok[..., None]
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite transport features")
    return out


class Transport(nn.Module):
    """Learn one gate and eight message components per source, with a null edge of weight one."""

    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(WIDTH-1, 16), nn.SiLU(), nn.Linear(16, 9))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (K, WIDTH):
            raise ValueError("Expected [batch, K, WIDTH] transport input")
        x = x.to(dtype=self.message[0].weight.dtype)
        prediction = self.message(x[..., 1:])
        weight = x[..., :1]*x[..., 1:2]*torch.sigmoid(prediction[..., 8:])
        return (weight*prediction[..., :8]).sum(1)/(1. + weight.sum(1))
