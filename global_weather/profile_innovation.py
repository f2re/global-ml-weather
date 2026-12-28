"""Causal local analysis of measured anomalies on the seasonal reference grid."""
from datetime import timedelta

import numpy as np

from .analysis.batched_profile_operator import predict_profiles_batched
from .grid import EARTH_RADIUS_M, unit_xyz
from .joint_monthly_verification import _climate_frame
from .observations import utc
from .vertical import PROFILE_VARIABLES

HOUR = timedelta(hours=1)


def latest_inputs(rows, issue):
    latest, seen = {}, set()
    for row in rows:
        obs = utc(row['observed_at'])
        if not (issue-12*HOUR < obs <= utc(row['available_at']) <= issue):
            raise ValueError("Report outside the causal window")
        identity = row['observation_id']
        if identity in seen or not np.isfinite(row['value']) or row.get('valid', True) is not True:
            raise ValueError("Invalid or repeated input")
        seen.add(identity)
        key = tuple(row[k] for k in ('latitude', 'longitude', 'pressure_pa', 'variable'))
        if key not in latest or obs > utc(latest[key]['observed_at']):
            latest[key] = row
    return list(latest.values())


def basis(xyz, lon):
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), -1)
    return np.stack((east, np.cross(xyz, east)), axis=-2)


def transport(direction, source, destination):
    """Parallel transport a tangent vector along the shortest great circle."""
    return direction - ((destination @ direction)/(1 + destination @ source))[:, None]*(destination+source)


def analyse(model, issue, pressure, rows):
    """Spread only supported innovations. Each sampled wind component has its own orientation."""
    rows = latest_inputs(rows, issue)
    grid = model.grid
    num = np.zeros((grid.n_cells, len(pressure), 5))
    den, peak = np.zeros_like(num), np.zeros_like(num)
    background = [_climate_frame(model, issue+i*HOUR) for i in range(-12, 1)]
    normal, valid = predict_profiles_batched(background, grid, pressure, rows)
    native = basis(grid.xyz, np.arctan2(grid.xyz[:, 1], grid.xyz[:, 0]))
    times = np.where(pressure[:, None] < 10000, [72, 18, 48, 48, 72], [36, 18, 18, 18, 42])
    counts = [0]*5
    for row, ref, good in zip(rows, normal.numpy(), valid.numpy(), strict=True):
        if not good:
            continue
        j = PROFILE_VARIABLES.index(row['variable'])
        counts[j] += 1
        p = row['pressure_pa']
        radius, width = (850000., .20) if p < 10000 else (500000., .13)
        loc = unit_xyz(row['latitude'], row['longitude'])
        cells = np.asarray(grid.tree.query_ball_point(loc, 2*np.sin(1.5*radius/EARTH_RADIUS_M)), dtype=int)
        xyz = grid.xyz[cells]
        distance = EARTH_RADIUS_M*np.arccos(np.clip(xyz @ loc, -1., 1.))
        z = np.log(pressure/p)/width
        levels = np.where(abs(z) <= 3)[0]
        weights = np.exp(-.5*((distance[:, None]/radius)**2 + z[levels]**2))
        age = (issue-utc(row['observed_at']))/HOUR
        raw = row['value']
        if j == 1 and (raw < 0 or ref < 0):
            raise ValueError("Negative humidity")
        diff = np.log((raw+.0001)/(ref+.0001)) if j == 1 else raw-ref
        delta = diff * weights * np.exp(-age/times[levels, j])
        if j in (2, 3):
            src = basis(loc, np.deg2rad(row['longitude']))[j-2]
            proj = np.einsum('ijk,ik->ij', native[cells], transport(src, loc, xyz))
            for axis in (0, 1):
                num[cells[:, None], levels, axis+2] += delta * proj[:, axis, None]
        else:
            num[cells[:, None], levels, j] += delta
        den[cells[:, None], levels, j] += weights
        peak[cells[:, None], levels, j] = np.maximum(peak[cells[:, None], levels, j], weights)
    # Shared weight bounds the gain even for unpaired components.
    den[..., 2:4] = den[..., 2:4].max(-1, keepdims=True)
    peak[..., 2:4] = peak[..., 2:4].max(-1, keepdims=True)
    adjustment = .8 * num * peak / np.maximum(den, peak).clip(min=.5)
    return adjustment, times, counts


def readout(model, issue, pressure, rows, raw):
    """Use the direct model outside NOAA support. Never invent a missing observation."""
    increment, tau, counts = analyse(model, issue, pressure, rows)
    result = raw.copy()
    for i, frame in enumerate(result):
        climate, support = model.climatology.sample(issue+i*3*HOUR)
        correction = increment*np.exp(-3*i/tau)
        estimate = climate + correction
        estimate[..., 1] = np.maximum(0., (climate[..., 1]+.0001)*np.exp(correction[..., 1])-.0001)
        frame[..., :5] = np.where(support, estimate, frame[..., :5])
    if (not np.isfinite(result[..., :5]).all() or (result[..., 0] <= 0).any()
            or (result[..., 1] < 0).any() or (result[..., 1] >= 1).any()):
        raise FloatingPointError("Out-of-domain anomaly estimate")
    return result, counts
