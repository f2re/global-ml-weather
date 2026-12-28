"""WG-20261215 upper wind estimate from independent local vector persistence."""
from datetime import timedelta

import numpy as np

from .analysis.batched_profile_operator import _enu_basis
from .grid import unit_xyz
from .observations import utc


def correct(background, pressure, grid, issue, pairs):
    """Return updated V and number of affected cell-level pairs.

    Distance uses great-circle angle normalized by one mean mesh spacing.
    The nearest paired vector wins in horizontal and log-pressure distance.
    The newest observation wins ties. No contribution outside either radius.
    """
    levels = np.asarray(pressure, dtype=float)
    if (background.shape != (25, grid.n_cells, len(levels)) or not np.isfinite(background).all()
            or not np.isfinite(levels).all() or (levels <= 0).any()):
        raise ValueError("Invalid pressure or background")
    best = np.full(background.shape[1:], np.inf)
    age = np.full_like(best, np.inf)
    obs = np.zeros_like(best)
    mesh = np.sqrt(4*np.pi/grid.n_cells)
    xyz = grid.xyz
    north = _enu_basis(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])),
                       np.arctan2(xyz[:, 1], xyz[:, 0]))[:, 1]
    for col in pairs:
        u, v = col["u"], col["v"]
        keys = ("provider", "profile_id", "pressure_pa", "latitude", "longitude", "observed_at")
        if any(u.get(k) != v.get(k) for k in keys):
            raise ValueError("Mismatched vector")
        t = utc(u["observed_at"])
        if not issue - timedelta(hours=12) < t <= issue:
            raise ValueError("Wrong measurement time")
        for r in (u, v):
            if (not t <= utc(r["available_at"]) <= issue or r["units"] != "m s-1"
                    or not np.isfinite(r["value"])):
                raise ValueError("Late or invalid wind")
        lon, lat, p = u["longitude"], u["latitude"], u["pressure_pa"]
        if not (-90 <= lat <= 90 and -180 <= lon <= 180 and np.isfinite(p) and p > 0):
            raise ValueError("Invalid coordinates or pressure")
        dp = np.abs(np.log(levels/p)) / .3
        js = np.flatnonzero((dp <= 1) & (levels < 10000))
        if not len(js):
            continue
        point = unit_xyz(lat, lon)
        ids = np.asarray(grid.tree.query_ball_point(point, 2*np.sin(mesh/2)), dtype=int)
        d = np.arccos(np.clip(xyz[ids] @ point, -1, 1)) / mesh
        dist = d[:, None]**2 + dp[js]**2
        hr = (issue - t).total_seconds() / 3600.
        idx = np.ix_(ids, js)
        replace = (dist < best[idx]) | ((dist == best[idx]) & (hr < age[idx]))
        vector = np.array([u["value"], v["value"]]) @ _enu_basis(np.deg2rad(lat), np.deg2rad(lon))
        obs[idx] = np.where(replace, (north[ids] @ vector)[:, None], obs[idx])
        best[idx] = np.where(replace, dist, best[idx])
        age[idx] = np.where(replace, hr, age[idx])
    alpha = np.clip((10000 - levels)/5000, 0, 1)
    first = alpha * np.exp(-.5*best - age/36)
    result = background.copy()
    for i in range(len(result)):
        result[i] += first * np.exp(-3*i/36) * (obs - background[i])
    return result, int(np.count_nonzero(first))
