"""Bounded replacement of station U/V ingestion for a forecast initial state."""
import numpy as np

from .grid import EARTH_RADIUS_M, unit_xyz
from .profile_innovation import basis, transport


def update(grid, coords, pressure, above, delta, raw, mask, normal, supported):
    """Spread the latest co-timed measured wind departure in m/s at measured ps.

    One pre-rollout observation update. Gain <=0.4, temporal e-folding 6h.
    Horizontal sigma 250 km, log-pressure sigma 0.06. No update below the
    station or through terrain. Surface departure is a boundary-layer proxy.
    """
    if (raw.shape != (12, len(coords), 6) or mask.shape != raw.shape or mask.dtype != bool
            or delta.shape != (grid.n_cells, len(pressure), 5) or above.shape != delta.shape[:2]
            or normal.shape != raw.shape or supported.shape != raw.shape):
        raise ValueError('Incompatible wind analysis shapes')
    if not np.isfinite(raw[mask]).all() or not np.isfinite(normal[supported]).all():
        raise ValueError('Nonfinite observation or prior')
    available = mask[..., 2:5].all(-1) & supported[..., 2:4].all(-1)
    num = np.zeros_like(delta[..., 2:4], dtype=float)
    den = np.zeros(above.shape)
    peak = np.zeros_like(den)
    east_north = basis(grid.xyz, np.arctan2(grid.xyz[:, 1], grid.xyz[:, 0]))
    for j in np.flatnonzero(available.any(0)):
        k = np.flatnonzero(available[:, j])[-1]
        ps = raw[k,j,4]
        if not 10000 <= ps <= 120000:
            raise ValueError('Unqualified pressure')
        lat, lon = coords[j]
        pos = unit_xyz(lat, lon)
        vec = (raw[k,j,2:4]-normal[k,j,2:4]) @ basis(pos, np.deg2rad(lon))
        cells = np.asarray(grid.tree.query_ball_point(pos, 2*np.sin(375000/EARTH_RADIUS_M)), int)
        dest = grid.xyz[cells]
        km = EARTH_RADIUS_M*np.arccos(np.clip(dest@pos, -1., 1.))/1000
        z = np.log(ps/pressure)/.06
        w = np.exp(-.5*((km[:,None]/250)**2+z**2)-(11-k)/6)
        w *= above[cells] & (z >= 0) & (z <= 3)
        uv = np.einsum('ijk,ik->ij', east_north[cells], transport(vec,pos,dest))
        num[cells] += w[...,None]*uv[:,None]
        den[cells] += w
        peak[cells] = np.maximum(peak[cells], w)
    result = delta.copy()
    result[...,2:4] += .4*peak[...,None]*(num/den.clip(min=1e-12)[...,None]-delta[...,2:4])
    return result, dict(stations=int(available.any(0).sum()), affected=int((den>0).sum()),
                        max_gain=float(.4*peak.max()))
