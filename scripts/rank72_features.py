"""RANK72 diagnostic predictors at requested locations. No observations or labels.

The inputs must be the *issued* local east/north winds and thermodynamics,
including t0, with unsupported/below-ground channels masked by NaN. Differences
are formed at nodes before interpolation. They do not drive the dynamics.

All scales below are fixed engineering scales, not estimated standard deviations.
Positive vertical changes mean increasing upwards. du_dz, dv_dz, ds_dz and
shear are layer gradients divided by 10 (m/s)/km. n2 is squared buoyancy
frequency in units of 1e-4 s^-2. ri is dimensionless bulk Richardson number
clipped to [-4,4] and divided by four. peak is local speed excess over the
line connecting the two adjacent speeds in height. jet_gap is speed minus
the maximum over the complete 400..100 hPa layer. Both use 10 m/s units.
du0, dv0 and ds0 are changes since t0 at fixed pressure in 10 m/s units.
Each *_ok indicator is 1 for available diagnostics. A masked 0 carries no
physical value. No extrapolation through missing levels or time brackets.
"""
import numpy as np

from global_weather.analysis.batched_profile_operator import _enu_basis
from global_weather.grid import unit_xyz
from global_weather.joint_forecast_physics import CP_DRY, G0
from global_weather.profile_physics import EPSILON, RD
from global_weather.vertical import PRESSURE_HPA

NAMES = ('du_dz', 'dv_dz', 'ds_dz', 'shear', 'n2', 'ri', 'peak', 'jet_gap', 'du0', 'dv0', 'ds0',
         'shear_ok', 'stability_ok', 'ri_ok', 'peak_ok', 'jet_ok', 'change_ok')
_P = 100. * np.asarray(PRESSURE_HPA)
_JET = slice(PRESSURE_HPA.index(400), PRESSURE_HPA.index(100)+1)
_CHUNK = 8192


def _geometry(grid, query):
    """Vectorized GRID72 stencils and the ENU projections of the profile operator."""
    lat, lon, pa, lead = query.T
    # One physical meridian. Opposite signs of roundoff in sin(±pi) can
    # select different third neighbours in a distance tie on the sphere.
    # Use the same representation for the search and target ENU axes.
    lon = np.where(lon == 180., -180., lon)
    distance, cells = grid.tree.query(unit_xyz(lat, lon), k=[1, 2, 3])
    area = 1. / np.maximum(distance, 1.e-9)**2
    area /= area.sum(axis=1, keepdims=True)
    area[distance[:, 0] < 1.e-12] = (1., 0., 0.)
    xyz = grid.xyz[cells]
    source = _enu_basis(np.arctan2(xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1])),
                        np.arctan2(xyz[..., 1], xyz[..., 0]))
    target = _enu_basis(np.deg2rad(lat), np.deg2rad(lon))
    rotation = np.einsum('nid,ncjd->ncij', target, source)

    right = np.ceil(lead/3.).astype(int)
    left = np.where(3*right == lead, right, right-1)
    times = np.column_stack((left, right))
    alpha = (lead-3*left)/3.
    temporal = np.column_stack((1.-alpha, alpha))
    top = np.searchsorted(-_P, -pa)
    bottom = np.where(_P[top] == pa, top, top-1)
    levels = np.column_stack((bottom, top))
    gap = np.log(_P[bottom]/_P[top])
    beta = np.divide(np.log(_P[bottom]/pa), gap, out=np.zeros_like(pa), where=gap > 0)
    vertical = np.column_stack((1.-beta, beta))
    weight = temporal[:, :, None, None]*vertical[:, None, None, :]
    return times[:, :, None, None], cells[:, None, :, None], levels[:, None, None, :], area, weight, rotation


def _theta(x, level):
    """Virtual potential temperature (K), with the same constants as STABLE72."""
    t, q = x[..., 0], x[..., 1]
    ok = (t > 0) & (q >= 0) & (q < 1)
    theta = t*(1.+(1./EPSILON-1.)*q)*(100000./_P[level])**(RD/CP_DRY)
    return np.where(ok, theta, np.nan)


def _nodes(field, jet, time, cell, level):
    """Centred differences inside the column and one-sided at its two boundaries."""
    lo, hi = np.maximum(level-1, 0), np.minimum(level+1, len(_P)-1)
    x = field[time, cell, level, :5].astype(float)
    a = field[time, cell, lo, :5].astype(float)
    b = field[time, cell, hi, :5].astype(float)
    u, v = x[..., 2], x[..., 3]
    speed = np.hypot(u, v)
    sa, sb = np.hypot(a[..., 2], a[..., 3]), np.hypot(b[..., 2], b[..., 3])
    dz = (b[..., 4]-a[..., 4])/G0
    valid = ((dz > 0) & np.isfinite(dz) & np.isfinite(x[..., 4])
             & ((lo == level) | (a[..., 4] < x[..., 4]))
             & ((hi == level) | (x[..., 4] < b[..., 4])))
    dz = np.where(valid, dz, np.nan)
    du = (b[..., 2]-a[..., 2])/dz
    dv = (b[..., 3]-a[..., 3])/dz
    shear = np.hypot(du, dv)
    wind = valid & np.isfinite(speed) & np.isfinite(shear)
    ta, tb = _theta(a, lo), _theta(b, hi)
    n2 = G0*(tb-ta)/(.5*(ta+tb)*dz)
    stable = valid & np.isfinite(n2) & np.isfinite(_theta(x, level))
    defined = wind & stable & (shear > 0.)
    ri = np.divide(n2, shear**2, out=np.zeros_like(n2), where=defined)
    excess = speed - (sa+(sb-sa)*(x[..., 4]-a[..., 4])/(G0*dz))
    gap = speed - jet[time, cell]
    u0 = field[0, cell, level, 2].astype(float)
    v0 = field[0, cell, level, 3].astype(float)
    initial = np.hypot(u0, v0)
    # Named groups share exactly the same contributing nodes and masks.
    return (
        ('shear_ok', wind, dict(du_dz=100*du, dv_dz=100*dv, ds_dz=100*(sb-sa)/dz, shear=100*shear)),
        ('stability_ok', stable, dict(n2=np.clip(n2/1.e-4, -10., 10.))),
        ('ri_ok', defined, dict(ri=np.clip(ri, -4., 4.)/4.)),
        ('peak_ok', wind & (lo != level) & (hi != level), dict(peak=excess/10.)),
        ('jet_ok', np.isfinite(gap), dict(jet_gap=gap/10.)),
        ('change_ok', np.isfinite(speed) & np.isfinite(initial),
         dict(du0=(u-u0)/10., dv0=(v-v0)/10., ds0=(speed-initial)/10.)),
    )


def _reduce(groups, area, weight, rotation):
    out = {}
    for mask, valid, values in groups:
        horizontal = area[:, None, :]*valid.all(axis=-1)
        mass = horizontal.sum(axis=-1, keepdims=True)
        supported = (mass[:, :, 0] > 0).all(axis=-1)
        horizontal /= np.where(mass > 0, mass, 1.)
        weights = weight*horizontal[..., None]
        # Local horizontal components are vectors. Scalar speeds and the
        # stability diagnostics remain in their original local frames.
        for east, north in [('du_dz', 'dv_dz'), ('du0', 'dv0')]:
            if east in values:
                uv = np.stack((values[east], values[north]), axis=-1)
                rotated = np.einsum('ncij,ntclj->ntcli', rotation, uv)
                values[east], values[north] = rotated[..., 0], rotated[..., 1]
        out[mask] = supported.astype(float)
        for name, value in values.items():
            sampled = (weights*np.where(valid, value, 0.)).sum(axis=(1, 2, 3))
            out[name] = np.where(supported, sampled, 0.)
    return out


def physical(grid, field, coords):
    """Sample [25, cells, 37, 6] at (latitude, longitude, Pa, lead hours)."""
    if np.ma.is_masked(field) or np.ma.is_masked(coords):
        raise ValueError('Use NaN to mark unsupported issued channels')
    field, coords = np.asarray(field), np.asarray(coords)
    if (field.shape != (25, grid.n_cells, len(_P), 6) or field.dtype.kind not in 'fiu'
            or np.isinf(field[..., :5]).any()):
        raise ValueError('Invalid issued trajectory')
    if (coords.ndim != 2 or coords.shape[1] != 4 or coords.dtype.kind not in 'fiu'
            or not np.isfinite(coords).all() or np.any(np.abs(coords[:, 0]) > 90)
            or np.any(np.abs(coords[:, 1]) > 180) or np.any((coords[:, 2] < _P[-1]) | (coords[:, 2] > _P[0]))
            or np.any((coords[:, 3] < 3) | (coords[:, 3] > 72))):
        raise ValueError('Invalid RANK72 coordinates')
    out = {k: np.empty(len(coords), float) for k in NAMES}
    jet = np.max(np.hypot(field[..., _JET, 2].astype(float), field[..., _JET, 3].astype(float)), axis=-1)
    for start in range(0, len(coords), _CHUNK):
        rows = slice(start, start+_CHUNK)
        t, c, p, area, weight, rotation = _geometry(grid, coords[rows].astype(float))
        sampled = _reduce(_nodes(field, jet, t, c, p), area, weight, rotation)
        for name in NAMES:
            out[name][rows] = sampled[name]
    if any(not np.isfinite(v).all() for v in out.values()):
        raise FloatingPointError('Nonfinite RANK72 physical feature')
    return out
