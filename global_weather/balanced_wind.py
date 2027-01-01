"""BAL72-P. One analysis-time geostrophic adjustment of wind anomalies."""

import numpy as np
import torch

from .direct_wind_momentum import IsobaricGradient
from .joint_forecast_physics import G0
from .profile_hydrostatic_model import EARTH_ANGULAR_VELOCITY
from .profile_innovation import basis
from .vertical import PRESSURE_HPA


def _smooth(phi, valid, neighbours, area):
    """Half centre, half area-weighted first ring. Ignore padded self edges."""
    real = neighbours != np.arange(len(area))[:, None]
    w = (area[neighbours] * real)[..., None] * valid[neighbours]
    clean = np.where(valid, phi, 0.)
    # Differences preserve an exactly constant anomaly, even at a mask boundary.
    total = w.sum(axis=1)
    change = (w * (clean[neighbours] - clean[:, None, :])).sum(axis=1)
    mean = np.divide(change, total, out=np.zeros_like(change), where=total > 0)
    return np.where(valid, clean + .5 * mean, 0.)


def _adjust(gradient, f, wind):
    """Bound the regularized residual toward geostrophic balance, in m/s."""
    east, north = np.moveaxis(gradient, -1, 0)
    rotated = np.stack((-north, east), axis=-1)
    strength = east**2 + north**2
    gain = .35 * strength / (strength + (2.e-4)**2)
    increment = (gain * f / (f**2 + (5.e-5)**2))[..., None] * (rotated - f[..., None] * wind)
    return increment / np.sqrt(1. + (increment**2).sum(axis=-1, keepdims=True) / 4.**2)


def build(grid, pressure, terrain, background, delta):
    """Return a float32 [cell,37,2] correction to initial U/V anomalies in m/s.

    Use once before the rollout, with the 37 pressures in Pa, point DEM in m
    and [cell,37,5] SEASON72 background and anomalies at the analysis time.
    No observation is read again. Missing measurements cannot be recovered
    from the gridded analysis: a zero anomaly denotes no signal here.

    On each isobar, fit g = grad_p(Phi') in m/s² from smoothed geopotential
    anomalies in m²/s² using tangent-plane least squares. With east/north
    W' and J(x,y)=(-y,x), the steady frictionless balance is g + f J W' = 0,
    f = 2 Omega sin(latitude) in s^-1. The regularized correction toward
    J g / f is f (J g - f W') / (f² + f0²), f0=5e-5 s^-1. A weak-gradient
    taper with scale 2e-4 m/s² avoids damping wind when Phi' is uninformative.
    Gain <= 0.35 and a smooth vector cap of 4 m/s are research parameters.

    Require the centre and its first ring above DEM in both background and
    analysis, with no vertical mixing. No equatorial forcing. This diagnostic
    is intended for resolved synoptic scales. It neglects transient motion,
    curvature of trajectories and friction. The analysis can add or remove
    specific anomaly energy W'·dW + |dW|²/2 in J/kg before the energy guard.
    It is neither a time-integrated pressure force nor a conservation law.
    """
    if not np.array_equal(pressure, np.asarray(PRESSURE_HPA) * 100):
        raise ValueError('Expected the SEASON72 pressure axis in Pa')
    terrain = np.asarray(terrain, dtype=np.float64)
    background = np.asarray(background, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    if (terrain.shape != (grid.n_cells,) or not np.isfinite(terrain).all()
            or background.shape != (grid.n_cells, len(pressure), 5) or delta.shape != background.shape):
        raise ValueError('Invalid terrain or analysis layout')
    phi = background[..., 4]
    anomaly = delta[..., 4]
    ground = G0 * terrain[:, None]
    valid = (np.isfinite(phi) & np.isfinite(anomaly) & (phi >= ground) & (phi + anomaly >= ground))
    xyz = grid.xyz
    local = basis(xyz, np.arctan2(xyz[:, 1], xyz[:, 0]))
    operator = IsobaricGradient(grid, local, device='cpu', dtype=torch.float64)
    smooth = _smooth(anomaly, valid, operator.neighbours.numpy(), grid.areas_m2)
    # The shared momentum operator returns pressure acceleration, i.e. -grad(Phi).
    acceleration, complete = operator.acceleration(torch.from_numpy(smooth), torch.from_numpy(valid))
    f = 2. * EARTH_ANGULAR_VELOCITY * xyz[:, 2:3]
    wind = delta[..., 2:4]
    support = complete.numpy() & np.isfinite(wind).all(-1) & np.isfinite(background[..., 2:4]).all(-1)
    correction = _adjust(-acceleration.numpy(), f, np.where(support[..., None], wind, 0.))
    if not np.isfinite(correction).all():
        raise FloatingPointError('Nonfinite balanced wind correction')
    return np.where(support[..., None], correction, 0.).astype(np.float32)
