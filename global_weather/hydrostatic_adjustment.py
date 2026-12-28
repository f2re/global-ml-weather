"""Opt-in linear pressure response on the direct-10 model's isobaric grid.

Only for a single, sequential, frozen forecast per context. This is a linear
wave subsystem around a stratified reference, not a moist primitive-equation
solver. No advection, diabatic sources, surface-pressure observations or P1.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch

from . import joint_direct_wind_model as joint
from .direct_wind_momentum import STEP_SECONDS, direct_wind_step, forced_coriolis
from .joint_forecast_physics import G0
from .joint_observation_model import JointObservationModel
from .profile_hydrostatic_model import KAPPA
from .profile_physics import EPSILON, RD


def quadrature(pressure):
    """H integrates nodes from p0 upwards in -ln(p). m is normalized dp."""
    if (pressure.ndim != 1 or len(pressure) < 2 or not torch.isfinite(pressure).all()
            or (pressure <= 0).any() or (pressure.diff() >= 0).any()):
        raise ValueError("Need decreasing pressure")
    p = pressure
    h = .5*torch.log(p[:-1]/p[1:])
    layers = torch.diag(h, -1) + torch.diag(torch.cat((h.new_zeros(1), h)))
    # The mass quadrature covers the resolved interval, with closed top.
    dp = .5*(p[:-1]-p[1:]) / p[0]
    mass = torch.nn.functional.pad(dp, (0, 1)) + torch.nn.functional.pad(dp, (1, 0))
    return layers.cumsum(0), mass


def divergence(wind, support, op, area):
    """D = -A^-1 G^T A. Zero flux from incomplete gradient rows."""
    weighted = torch.where(support[..., None], wind, 0.) * area[:, None, None]
    edge = torch.einsum('cle,cek->ckl', weighted, op.weights)
    received = torch.zeros_like(edge[:, 0]).index_add(
        0, op.neighbours.flatten(), edge.flatten(0, 1))
    return (edge.sum(1) - received) / area[:, None]


def reference(tv, p, above, area):
    """Area mean dry stability, holding convectively unstable layers neutral."""
    weight = area[:, None] * above
    if (weight.sum(0) == 0).any():
        raise ValueError('No exposed reference layer')
    mean = (tv * weight).sum(0)/weight.sum(0)
    slope = torch.gradient(mean, spacing=(torch.log(p),))[0]
    return mean[0], (KAPPA*mean - slope).clamp_min(0.)


def rates(div, h, m, t0, sigma):
    """Return geopotential-anchor and virtual-temperature rates (SI/s).

    D is positive for divergence. The quadrature adjoint H^T integrates
    divergence from the top, matching the hydrostatic work on velocities.
    Multiplication by m converts levels to layer masses relative to p0.
    """
    flux = div*m
    anchor = -RD*t0*flux.sum(-1, keepdim=True)
    thermal = -(flux @ h) * (sigma/m)
    return anchor, thermal


def waves(wind, phi, above, support, op, area, f, h, m, ref, substeps):
    """Symmetric pressure kicks around exact forced rotation, frozen stencil."""
    if type(substeps) is not int or substeps <= 0:
        raise ValueError("Expected positive substeps")
    dt = STEP_SECONDS/substeps
    t0, sigma = ref
    _, stencil = op.acceleration(phi, above)
    selected = support & stencil

    def kick(w):
        da, dtv = rates(divergence(w, selected, op, area), h, m, t0, sigma)
        return da, torch.where(above, dtv, 0.)

    da, dtv = kick(wind)
    anchor, thermal = .5*dt*da, .5*dt*dtv
    for i in range(substeps):
        pressure = phi + anchor + RD*(thermal @ h.T)
        accel, _ = op.acceleration(pressure, above)
        wind = forced_coriolis(wind, accel, f, seconds=dt)
        da, dtv = kick(wind)
        length = dt if i+1 < substeps else .5*dt
        anchor = anchor + length*da
        thermal = thermal + length*dtv
    return wind, anchor, thermal


@contextmanager
def wave_adjustment(model, substeps=48):
    """Carry the hydrostatic perturbation between decoder calls.

    Enter after joint_column. Each step starts with the corrected fields.
    The latent dynamics and learned wind increments are unchanged.
    """
    if (not isinstance(model, joint.JointDirectWindModel) or model.training
            or type(substeps) is not int or substeps < 2):
        raise ValueError('Expected a frozen direct model and subcycling')
    original = JointObservationModel._decode
    p = model.pressure_pa.double()
    area = torch.as_tensor(model.grid.areas_m2, dtype=p.dtype, device=p.device)
    h, m = quadrature(p)
    offset = {}
    ref = None
    op = joint.IsobaricGradient(model.grid, model.enu_basis.detach().cpu().numpy(),
                               device=p.device, dtype=p.dtype)

    def decode(instance, state, issue, lead):
        frame = original(instance, state, issue, lead)
        if instance is model and lead in offset:
            anchor, thermal = offset[lead]
            x = frame.profiles
            t = x[..., 0] + thermal/(1 + (1/EPSILON-1)*x[..., 1])
            phi = x[..., 4] + anchor + RD*(thermal @ h.T)
            if (not torch.isfinite(t).all() or (t <= 0).any() or not torch.isfinite(phi).all()):
                raise FloatingPointError("Wave adjustment left the physical domain")
            frame.profiles = torch.cat((t.to(x)[..., None], x[..., 1:4], phi.to(x)[..., None],
                                        x[..., 5:]), -1)
        return frame

    def step(instance, state, learned, frame, forcing, issue, lead, gradient, decoder):
        nonlocal ref
        if instance is not model or lead != 3*(len(offset)+1):
            raise ValueError("Need one uninterrupted forecast")
        args = (instance, state, learned, frame, forcing, issue, lead, gradient, decoder)
        latent, raw, _, support, pg = direct_wind_step(*args)
        x = frame.profiles.double()
        above = frame.profile_variable_mask[..., 4] & (frame.profiles[..., 4] >=
                                                       G0 * model.terrain_elevation_m[:, None])
        if ref is None:
            ref = reference(x[..., 0]*(1+(1/EPSILON-1)*x[..., 1]), p, above, area)
        w, da, dtv = waves(x[..., 2:4], x[..., 4], above, support, op, area,
                           model.coriolis_f.double(), h, m, ref, substeps)
        if lead > 3:
            a, tv = offset[lead-3]
            da, dtv = da+a, dtv+torch.where(above, tv, 0.)
        offset[lead] = da, dtv
        corrected = decoder(latent, issue, lead)
        exposed = corrected.profiles[..., 4] >= G0*model.terrain_elevation_m[:, None]
        valid = (support & exposed)[..., None] & corrected.profile_variable_mask[..., 2:4]
        delta = raw.profiles[..., 2:4] - learned.profiles[..., 2:4]
        wind = torch.where(valid, w.to(delta)+delta, raw.profiles[..., 2:4])
        return latent, corrected, wind, support, pg

    with patch.object(JointObservationModel, '_decode', decode), patch.object(joint, 'direct_wind_step', step):
        yield model
