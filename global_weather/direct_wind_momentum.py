"""Research rollout with explicit horizontal wind in pressure coordinates."""
from __future__ import annotations

import math
from copy import copy

import numpy as np
import torch

from .grid import EARTH_RADIUS_M
from .joint_forecast_physics import G0
from .observations import utc

STEP_SECONDS = 3 * 3600


class IsobaricGradient(torch.nn.Module):
    """Nearest-edge least squares in the east/north tangent plane."""

    def __init__(self, grid, basis, *, device, dtype):
        super().__init__()
        xyz = np.asarray(grid.xyz, dtype=np.float64)
        source, target = np.asarray(grid.edges)
        counts = np.bincount(source, minlength=grid.n_cells)
        if np.any(counts < 2):
            raise ValueError("Pressure gradient requires at least two neighbours.")
        order = np.argsort(source, kind="stable")
        source, target = source[order], target[order]
        slots = np.arange(source.size) - (np.cumsum(counts) - counts)[source]
        neighbours = np.broadcast_to(np.arange(grid.n_cells)[:, None], (grid.n_cells, counts.max())).copy()
        neighbours[source, slots] = target

        radial = xyz[source]
        neighbour = xyz[target]
        cos_angle = np.einsum("ed,ed->e", radial, neighbour)
        tangent = neighbour - cos_angle[:, None] * radial
        sin_angle = np.linalg.norm(tangent, axis=-1)
        if np.any((sin_angle < 1e-12) | (cos_angle < -1 + 1e-12)):
            raise ValueError("Degenerate pressure gradient edge.")
        directions = np.einsum("eid,ed->ei", basis[source], tangent / sin_angle[:, None])
        distances = EARTH_RADIUS_M * np.arctan2(sin_angle, cos_angle)

        design = np.zeros((*neighbours.shape, 2))
        design[source, slots] = directions
        gram = design.transpose(0, 2, 1) @ design
        if np.any(np.linalg.det(gram) <= 1e-12 * np.trace(gram, axis1=1, axis2=2)**2):
            raise ValueError("Ill-conditioned pressure gradient stencil.")
        inverse_distance = np.zeros(neighbours.shape)
        inverse_distance[source, slots] = 1. / distances
        weights = np.linalg.solve(gram, design.transpose(0, 2, 1)) * inverse_distance[:, None, :]
        self.register_buffer("neighbours", torch.as_tensor(neighbours, device=device), persistent=False)
        self.register_buffer("weights", torch.as_tensor(weights, device=device, dtype=dtype), persistent=False)

    def acceleration(self, geopotential, valid):
        """Return -grad_p(Phi) and support; require both ends of all edges."""
        clean = torch.where(valid, geopotential, 0.)
        differences = clean[self.neighbours] - clean[:, None, :]
        complete = valid & valid[self.neighbours].all(dim=1)
        acceleration = -torch.einsum("cek,ckl->cle", self.weights, differences)
        return torch.where(complete[..., None], acceleration, 0.), complete


def forced_coriolis(wind, acceleration, coriolis_f, seconds=STEP_SECONDS):
    """Exact local step for d(U,V)/dt=(fV,-fU)+acceleration with fixed f and forcing."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Time step must be finite and nonnegative.")
    angle = coriolis_f[:, None] * seconds
    cosine, sine = torch.cos(angle), torch.sin(angle)
    # Stable integral of the rotation, including the equator f=0.
    along = seconds * torch.sinc(angle / math.pi)
    across = seconds * .5 * angle * torch.sinc(angle / (2 * math.pi)).square()
    u, v = wind.unbind(dim=-1)
    a_u, a_v = acceleration.unbind(dim=-1)
    return torch.stack((cosine*u + sine*v + along*a_u + across*a_v,
                        cosine*v - sine*u + along*a_v - across*a_u), dim=-1)


def _with_wind(frame, wind):
    changed = copy(frame)
    changed.profiles = torch.cat((frame.profiles[..., :2], wind, frame.profiles[..., 4:]), dim=-1)
    return changed


def _physical_wind(frame, elevation, coriolis_f, gradient):
    fields, mask = frame.profiles, frame.profile_variable_mask
    phi = fields[..., 4]
    above = mask[..., 4] & torch.isfinite(phi) & (phi >= G0 * elevation[:, None])
    wind = fields[..., 2:4]
    wind_support = above & mask[..., 2:4].all(dim=-1) & torch.isfinite(wind).all(dim=-1)
    pressure_acceleration, pressure_support = gradient.acceleration(phi, above)
    rotated = forced_coriolis(torch.where(wind_support[..., None], wind, 0.),
                              pressure_acceleration, coriolis_f)
    physical = torch.where(wind_support[..., None], rotated, wind)
    return physical, wind_support, pressure_support & wind_support


def direct_wind_step(model, state, learned_frame, frame, forcing, issue, lead, gradient, decode):
    """Advance latent state and explicit wind together, with autograd through the forces."""
    elevation = model.terrain_elevation_m
    physical, wind_support, pressure_support = _physical_wind(frame, elevation, model.coriolis_f, gradient)
    horizontal = model._flow_neighbours(state, frame)
    vertical = model._stability_neighbours(state, frame)
    context = torch.cat((state, horizontal, vertical, forcing), dim=-1)
    state = state + .1 * model.tendency(torch.tanh(model.dynamic(context)))
    decoded = decode(state, issue, lead)
    new = decoded.profiles[..., 2:4]
    old = learned_frame.profiles[..., 2:4]
    published = wind_support & (decoded.profiles[..., 4] >= G0 * elevation[:, None])
    valid = published[..., None] & decoded.profile_variable_mask[..., 2:4]
    increment = torch.where(valid, new, 0.) - torch.where(valid, old, 0.)
    wind = torch.where(valid, physical + increment, new)
    return state, decoded, wind, wind_support, pressure_support


@torch.inference_mode()
def rollout_direct_wind(model, records, issue, surface_inputs, surface_mask, horizon_hours=72):
    """Advance explicit wind and feed it back into the frozen latent message operator.

    At each step hold the pressure-gradient acceleration constant, integrate it
    together with Coriolis, then add the decoded increment of the learned step.
    A level outside geometric terrain support gets the ordinary learned wind.
    The legacy decoder and trained parameter tensors are used as loaded.
    """
    if model.training or type(horizon_hours) is not int or not 0 <= horizon_hours <= 72 or horizon_hours % 3:
        raise ValueError("Direct wind requires a frozen model and a 0..72 h horizon in 3 h steps.")
    issue = utc(issue)
    initial, = model(records, issue, surface_inputs=surface_inputs, surface_mask=surface_mask, horizon_hours=0)
    state = model._final_state
    pressure = model.pressure_encoder(model.log_pressure) + model.levels
    gradient = IsobaricGradient(model.grid, model.enu_basis.detach().cpu().numpy(),
                                device=state.device, dtype=state.dtype)
    learned_frame = frame = initial
    frames, coverage = [frame], []
    for lead in range(3, horizon_hours + 1, 3):
        state, next_frame, wind, wind_support, pressure_support = direct_wind_step(
            model, state, learned_frame, frame, model._forcing(issue, lead, pressure),
            issue, lead, gradient, model._decode,
        )
        if not torch.isfinite(wind[next_frame.profile_variable_mask[..., 2:4]]).all():
            raise FloatingPointError("Nonfinite direct wind on model support.")
        frame = _with_wind(next_frame, wind)
        learned_frame = next_frame
        frames.append(frame)
        coverage.append({"lead_hours": lead, "coriolis_cells": int(wind_support.sum()),
                         "gradient_cells": int(pressure_support.sum())})
    return frames, coverage
