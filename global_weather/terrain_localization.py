"""Opt-in test of terrain contrast in the initial joint atmospheric column.

Only the initial hidden state is modified. The forecast still uses the original
hydrostatic decoder, pressure-gradient stencil, rotation and issuance masks.
"""
from contextlib import contextmanager
from types import MethodType

import torch

from .joint_forecast_physics import G0
from .joint_observation_model import JointObservationModel
from .profile_hydrostatic_model import HydrostaticFlowProfileModel


def terrain_weights(phi, pressure_pa, elevation_m):
    """Taper above the lowest model isobar at or above the local DEM.

    The diagnosed isobar is only a reference for the hidden-state taper.
    It does not estimate surface pressure or define the target mask.
    The exponent follows the existing log-pressure station embedding.
    """
    if (phi.ndim != 2 or pressure_pa.shape != (phi.shape[1],)
            or elevation_m.shape != (phi.shape[0],) or not phi.numel()
            or not all(torch.isfinite(x).all() for x in (phi, pressure_pa, elevation_m))
            or not (pressure_pa > 0).all() or not (pressure_pa.diff() < 0).all()
            or not (phi.diff(dim=1) > 0).all()):
        raise ValueError("Invalid hydrostatic background or terrain geometry")
    above = phi >= G0 * elevation_m[:, None]
    if not above.any(dim=1).all():
        raise ValueError("No atmospheric isobar above the terrain")
    floor = pressure_pa[above.to(torch.long).argmax(dim=1)]
    return (pressure_pa[None] / floor[:, None]).clamp_max(1).pow(4)


def _localized_initial_state(model, issue, pressure):
    background = HydrostaticFlowProfileModel._initial_state(model, issue, pressure)
    terrain = torch.stack((model.terrain_elevation_m / 10000.,
                           model.terrain_land_fraction, model.terrain_slope), -1)
    full = model.terrain_encoder(terrain)[:, None]
    null = model.terrain_encoder(torch.zeros_like(terrain))[:, None]
    # Diagnose once, before any reports are assimilated. Keep the full terrain
    # embedding at and below the lowest atmospheric level, even on a plateau.
    with torch.no_grad():
        reference = HydrostaticFlowProfileModel._decode(model, background + full, issue, 0)
        if not reference.profile_variable_mask[..., 4].all():
            raise ValueError("Missing geopotential in background")
        weight = terrain_weights(reference.profiles[..., 4], model.pressure_pa,
                                 model.terrain_elevation_m)[..., None]
    contribution = torch.where(weight == 1, full, null + weight * (full - null))
    state = background + contribution

    # Mirror the frozen JointObservationModel station loop. Applying this
    # correction after its nonlinear GRU would also alter station increments.
    if model._surface_history is None:
        raise ValueError("Explicit masked station history is required")
    cells = model.station_operator.cells
    n, d = model.grid.n_cells, model.hidden
    for values, mask in zip(*model._surface_history, strict=True):
        valid = mask.any(-1)
        if not valid.any():
            continue
        clean = torch.where(mask, values, torch.zeros_like(values))
        tokens = model.surface_encoder(torch.cat((clean, mask.to(values.dtype)), -1))
        pooled = state.new_zeros(n, d).index_add(0, cells, tokens * valid[:, None])
        count = state.new_zeros(n).index_add(0, cells, valid.to(state.dtype))
        idx = (count > 0).nonzero(as_tuple=True)[0]
        signal = (pooled[idx] / count[idx, None])[:, None, :] * model.surface_vertical_weight[None, :, None]
        updated = model.surface_ingest(signal.reshape(-1, d), state[idx].reshape(-1, d))
        state = state.clone()
        state[idx] = updated.reshape(len(idx), state.shape[1], d)
    return state


@contextmanager
def localize_terrain(model):
    """Use on an exclusively owned joint model with its original initializer."""
    if (not isinstance(model, JointObservationModel) or not hasattr(model, 'terrain_encoder')
            or '_initial_state' in vars(model)
            or type(model)._initial_state is not JointObservationModel._initial_state):
        raise ValueError("Requires an unmodified joint model with terrain")
    model._initial_state = MethodType(_localized_initial_state, model)
    try:
        yield model
    finally:
        del model._initial_state
