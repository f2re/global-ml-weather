"""Damped isobaric output trajectory and trainable ENU wind corrections."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .analysis.batched_profile_operator import _sampling, predict_profiles_batched
from .analysis.observation_operator import _vertical
from .direct_wind_momentum import _physical_wind, _with_wind, direct_wind_step
from .joint_forecast_physics import G0
from .joint_observation_inference import validate_history
from .joint_observation_training import normalized_history
from .observations import utc
from .vertical import PRESSURE_HPA

AXIS = np.array(PRESSURE_HPA) * 100
STEP = timedelta(hours=3)


def damping(pressure_pa):
    """Retain 25% of residual at p <= 50 hPa and 100% at p >= 100 hPa."""
    return .25 + .75 * ((pressure_pa - 5000.) / 5000.).clamp(0, 1)


def transport(previous, learned, decoded, model, alpha):
    """Update the wind residual only where both forces have common support."""
    previous_frame = _with_wind(learned, previous)
    physical, _, complete = _physical_wind(previous_frame, model.terrain_elevation_m,
                                            model.coriolis_f, model.isobaric_gradient)
    above = decoded.profiles[..., 4] >= G0 * model.terrain_elevation_m[:, None]
    valid = complete & above & decoded.profile_variable_mask[..., 2:5].all(-1)
    new = decoded.profiles[..., 2:4]
    return torch.where(valid[..., None], new + alpha * (physical - learned.profiles[..., 2:4]), new)


@torch.inference_mode()
def trajectory(model, issue, raw, mask, inputs):
    """Only the original direct state feeds the shared frozen processor."""
    if model.training:
        raise ValueError("Freeze the joint trunk before deriving the readouts.")
    validate_history(raw, mask, inputs, issue)
    x, m = normalized_history(model, raw, mask, issue)
    initial, = model(inputs, issue, surface_inputs=x, surface_mask=m, horizon_hours=0)
    state = model._final_state
    pressure = model.pressure_encoder(model.log_pressure) + model.levels
    retain = damping(model.pressure_pa).reshape(1, -1, 1)
    learned = direct = initial
    damped = supported = initial.profiles[..., 2:4]
    for k in range(25):
        lead = k * 3
        if k:
            state, decoded, wind, _, _ = direct_wind_step(
                model, state, learned, direct, model._forcing(issue, lead, pressure),
                issue, lead, model.isobaric_gradient, model._decode)
            supported = transport(supported, learned, decoded, model, 1.)
            damped = transport(damped, learned, decoded, model, retain)
            learned, direct = decoded, _with_wind(decoded, wind)
        if not torch.isfinite(direct.profiles[..., :5]).all() or not torch.isfinite(damped).all():
            raise FloatingPointError("Nonfinite wind trajectory.")
        yield direct, supported, damped, state


def grid_features(model, frame, state, damped):
    mean, std = model.mean[:, 2:4], model.std[:, 2:4]
    monthly, available = model.climatology.sample(frame.valid_time)
    context = torch.as_tensor(monthly[..., 2:4], device=state.device, dtype=state.dtype)
    support = torch.as_tensor(available[..., 2:4], device=state.device)
    shape = (*state.shape[:2], 1)
    return torch.cat([state, (damped - mean) / std, (frame.profiles[..., 2:4] - mean) / std,
                      torch.where(support, (context - mean) / std, 0.), support.to(state.dtype),
                      model.xyz[:, None, 2:3].expand(shape),
                      torch.log(model.pressure_pa / 100000.).reshape(1, -1, 1).expand(shape),
                      state.new_full(shape, frame.lead_hours / 72.)], -1)


class WindHead(nn.Sequential):
    """Correction in immutable GraphCast wind scales on each grid node."""
    def __init__(self, width):
        super().__init__(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.normal_(self[-1].weight, std=.01)
        nn.init.zeros_(self[-1].bias)


def stencil(rows, grid, issue, reference, std):
    """Pull the fixed linear time/log-p/ENU observation operator through the final layer."""
    levels, weights, steps, fractions = [], [], [], []
    for row in rows:
        if row["units"] != "m s-1" or row["variable"] not in ("u", "v"):
            raise ValueError("Expected winds in m s-1.")
        pos = (utc(row["observed_at"]) - issue) / STEP
        links = _vertical(AXIS, row["pressure_pa"])
        if not 0 < pos <= 24 or links is None:
            raise ValueError("Training wind outside forecast domain.")
        indices, coeff = links
        levels.append([indices[0], indices[-1]])
        weights.append([coeff[0], 0. if len(coeff) == 1 else coeff[1]])
        steps.append([int(pos), min(int(pos) + 1, 24)])
        fractions.append([1 - pos % 1, pos % 1])
    op = _sampling(reference, grid, [r["latitude"] for r in rows], [r["longitude"] for r in rows],
                   levels, weights, [2 if r["variable"] == "u" else 3 for r in rows], 3)
    rotation = torch.einsum("nkvd,nd->nkv", op.source_basis, op.target_direction)
    factors = (rotation[:, None, :, None, :] * op.horizontal[:, None, :, None, None]
               * op.vertical[:, None, None, :, None] * reference.new_tensor(fractions)[:, :, None, None, None])
    steps = torch.tensor(steps, device=reference.device)
    index = ((steps[:, :, None, None] * grid.n_cells + op.cells[:, None, :, None]) * len(AXIS)
             + op.levels[:, None, None, :])
    scales = std[op.levels][:, None, None, :, :]
    return index.flatten(1), (factors * scales).reshape(len(rows), -1, 2)


@torch.inference_mode()
def wind_examples(model, trajectory_rows, rows, issue):
    """Training uses measured pressure and original masks, independent of issuance."""
    rows = [r for r in rows if r["variable"] in ("u", "v")]
    if not rows:
        return {}
    frames = [item[0] for item in trajectory_rows]
    index, weights = stencil(rows, model.grid, issue, frames[0].profiles, model.std[:, 2:4])
    if not all(bool(frame.profile_variable_mask[..., 2:4].all()) for frame in frames):
        raise ValueError("The cached operator requires full trained wind support.")
    baseline = torch.stack([item[2] for item in trajectory_rows]).reshape(-1, 2)
    original = torch.stack([frame.profiles[..., 2:4] for frame in frames]).reshape(-1, 2)
    raw_weights = weights / model.std[index % len(AXIS), 2:4]
    predictions = [(raw_weights * field[index]).sum((1, 2)) for field in (original, baseline)]
    expected, supported = predict_profiles_batched(frames, model.grid, AXIS, rows)
    if not supported.all() or not torch.allclose(expected, predictions[0], atol=3e-5, rtol=1e-5):
        raise ValueError("Cached operator disagrees with the joint observation operator.")
    x = torch.stack([grid_features(model, f, state, d) for f, _, d, state in trajectory_rows])
    p = np.array([r["pressure_pa"] for r in rows])
    v = np.array([r["variable"] == "v" for r in rows])
    scale = np.where(v, model.normalization.at("v", p)[1], model.normalization.at("u", p)[1])
    return dict(x=x.flatten(0, 2)[index].cpu().numpy(), weights=weights.cpu().numpy(),
                direct=predictions[0].cpu().numpy(), damped=predictions[1].cpu().numpy(),
                y=np.array([r["value"] for r in rows], np.float32), v=v, pressure=p.astype(np.float32),
                scale=scale.astype(np.float32))


def frames_for_scoring(profiles, masks, issue):
    return [SimpleNamespace(valid_time=issue + i * STEP, profiles=field, profile_variable_mask=valid,
                            profile_mask=valid[..., :5].any(-1), wind_basis="local_enu_vector")
            for i, (field, valid) in enumerate(zip(profiles, masks, strict=True))]
