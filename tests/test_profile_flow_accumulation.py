"""Test edge-chunk accumulation against the allocating implementation."""

from types import SimpleNamespace

import torch

from global_weather.grid import build_grid
from global_weather.profile_hydrostatic_model import (
    FLOW_CONDITION_SECONDS,
    HydrostaticFlowProfileModel,
)
from test_profile_seasonal_model import normalization


def _out_of_place_reference(model, state, profiles):
    message = torch.zeros_like(state)
    weight = torch.zeros_like(state[..., 0])
    interval = FLOW_CONDITION_SECONDS
    for start in range(0, model.edge_src.numel(), model.edge_chunk_size):
        section = slice(start, start + model.edge_chunk_size)
        source, target = model.edge_src[section], model.edge_dst[section]
        direction = model.edge_direction[section, None, :]
        distance = model.edge_length_m[section, None]
        wind = torch.einsum("elv,evd->eld", profiles[source, :, 2:4], model.enu_basis[source])
        geopotential = profiles[..., 4]
        pressure_acceleration = -(geopotential[target] - geopotential[source]) / distance
        coriolis = -model.coriolis_f[source, None, None] * torch.linalg.cross(
            model.xyz[source, None, :].expand_as(wind), wind,
        )
        speed = (wind * direction).sum(-1)
        acceleration = pressure_acceleration + (coriolis * direction).sum(-1)
        edge_weight = torch.sigmoid(((speed + 0.5 * interval * acceleration) * interval / distance).clamp(-8, 8))
        message = message.index_add(0, target, state[source] * edge_weight.unsqueeze(-1))
        weight = weight.index_add(0, target, edge_weight)
    return message / weight.clamp_min(torch.finfo(state.dtype).tiny).unsqueeze(-1)


def test_chunked_flow_preserves_forward_and_gradient_against_out_of_place_reductions():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = HydrostaticFlowProfileModel(build_grid(0), normalization(), 4).to(device)
    model.edge_chunk_size = 7
    generator = torch.Generator(device=device).manual_seed(20261209)
    state = torch.randn((12, 37, 4), dtype=torch.float64, device=device, generator=generator)
    profiles = torch.randn((12, 37, 6), dtype=torch.float64, device=device, generator=generator)
    profiles[..., 2:4] *= 30
    profiles[..., 4] *= 5000
    state.requires_grad_()
    profiles.requires_grad_()
    model = model.to(torch.float64)
    sensitivity = torch.randn(state.shape, dtype=state.dtype, device=device, generator=generator)

    original = _out_of_place_reference(model, state, profiles)
    original_grad = torch.autograd.grad((original * sensitivity).sum(), (state, profiles))
    actual = model._flow_neighbours(state, SimpleNamespace(profiles=profiles))
    actual_grad = torch.autograd.grad((actual * sensitivity).sum(), (state, profiles))

    torch.testing.assert_close(actual, original, rtol=1e-12, atol=1e-12)
    for got, expected in zip(actual_grad, original_grad):
        torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
    # Each active field must propagate a gradient through the edge weights.
    assert (actual_grad[1][..., 2:5].abs().sum((0, 1)) > 0).all()
