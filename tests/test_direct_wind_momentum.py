import math

import numpy as np
import torch

from global_weather.direct_wind_momentum import IsobaricGradient, forced_coriolis
from global_weather.grid import EARTH_RADIUS_M, build_grid
from global_weather.profile_momentum_diagnostics import _tangent_basis, horizontal_momentum_terms


def test_coriolis_sign_and_speed():
    wind = torch.tensor([[[10., 0.]], [[10., 0.]]], dtype=torch.float64)
    f = torch.tensor([1e-4, -1e-4], dtype=wind.dtype)
    result = forced_coriolis(wind, torch.zeros_like(wind), f, math.pi / (2e-4))
    expected = wind.new_tensor([[[0., -10.]], [[0., 10.]]])
    torch.testing.assert_close(result, expected, atol=1e-12, rtol=0.)
    torch.testing.assert_close(result.norm(dim=-1), wind.norm(dim=-1))


def test_equatorial_acceleration_and_geostrophic_balance():
    wind = torch.tensor([[[10., 5.]], [[10., 5.]]], dtype=torch.float64)
    f = wind.new_tensor([0., 1e-4])
    force = wind.new_tensor([[[1e-4, -2e-4]], [[-5e-4, 1e-3]]])
    result = forced_coriolis(wind, force, f, 1000)
    torch.testing.assert_close(result, wind.new_tensor([[[10.1, 4.8]], [[10., 5.]]]))


def test_isobaric_gradient_sign_per_level_and_missing_neighbour():
    grid = build_grid(3)
    basis = _tangent_basis(grid.xyz)
    stencil = IsobaricGradient(grid, basis, device="cpu", dtype=torch.float64)
    a = np.array([.4, -.7, .2])
    phi = torch.tensor(np.stack((grid.xyz @ a * EARTH_RADIUS_M, np.full(grid.n_cells, 5.)), axis=-1))
    valid = torch.ones_like(phi, dtype=torch.bool)
    acceleration, supported = stencil.acceleration(phi, valid)
    assert supported.all()
    wind = np.zeros((3, grid.n_cells, 2))
    reference = horizontal_momentum_terms(
        grid, wind, phi[:, 0].numpy(), np.ones_like(wind, bool), valid[:, 0].numpy(), 10800,
    )
    np.testing.assert_allclose(acceleration[:, 0], -reference["geopotential_gradient"], atol=1e-13, rtol=0.)
    torch.testing.assert_close(acceleration[:, 1], torch.zeros_like(acceleration[:, 1]), atol=0., rtol=0.)
    valid[0, 0] = False
    phi[0, 0] = torch.nan
    masked, supported = stencil.acceleration(phi, valid)
    excluded = torch.zeros(grid.n_cells, dtype=torch.bool)
    excluded[0] = True
    excluded[grid.edges[0, grid.edges[1] == 0]] = True
    assert torch.equal(~supported[:, 0], excluded)
    assert supported[:, 1].all()
    assert masked[excluded, 0].eq(0).all()


def test_spherical_gradient_converges_under_mesh_refinement():
    errors = []
    direction = np.array([.4, -.7, .2])
    for level in (2, 3, 4):
        grid = build_grid(level)
        basis = _tangent_basis(grid.xyz)
        phi = torch.tensor((grid.xyz @ direction * EARTH_RADIUS_M)[:, None])
        stencil = IsobaricGradient(grid, basis, device="cpu", dtype=phi.dtype)
        acceleration, _ = stencil.acceleration(phi, torch.ones_like(phi, dtype=torch.bool))
        errors.append(np.sqrt(np.mean((acceleration[:, 0].numpy() + basis @ direction)**2)))
    assert errors[1] < .6 * errors[0]
    assert errors[2] < .6 * errors[1]
