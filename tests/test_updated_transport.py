"""Analytic and independent tree-search checks for current-wind advection."""
import numpy as np
import pytest
import torch

from global_weather.anomaly_transport import stencil, transport
from global_weather.grid import EARTH_RADIUS_M, build_grid
from global_weather.profile_innovation import basis
from global_weather.updated_transport import UpdatedTransport


def fields(grid):
    shape = (grid.n_cells, 37)
    gen = torch.Generator().manual_seed(567)
    return (torch.randn(*shape, 5, generator=gen), torch.zeros(*shape, 2),
            torch.ones(shape, dtype=torch.bool))


def test_zero_flow_is_identity_including_gradient_and_does_not_change_checkpoint():
    grid = build_grid(1)
    op = UpdatedTransport(grid)
    delta, wind, above = fields(grid)
    delta.requires_grad_()
    wind.requires_grad_()
    y = op(delta, wind, above)
    assert torch.equal(y, delta) and not op.state_dict()
    y.sum().backward()
    assert torch.equal(delta.grad, torch.ones_like(delta))
    assert wind.grad is None


def test_constant_scalar_survives_but_area_integral_of_a_local_pulse_can_change():
    grid = build_grid(2)
    op = UpdatedTransport(grid)
    x, wind, above = fields(grid)
    x[..., 0] = 7.
    wind[..., 0] = 65.
    wind[..., 1] = -20.
    torch.testing.assert_close(op(x, wind, above)[..., 0], x[..., 0])
    x[..., 0] = 0.
    x[0, :, 0] = 1.
    wind[1:] = 0.
    area = torch.from_numpy(grid.areas_m2)
    y = op(x, wind, above)
    assert 0 < (y[:, 0, 0] * area).sum() < area[0]


def test_current_wind_reaches_far_donor_with_correct_tangent_rotation_and_level():
    grid = build_grid(4)
    op = UpdatedTransport(grid)
    x, wind, above = fields(grid)
    x.zero_()
    # Choose a donor far outside the destination's nearest-neighbour ring.
    dst = 0
    r = grid.xyz[dst]
    src = int(np.argmin(np.abs(grid.xyz @ r - .7)))
    q = grid.xyz[src]
    assert src not in grid.tree.query(r, k=20)[1]
    local = basis(grid.xyz, np.arctan2(grid.xyz[:, 1], grid.xyz[:, 0]))
    # A vector parallel to the great-circle axis is unchanged in 3D.
    axis = np.cross(r, q)
    axis /= np.linalg.norm(axis)
    x[src, 12, 2:4] = torch.tensor(local[src] @ axis)
    x[src, 12, 0] = 7
    initial = op(x, wind, above)
    angle = np.arccos(r @ q)
    velocity = -(local[dst] @ q) * angle / np.sin(angle) * (EARTH_RADIUS_M / 10800)
    wind[dst, 12] = torch.tensor(velocity)
    result = op(x, wind, above)
    assert initial[dst].abs().sum() == 0
    assert result[dst, 12, 0].item() == pytest.approx(7)
    assert result[dst, 11].abs().sum() == result[dst, 13].abs().sum() == 0
    np.testing.assert_allclose(result[dst, 12, 2:4].numpy(), local[dst] @ axis, atol=1e-6)
    above[src, 12] = False
    x[src, 12] = torch.nan
    wind[src, 12] = torch.nan
    assert op(x, wind, above)[dst, 12].abs().sum() == 0


@pytest.mark.parametrize('level,speed', [(1, 35.), (4, 150.)])
def test_agrees_with_independent_global_search_after_changing_wind(level, speed):
    grid = build_grid(level)
    x, wind, above = fields(grid)
    gen = torch.Generator().manual_seed(11)
    above[:] = torch.rand(above.shape, generator=gen) > .22
    wind.uniform_(-speed, speed, generator=gen)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    op = UpdatedTransport(grid).to(device)
    values = x.to(device).requires_grad_()
    for w in (wind, -wind):
        expected = transport(x, stencil(grid, w.numpy(), above.numpy()))
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            actual = op(values, w.to(device), above.to(device))
        assert actual.dtype == x.dtype
        torch.testing.assert_close(actual.detach().cpu(), expected, atol=2e-6, rtol=2e-6)
        actual.square().mean().backward()
        assert torch.isfinite(values.grad).all() and values.grad.norm() > 0


def test_empty_donors_use_only_destination_and_bad_input_is_rejected():
    grid = build_grid(1)
    op = UpdatedTransport(grid)
    delta, wind, mask = fields(grid)
    mask[1:] = False
    wind[0, :, 0] = 800.
    assert torch.equal(op(delta, wind, mask), delta)
    with pytest.raises(ValueError, match='37 levels'):
        op(delta, wind, mask.float())
    with pytest.raises(ValueError, match='37 levels'):
        op(delta[:, :12], wind, mask)
    for bad in (1000., torch.nan, torch.inf):
        wind[0, :, 1] = bad
        with pytest.raises(ValueError, match='hemisphere'):
            op(delta, wind, mask)
