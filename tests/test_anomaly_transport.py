import numpy as np
import pytest
import torch

from global_weather.anomaly_transport import stencil, transport
from global_weather.grid import build_grid, EARTH_RADIUS_M
from global_weather.profile_innovation import basis


def test_stationary_flow_and_gradients():
    grid = build_grid(1)
    shape = (grid.n_cells, 3)
    a = stencil(grid, np.zeros((*shape, 2)), np.ones(shape, bool))
    x = torch.randn(*shape, 5, requires_grad=True)
    y = transport(x, a)
    torch.testing.assert_close(y, x)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_upstream_cell_is_donor_and_terrain_excludes_it():
    grid = build_grid(2)
    dest, src = grid.edges[:, 0]
    r, q = grid.xyz[[dest, src]]
    v = np.zeros((grid.n_cells, 1, 2))
    b = basis(r, np.arctan2(r[1], r[0]))
    angle = np.arccos(r@q)
    v[dest, 0] = -b@q * angle/np.sin(angle)*EARTH_RADIUS_M/10800
    mask = np.ones(v.shape[:2], bool)
    x = torch.zeros(*mask.shape, 5)
    x[src, 0] = torch.tensor([1., 0., 3., 4., 1.])
    y = transport(x, stencil(grid, v, mask))
    assert y[dest, 0, 0] == 1
    assert torch.linalg.norm(y[dest, 0, 2:4]).item() == pytest.approx(5)
    mask[src] = False
    assert transport(x, stencil(grid, v, mask))[dest, 0, 0] == 0
    v[dest] = np.nan
    with pytest.raises(ValueError):
        stencil(grid, v, mask)
