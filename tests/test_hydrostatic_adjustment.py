import numpy as np
import torch

from global_weather.direct_wind_momentum import IsobaricGradient
from global_weather.grid import build_grid, latlon
from global_weather.hydrostatic_adjustment import divergence, quadrature, rates, waves, RD


def test_work_closure_and_masked_divergence():
    grid = build_grid(0)
    lon = np.deg2rad(latlon(grid.xyz)[:, 1])
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    basis = np.stack([east, np.cross(grid.xyz, east)], 1)
    op = IsobaricGradient(grid, basis, dtype=torch.float64, device='cpu')
    p = torch.tensor([1e5, 5.e4, 1e4], dtype=torch.float64)
    h, m = quadrature(p)
    torch.testing.assert_close(h.sum(-1), torch.log(p[0]/p))
    area = torch.tensor(grid.areas_m2, dtype=p.dtype)
    area = area / area.mean()
    rng = torch.Generator().manual_seed(831)
    w = torch.randn((grid.n_cells, 3, 2), generator=rng, dtype=p.dtype)
    tv = torch.randn(w.shape[:-1], generator=rng, dtype=p.dtype)
    a = torch.randn((grid.n_cells, 1), generator=rng, dtype=p.dtype)*100
    above = torch.ones_like(tv, dtype=torch.bool)
    above[0, 0] = False
    tv[0, 0] = 0.
    t0, sigma = 270., torch.full_like(p, 25.)
    phi = a + RD*(tv @ h.T)
    acc, complete = op.acceleration(phi, above)
    div = divergence(w, complete, op, area)
    torch.testing.assert_close(area @ div, torch.zeros_like(m), atol=1e-19, rtol=0)
    da, dtv = rates(div, h, m, t0, sigma)
    kinetic = (area[:, None] * m * (w*acc).sum(-1)).sum()
    potential = (area[:, None] * (a*da/(RD*t0))).sum()
    potential += (area[:, None]*m*RD*tv*dtv/sigma).sum()
    torch.testing.assert_close(kinetic, -potential, rtol=1e-10, atol=1e-15)
    args = (phi, above, above, op, area, torch.zeros_like(area), h, m, (t0, sigma))
    v, aa, tt = waves(w*0, *args, 48)
    assert tt[0, 0] == 0
    assert v.abs().max() > .001
    initial = (area[:, None]*a.square()/(RD*t0)).sum() + (area[:, None]*m*RD*tv.square()/sigma).sum()
    final = (area[:, None]*(a+aa).square()/(RD*t0)).sum()
    final += (area[:, None]*m*((v*v).sum(-1)+RD*(tv+tt).square()/sigma)).sum()
    assert abs(final/initial-1) < 1e-3


def test_equatorial_rest_and_unforced_rotation_without_divergence():
    class Constant:
        neighbours = torch.tensor([[0], [1]])
        weights = torch.zeros((2, 2, 1), dtype=torch.float64)

        def acceleration(self, phi, above):
            return torch.zeros((*phi.shape, 2), dtype=phi.dtype), above

    from global_weather.direct_wind_momentum import forced_coriolis

    p = torch.tensor([1e5, 5.e4], dtype=torch.float64)
    wind = torch.ones((2, 2, 2), dtype=p.dtype)
    valid = torch.ones((2, 2), dtype=torch.bool)
    f = torch.tensor([0., -1e-4], dtype=p.dtype)
    final, a, tv = waves(wind, wind[..., 0], valid, valid, Constant(), torch.ones_like(p), f,
                          *quadrature(p), (270., torch.ones_like(p)), 48)
    torch.testing.assert_close(final, forced_coriolis(wind, 0*wind, f))
    assert a.abs().sum() == 0 and tv.abs().sum() == 0
