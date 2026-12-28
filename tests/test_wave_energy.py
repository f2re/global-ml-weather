"""Known-pressure work, masks and divergence control on synthetic columns."""
import json

import numpy as np
import pytest
import torch

from global_weather.direct_wind_momentum import IsobaricGradient, forced_coriolis
from global_weather.grid import build_grid, latlon
from global_weather.hydrostatic_adjustment import quadrature, waves
from global_weather.wave_energy import dissipate, integrate


def setup_wave():
    grid = build_grid(0)
    lon = np.deg2rad(latlon(grid.xyz)[:, 1])
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    basis = np.stack([east, np.cross(grid.xyz, east)], 1)
    op = IsobaricGradient(grid, basis, dtype=torch.float64, device='cpu')
    p = torch.tensor([1.e5, 5.e4, 1.e4], dtype=torch.float64)
    h, m = quadrature(p)
    area = torch.as_tensor(grid.areas_m2, dtype=p.dtype)
    phi = torch.arange(grid.n_cells, dtype=p.dtype)[:, None] * p[None] / 1.e3
    mask = torch.ones_like(phi, dtype=torch.bool)
    mask[0, 0] = False
    f = torch.linspace(-1.e-4, 1.e-4, len(area), dtype=p.dtype)
    return (torch.zeros((*phi.shape, 2), dtype=p.dtype), phi, mask, mask, op, area, f,
            h, m, (p.new_tensor(270.), torch.full_like(p, 30.)), 12)


def test_original_path_closes_forced_rotation_and_traces_previous_work():
    args = setup_wave()
    ref = waves(*args)
    actual, previous, row = integrate(*args, controlled=False, previous=None, cell=1)
    for original, traced in zip(ref, actual, strict=True):
        torch.testing.assert_close(original, traced, rtol=0, atol=0)
    assert actual[0].abs().max() > .001
    assert row['global_jkg']['removed'] == 0
    assert row['top_jkg']['kinetic_residual'] == pytest.approx(0., abs=1.e-10)
    assert row['global_jkg']['carried_work'] == 0
    assert row['global_jkg']['mask_change'] == 0
    _, _, later = integrate(*args, controlled=True, previous=previous, cell=1)
    assert later['global_jkg']['removed'] > 0
    assert abs(later['global_jkg']['carried_work']) > 1.e-12
    assert abs(later['global_jkg']['kinetic_residual']) < 1.e-10
    assert len(later['top_path_jkg']) == 12
    json.dumps(later, allow_nan=False)


def test_dissipation_is_mass_nonincreasing_even_for_an_excessive_interval():
    w, phi, mask, _, op, area, *_ = setup_wave()
    _, support = op.acceleration(phi, mask)
    w[..., 0] = phi
    corrected = dissipate(w, support, mask, op, area, 1.e10)
    torch.testing.assert_close(corrected[~support], w[~support])
    delta = (area[:, None, None]*(corrected.square()-w.square())).sum((0, 2))
    assert (delta < 0).all()


def test_no_pressure_or_divergence_preserves_inertial_rotation():
    args = setup_wave()
    w, phi, _, _, op, _, f, *_ = args
    w.fill_(1.)
    phi.zero_()
    op.weights.zero_()
    result, _, row = integrate(*args, controlled=True, previous=None, cell=1)
    torch.testing.assert_close(result[0], forced_coriolis(w, torch.zeros_like(w), f))
    assert row['global_jkg']['removed'] == 0
