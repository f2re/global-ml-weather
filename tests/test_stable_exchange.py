"""Analytic STABLE72 interfaces and 72 h budget checks on a tiny sphere."""
import pytest
import torch

from global_weather.exchange_core import ExchangeCore
from global_weather.joint_forecast_physics import CP_DRY
from global_weather.profile_physics import RD
from global_weather.stable_exchange import StableCore, evolve, stability_fractions
from global_weather.vertical import PRESSURE_HPA
from scripts.exchange72_plots import _check_budget, _check_samples
from test_exchange72_train import fixture

K = PRESSURE_HPA.index(100)


def pair():
    profile = torch.zeros(1, 37, 5, dtype=torch.double)
    p = torch.tensor(PRESSURE_HPA, dtype=torch.double)
    theta = torch.full_like(p, 499.)
    theta[K+1:] = 501.
    profile[..., 0] = theta * (p/1000)**(RD/CP_DRY)
    profile[..., 4] = 25000*torch.arange(37)
    profile[:, K+1:, 2:4] = torch.tensor([12., 16.])
    return profile, torch.ones_like(profile[..., 0])


def test_richardson_ratio_and_virtual_temperature():
    x, m = pair()
    # Ri = (25000 * 2 / 500) / (12² + 16²) = 1/4.
    edge = stability_fractions(x, m)
    assert edge.shape == (1, 36)
    assert edge[0, K].item() == pytest.approx(.02)
    x[:, K+1, 1] = .004
    assert 0 < stability_fractions(x, m)[0, K] < .02
    x[:, K+1, 1] = 0
    x[:, K+1, 2:4] = 0
    assert stability_fractions(x, m)[0, K] == 0
    x[:, K+1, 0] *= .9
    assert stability_fractions(x, m)[0, K] == .04
    assert not stability_fractions(x, m, 0.).any()


@pytest.mark.parametrize('variable', range(5))
def test_missing_channel_closes_both_interfaces(variable):
    x, m = pair()
    x[:, K:, 2] = torch.arange(37-K)
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[:, K+1, variable] = False
    closed = stability_fractions(x, m, mask=mask)
    assert not closed[:, :K+2].any() and closed[0, K+2] > 0
    x[:, K+1, variable] = torch.nan
    assert torch.equal(stability_fractions(x, m), closed)


def test_mass_thickness_and_domain_boundaries():
    x, m = pair()
    x[..., 2] = torch.arange(37)
    assert not stability_fractions(x, m)[0, :K].any()
    m[:, K+1] = 0
    assert not stability_fractions(x, m)[0, K:K+2].any()
    x[:, K+3, 4] = x[:, K+2, 4] - 1
    assert stability_fractions(x, m)[0, K+2] == 0
    for cap in (True, -.01, .0401, float('nan')):
        with pytest.raises(ValueError):
            stability_fractions(x, m, cap)
    for level in (None, 125, 101, 99):
        with pytest.raises(ValueError):
            stability_fractions(x, m, upper_hpa=level)


def test_gate_uses_full_wind_at_issue_only():
    grid, shared, _, a, _ = fixture()
    core = StableCore(grid, shared, .04)
    a['background'] = a['background'].clone()
    a['background'][0, ..., 2:4] = -a['delta'][..., 2:4]
    assert not core.fractions(a).any()
    a['background'][0, :, K, 2] += 20.
    edges = core.fractions(a)
    assert (edges[:, K] > 0).all()
    a['background'][1:] = torch.nan
    assert torch.equal(edges, core.fractions(a))
    a['analysis_mask'] = torch.ones_like(a['delta'], dtype=torch.bool)
    a['analysis_mask'][:, K, 1] = False
    assert not core.fractions(a).any()


def test_exchange_regulation_gradients_and_budget_to_72h():
    grid, shared, _, a, _ = fixture()
    core = StableCore(grid, shared, .04)
    ref = ExchangeCore(grid, shared, 0., upper_hpa=100)
    ref.load_state_dict(core.state_dict())
    a['background'] = a['background'].clone()
    a['background'][0, :, K, 2] += 50.
    _, d, pre = core.advance(a['state'], a['delta'], a)
    _, baseline = ref.step(a['state'], a['delta'], a)
    assert torch.equal(pre, baseline[..., 2:4])
    assert torch.equal(d[:, :K], baseline[:, :K])
    assert torch.equal(d[..., [0, 1, 4]], baseline[..., [0, 1, 4]])
    assert not torch.equal(pre, d[..., 2:4])
    d[:, K:, 2:4].square().sum().backward()
    grad = core.dynamic.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    fields, budget = evolve(core, a)
    assert fields.shape == (25, grid.n_cells, 37, 6)
    _check_samples(budget, budget, .04)
    _check_budget(budget, .04)
    assert budget['exchange']['closed_level_max_change_ms'] == 0
    assert sum(budget['exchange']['dissipation_j']) > 0
