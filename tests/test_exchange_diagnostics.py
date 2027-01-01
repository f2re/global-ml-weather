import json

import pytest
import torch

from global_weather.exchange_diagnostics import exchange_diagnostics
from global_weather.flow_energy import diagnostics
from global_weather.interlevel_energy import interlevel
from global_weather.joint_forecast_physics import G0


def rollout(mass, initial, fraction=.04):
    winds = [initial]
    for _ in range(24):
        winds.append(interlevel(winds[-1], mass, fraction))
    return winds


def test_isolated_pair_exact_finite_step_work_and_dissipation():
    mass = torch.zeros(1, 37, dtype=torch.double)
    mass[0, 0], mass[0, 1] = G0, 3 * G0
    initial = torch.full((1, 37, 2), torch.nan, dtype=torch.double)
    initial[0, 0], initial[0, 1] = 1., -1.
    winds = rollout(mass, initial)
    result = exchange_diagnostics(mass, winds, winds[:-1], .04)
    info = result['exchange']
    assert result['checked_steps'] == 24
    assert info['hours'] == list(range(3, 73, 3))
    assert info['max_relative_column_momentum_error'] < 1e-14
    for i, (work, loss) in enumerate(zip(info['work_j'], info['dissipation_j'], strict=True)):
        # Reduced mass 3/4 kg and initial squared shear 8 m²/s².
        assert work == pytest.approx(.04 * .75 * 8 * .96**(2*i))
        assert loss == pytest.approx(work * (1 - .04 / 2))
    assert sum(info['net_level_change_j']) == pytest.approx(-sum(info['dissipation_j']))
    json.dumps(result, allow_nan=False)


def test_layer_activation_requires_nonzero_input_and_open_path():
    mass = torch.ones(2, 37)
    initial = torch.zeros(2, 37, 2)
    initial[0, -5] = 10
    winds = rollout(mass, initial)
    with pytest.raises(FloatingPointError, match=r'\+3 h, 10 hPa'):
        diagnostics(mass, winds)
    info = exchange_diagnostics(mass, winds, winds[:-1], .04)['exchange']
    assert info['first_active_h'] == {'5': 3, '3': 6, '2': 9, '1': 12}
    mass[0, -3] = 0
    winds = rollout(mass, initial)
    info = exchange_diagnostics(mass, winds, winds[:-1], .04)['exchange']
    assert info['first_active_h'] == {'5': 3, '3': None, '2': None, '1': None}


def test_float32_subnormal_front_requires_exact_rounded_value():
    mass = torch.ones(1, 37)
    initial = torch.zeros(1, 37, 2)
    initial[0, 32, 0] = 10.
    winds = rollout(mass, initial)
    # Layer 8 is reached from layer 9 for the first time at +72 h.
    exact = winds[23][0, 9, 0].double() * .02
    actual = winds[24][0, 8, 0]
    assert 0 < actual < torch.finfo(torch.float32).tiny
    assert actual == exact.float()
    exchange_diagnostics(mass, winds, winds[:-1], .04)
    actual.copy_(torch.nextafter(actual, torch.zeros_like(actual)))
    with pytest.raises(FloatingPointError, match=r'impulse.*\+72 h'):
        exchange_diagnostics(mass, winds, winds[:-1], .04)


def test_zero_transfer_keeps_flow72_budget():
    winds = torch.zeros(25, 2, 37, 2)
    mass = torch.ones(2, 37)
    record = exchange_diagnostics(mass, winds, winds[:-1], 0)
    assert record.pop('exchange')['dissipation_j'] == [0.]*24
    assert record == diagnostics(mass, winds)
    winds[2:, 0, 7] = 1e-15
    with pytest.raises(FloatingPointError, match='825 hPa'):
        exchange_diagnostics(mass, winds, winds[:-1], 0)


def test_growth_before_exchange_rejected_even_if_total_falls():
    mass = torch.ones(1, 37)
    winds = torch.ones(25, 1, 37, 2)
    winds[3:] *= .5
    projected = winds[1:].clone()
    projected[2, :, 1] = 1.1
    with pytest.raises(FloatingPointError, match=r'Regulator.*\+9 h, 975 hPa'):
        exchange_diagnostics(mass, winds, projected, .04)


def test_hidden_interior_impulse_and_nonfinite_or_missing_evidence_rejected():
    mass = torch.ones(2, 37)
    winds = torch.ones(25, 2, 37, 2)
    projected = winds[1:].clone()
    winds[7, 0, 5, 0] = -1.
    with pytest.raises(FloatingPointError, match=r'impulse.*\+21 h'):
        exchange_diagnostics(mass, winds, projected, .04)
    winds[7, 0, 5, 0] = 1.
    projected[5, 0, 4, 1] = torch.nan
    with pytest.raises(FloatingPointError, match='Nonfinite'):
        exchange_diagnostics(mass, winds, projected, .04)
    with pytest.raises(ValueError, match='24'):
        exchange_diagnostics(mass, winds, projected[1:], .04)
    with pytest.raises(ValueError, match='aligned'):
        exchange_diagnostics(mass, winds, projected[:, :1], .04)
    with pytest.raises(ValueError, match='fraction'):
        exchange_diagnostics(mass, winds, projected, .6)


def test_mixed_areas_large_weight_range_and_global_growth_guard():
    rng = torch.Generator().manual_seed(461)
    mass = torch.exp(torch.randn(6, 37, generator=rng, dtype=torch.double)) * 1e14
    initial = torch.randn(6, 37, 2, generator=rng)
    winds = rollout(mass, initial)
    result = exchange_diagnostics(mass, winds, winds[:-1], .04)
    assert result['total_fraction'][-1] < 1.
    winds[21] = winds[21] * 2.
    with pytest.raises(FloatingPointError, match=r'Total.*\+63 h'):
        exchange_diagnostics(mass, winds, winds[:-1], .04)
