import json
import math

import pytest
import torch

from global_weather.flow_energy import diagnostics
from global_weather.joint_forecast_physics import G0
from global_weather.vertical import PRESSURE_HPA


def test_decay_energy_matches_analytic_solution_by_pressure():
    mass = torch.zeros((2, 37), dtype=torch.float64)
    mass[0, :2] = torch.tensor([1., 2.])
    mass[1, 1] = 3.
    initial = torch.zeros((2, 37, 2), dtype=torch.float64)
    initial[0, 0] = torch.tensor([3., 4.])
    initial[0, 1, 0] = 2.
    initial[1, 1, 1] = -1.
    initial[mass == 0] = torch.nan
    initial.requires_grad_()
    result = diagnostics(mass, [initial * math.exp(-3*i/18) for i in range(25)])
    assert result['pressure_hpa'] == list(PRESSURE_HPA)
    assert result['hours'] == [0, 6, 24, 48, 72]
    assert result['checked_steps'] == 24
    assert result['max_step_excess_j'] == 0
    assert result['supported_cells'] == [1, 2] + [0]*35
    for i, h in enumerate(result['hours']):
        fraction = math.exp(-2*h/18)
        assert result['total_fraction'][i] == pytest.approx(fraction)
        assert result['total_j'][i] == pytest.approx(36*fraction/(2*G0))
        assert result['level_j'][i][:2] == pytest.approx([25*fraction/(2*G0), 11*fraction/(2*G0)])
        assert result['level_fraction'][i][:2] == pytest.approx([fraction]*2)
        assert result['level_fraction'][i][2:] == [None]*35
        assert result['alignment_to_initial'][i][:2] == pytest.approx([1., 1.])
        assert result['total_alignment'][i] == pytest.approx(1.)
    json.dumps(result, allow_nan=False)


def test_rotation_and_reversal_can_preserve_anomaly_energy():
    mass = torch.ones(1, 37)
    fields = torch.zeros(25, 1, 37, 2)
    fields[:2, ..., 0] = 4.
    fields[2:8, ..., 1] = 4.
    fields[8:, ..., 0] = -4.
    result = diagnostics(mass, fields)
    assert result['total_fraction'] == pytest.approx([1.]*5)
    assert result['total_alignment'] == pytest.approx([1., 0., -1., -1., -1.])
    assert result['alignment_to_initial'][1] == pytest.approx([0.]*37)


def test_intermediate_level_growth_fails_even_when_total_energy_falls():
    fields = torch.ones(25, 1, 37, 2)
    fields[1:] *= .5
    fields[3:] *= .5
    fields[3, :, 1] = .6  # +9 h, below the initial energy but above +6 h.
    with pytest.raises(FloatingPointError, match=r'\+9 h, 975 hPa'):
        diagnostics(torch.ones(1, 37), fields)


def test_zero_budget_is_undefined_and_cannot_regenerate():
    mass = torch.ones(1, 37)
    winds = torch.zeros(25, 1, 37, 2)
    result = diagnostics(mass, winds)
    assert result['total_j'] == [0.]*5
    assert result['total_fraction'] == [None]*5
    assert result['total_alignment'] == [None]*5
    assert result['level_fraction'][0] == [None]*37
    json.dumps(result, allow_nan=False)
    winds[-1, 0, -1, 1] = 1e-12
    with pytest.raises(FloatingPointError, match=r'\+72 h, 1 hPa'):
        diagnostics(mass, winds)


@pytest.mark.parametrize('weight', [0., -1., math.nan, math.inf])
def test_missing_or_invalid_support(weight):
    with pytest.raises(ValueError, match='area'):
        diagnostics(torch.full((1, 37), weight), torch.zeros(25, 1, 37, 2))


def test_reject_wrong_horizon_shape_and_nonfinite_supported_wind():
    mass = torch.ones(1, 37)
    winds = torch.ones(25, 1, 37, 2)
    with pytest.raises(ValueError, match='25'):
        diagnostics(mass, winds[:-1])
    with pytest.raises(ValueError, match='aligned'):
        diagnostics(mass, winds[..., :1])
    with pytest.raises(ValueError, match='37'):
        diagnostics(mass[:, :-1], winds[:, :, :-1])
    winds[1, 0, -1, 0] = torch.nan
    with pytest.raises(FloatingPointError, match='Nonfinite'):
        diagnostics(mass, winds)
