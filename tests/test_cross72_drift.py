"""Analytic factor allocation, common quadrature and 72 h replay controls."""
import numpy as np
import pytest
import torch

from global_weather.stable_exchange import StableCore, evolve
from scripts.anomaly_train import params
from scripts.cross72_drift import STAGES, case_rows, effects, hybrid, increments, quadrature
from test_exchange72_train import fixture


def test_three_factor_order_average_with_interactions():
    old = {'change.weight': 0., 'change.bias': 0., 'dynamic.weight': 0.}
    new = dict.fromkeys(old, 1.)
    values = {}
    for i in range(8):
        w, b, r = hybrid(old, new, i).values()
        values[i] = 1+w+2*b+3*r+4*w*b+6*w*b*r
    result = effects(values)
    assert result['total'] == 16.
    assert result['shapley_weight'] == pytest.approx(5.)
    assert result['shapley_bias'] == pytest.approx(6.)
    assert result['shapley_rest'] == pytest.approx(5.)
    assert result['change_rest_interaction'] == 6.
    assert result['revert_weight'] == 5.
    assert result['revert_bias'] == 4.
    del values[2]
    with pytest.raises(ValueError):
        effects(values)


def test_distinct_area_and_mass_means_and_empty_mask():
    area = np.array([1., 3.])
    mass = area[:, None]*np.ones((2, 37))
    mass[:, 0] *= 2
    mass[0, 0] = 0
    mask = np.ones_like(mass, bool)
    mask[0, 1] = False
    q, labels = quadrature(area, mass, mask)
    assert labels[0]['cells_levels'] == 72
    np.testing.assert_allclose(q.sum(1), 1.)
    assert q[0, 37] == pytest.approx(3/(4*37-2))
    assert q[1, 37] == pytest.approx(6/(4*37-2+3))
    assert not q[:, :2].any()
    with pytest.raises(ValueError, match='Empty'):
        quadrature(area, mass, ~np.ones_like(mask))


@torch.no_grad()
def test_exact_endpoint_replay_and_rollback_of_u_bias_only():
    grid, shared, _, a, _ = fixture()
    core = StableCore(grid, shared, .04).eval()
    before = params(core)
    stable, _ = evolve(core, a)
    core.change.bias[2] += .1
    new, _ = evolve(core, a)
    # Thermal output is supplied by the same independent FLOW trajectory in both runs.
    new[..., [0, 1, 4]] = stable[..., [0, 1, 4]]
    after = params(core)
    rows = list(case_rows(core, a, grid.areas_m2, before, after, stable, new))
    assert len(rows) == 24*8
    assert any(r['total'] > 0 for r in rows)
    for row in rows:
        assert row['shapley_bias'] == pytest.approx(row['total'])
        assert row['revert_u_row'] == 0.
        assert row['revert_bias'] == 0.
        assert row['shapley_rest'] == 0.
        total = sum(row['cumulative_'+k] for k in STAGES)+row['decode_rounding']
        assert total == pytest.approx(row['total'])
    stable[12, 0, 3, 2] += 1.
    with pytest.raises(ValueError, match='Archived wind'):
        list(case_rows(core, a, grid.areas_m2, before, after, stable, new))


@torch.no_grad()
def test_stages_reject_wrong_energy_projection():
    grid, shared, _, a, _ = fixture()
    core = StableCore(grid, shared, .04).eval()
    state, after, reg = core.advance(a['state'], a['delta'], a)
    with pytest.raises(ValueError, match='projection'):
        increments(core, a, a['delta'], state, reg+1., after)
