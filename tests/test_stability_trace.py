import numpy as np
import pytest
import torch

from scripts.stability_check import compare, effects
from global_weather.station_localization import localized_update
from scripts.stability_trace import excess_pressure_step, remove_initial_imbalance


def test_pressure_projection_preserves_rotation_and_geostrophy():
    w = torch.tensor([[3., 4.], [3., 4.], [0., 0.]])
    rotated = torch.tensor([[4., -3.], [4., -3.], [0., 0.]])
    physical = torch.tensor([[4., -3.], [3., 4.], [2., -1.]])
    change = excess_pressure_step(w, rotated, physical)
    assert torch.equal(change[:2], torch.zeros_like(w[:2]))
    # A limiting counterexample: real acceleration from rest is also removed.
    assert torch.equal(change[2], physical[2])


def test_initial_balance_preserves_stationary_wind_and_keeps_missing_stencils():
    w = torch.tensor([[5., -2.], [2., 3.], [-1., 3.]])
    impulse = torch.tensor([[1., 3.], [2., 2.], [-2., 5.]])
    keep = torch.tensor([True, True, False])
    before = torch.tensor([True, False, True])
    initial = (impulse, before)
    original = w + impulse
    got = remove_initial_imbalance(original, torch.ones_like(w, dtype=torch.bool), keep, initial)
    assert torch.equal(got[0], w[0])
    assert torch.equal(got[1:], original[1:])


def test_localization_removes_only_unweighted_drift():
    h = torch.tensor([[1.], [2.], [3.]])
    w = torch.tensor([[0.], [.25], [1.]])
    x = w * 4
    # Signals enter already attenuated. Only the autonomous motion is tapered.
    def cell(signal, state):
        return signal + state * .5

    y = localized_update(cell, x, h, w)
    torch.testing.assert_close(y, h + w * (4 - .5*h))
    assert torch.equal(y[0], h[0])
    assert torch.equal(y[2], cell(x, h)[2])


def test_pg_effects_intersect_masks_and_close_pressure_budget():
    a = np.array([[1., 0], [0, 1], [100, 100]])
    trace = dict(M11=a, repeat=a, M10=a*.75, M01=a*.25, M00=a*0, L0=a*.75,
                 physical=a*.75, rotated=a*0, increment=a*.25,
                 anchor=a*.5, thickness=a*.25, pg=np.ones(3, bool))
    for name in ('M11', 'M10', 'M01', 'M00', 'L0', 'repeat'):
        trace['valid_' + name] = np.ones_like(a, dtype=bool)
    trace['valid_M01'][2, 0] = False
    got = effects(trace)
    assert got['n'] == 2
    assert got['projection'] == pytest.approx(1/3)
    assert got['explicit']['rms'] == .75
    assert got['column_error']['maximum'] == 0
    trace['pg'][:] = False
    with pytest.raises(ValueError):
        effects(trace)


def test_noninterference_check_is_on_all_cells():
    fields = np.zeros((2, 5, 37, 6))
    other = fields.copy()
    other[1, 4, 36, 3] = 2
    assert compare(fields, other)['v']['above'] == 1
    other[1, 4, 36, 3] = np.nan
    with pytest.raises(ValueError):
        compare(fields, other)
