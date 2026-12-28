import numpy as np
import pytest
import torch

from global_weather.direct_wind_momentum import STEP_SECONDS, forced_coriolis
from global_weather.profile_physics import EPSILON, RD
from scripts.cold_attribution import (
    accelerations, common_stencils, diagnose, hydro_error, rotation,
)


def test_rotation_matches_direct_step_in_both_hemispheres_and_at_equator():
    f = np.array([1.e-4, 0., -1.e-4])
    r, b = rotation(f)
    wind = torch.tensor([[[4., 5.]]] * 3, dtype=torch.float64)
    a = torch.tensor([[[.001, -.002]]] * 3, dtype=torch.float64)
    expected = forced_coriolis(wind, a, torch.from_numpy(f)).numpy()[:, 0]
    np.testing.assert_allclose(r*(4+5j) + b*(.001-.002j), expected[:, 0] + 1j*expected[:, 1])


def test_thermal_and_humidity_split_excludes_holes_and_exposes_hydro_error():
    p = np.array([100000., 90000., 80000., 70000.])
    neighbours = np.array([[1], [0]])
    mask = np.ones((2, 4), bool)
    mask[1, 1] = False
    keep = common_stencils(mask, neighbours)
    np.testing.assert_array_equal(keep, [[False, False, True, True]]*2)
    with pytest.raises(ValueError, match='continuously'):
        common_stencils(~mask, neighbours)
    x = np.zeros((2, 4, 5))
    x[1, 1] = np.nan
    x[:, 2:, 0] = [[280.], [282.]]
    x[:, 2:, 1] = [[.007], [.009]]
    x[:, 2, 4] = [0., 10.]
    c = 1/EPSILON - 1
    scale = RD * np.log(p[2] / p[3])
    x[:, 3, 4] = x[:, 2, 4] + scale * x[:, 2, 0] * (1+c*x[:, 2, 1])
    assert hydro_error(x, p, keep) < 1e-9
    x[1, 3, 4] += 3
    assert hydro_error(x, p, keep) == pytest.approx(3.)
    terms = accelerations(x, p, neighbours, np.array([[1j], [-1j]]), keep)
    np.testing.assert_allclose(terms['anchor'][:, 3], -10j)
    np.testing.assert_allclose(terms['humidity'][:, 3], -1j*scale*281*c*.002)
    np.testing.assert_allclose(terms['temperature'][:, 3], -1j*scale*2*(1+c*.008))
    np.testing.assert_allclose(terms['hydro_error'][:, 3], -3j)
    np.testing.assert_array_equal(sum(terms.values())[:, :2], 0)


def test_own_layer_error_includes_layers_outside_common_stencil_but_not_holes():
    p = np.array([100000., 90000., 80000., 70000.])
    x = np.zeros((2, 2, 4, 6))
    x[..., 0] = 270.
    x[..., 4] = 270.*RD*np.log(p[0]/p)
    x[0, 1, 1] = np.nan
    x[1, 1, 0, 4] += 4
    neighbours = np.array([[1], [0]])
    keep = common_stencils(np.isfinite(x[..., :5]).all(axis=(0, 3)), neighbours)
    result = diagnose(x, keep, neighbours, np.array([[1.e-5], [-1.e-5]]),
                      np.zeros(2), np.ones(2), np.zeros((2, 2)), p)
    np.testing.assert_allclose(result['max_layer_hydro_error_m2_s2'], [0., 0.], atol=1.e-9)
    np.testing.assert_allclose(result['own_max_layer_hydro_error_m2_s2'], [0., 4.], atol=1.e-9)


def test_72_hour_forcing_uses_left_endpoint_and_separates_frozen_component():
    p = np.array([90000., 80000.])
    x = np.zeros((25, 2, 2, 6))
    x[..., 0] = 270.
    x[..., 1, 4] = 270.*RD*np.log(p[0]/p[1])
    x[0, 1, :, 4] += 10.
    x[1:, 1, :, 4] += 20.
    x[-1, 1, :, 4] += 1.e4  # +72 field cannot influence an earlier interval
    impulse = -10. * STEP_SECONDS / 100000.
    x[1:, :, :, 2] = (impulse * np.arange(1, 48, 2))[:, None, None]
    result = diagnose(x, np.ones((2, 2), bool), np.array([[1], [0]]),
                      np.array([[1.e-5], [-1.e-5]]), np.zeros(2), np.ones(2),
                      np.zeros((2, 2)), p)
    for lead in (3, 24, 48, 72):
        step = lead // 3
        row = result['by_lead'][str(lead)]
        assert row['global_common']['n'] == 4
        assert row['global_common']['rms_ms']['other'] < 1e-10
        vector = row['peak']['uv_ms']
        np.testing.assert_allclose(vector['fixed_pg'], [impulse*step, 0.])
        np.testing.assert_allclose(vector['changing_pg'], [impulse*(step-1), 0.])


def test_frozen_impulse_is_independent_of_evolving_output_phi():
    p = np.array([100000., 90000.])
    x = np.zeros((9, 2, 2, 6))
    x[..., 0] = 270.
    x[..., 4] = 270.*RD*np.log(p[0]/p)
    x[1:, 1, :, 4] += 100.
    args = (x, np.ones((2, 2), dtype=bool), np.array([[1], [0]]),
            np.array([[1.e-5], [-1.e-5]]), np.zeros(2), np.ones(2), np.zeros((2, 2)), p)
    for frozen in (False, True):
        data = diagnose(*args, frozen=frozen)['by_lead']['24']['global_common']['rms_ms']
        assert data['changing_pg'] == pytest.approx(0. if frozen else .001*10800*7)
        assert data['total_pg'] == data['other']


def test_engineering_screen_checks_every_frame_and_own_maximum():
    from scripts.cold_report import screen, changes
    x = np.zeros((25, 2, 4, 6))
    y = x.copy()
    x[0, 0, 0, 2] = y[1, 0, 0, 3] = np.nan
    assert changes(x, y)['gained'][:2] == [1, 0]
    assert changes(x, y)['lost'][:2] == [0, 1]
    assert screen([150]*25, [80]*25, [.19]*25)
    assert not screen([151]+[80]*24, [80]*25, [.19]*25)
    assert not screen([120]*25, [80]*25, [.2]+[.19]*24)
    with pytest.raises(ValueError):
        screen([80]*25, [80]*25, [None]*25)


def test_step_sensitivity_keeps_extremes_outside_paired_cells():
    from scripts.cold_report import step_sensitivity
    fields = np.zeros((1, 2, 1, 6))
    fine = fields.copy()
    fine[0, 0, 0, 2:4] = [3., 4.]
    fine[0, 1, 0, 2] = np.nan
    fields[0, 1, 0, 2] = 100.
    delta = step_sensitivity(fields, fine)
    assert delta["n"] == [1]
    assert delta["rms_ms"] == [5.]
    assert delta["peak_difference_ms"] == [95.]
