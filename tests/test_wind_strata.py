"""Synthetic checks of the validation-only FAR and pressure-proxy guards."""
import json

import numpy as np
import pytest

from global_weather.wind_strata import fit, predict


def _sample(n=20):
    return [np.full(n, .5), np.full(n, 30.), np.full(n, 3),
            np.full(n, 1), np.full(n, 25000.), np.arange(n) < n-1]


@pytest.mark.parametrize('stratified', [True, False])
def test_exact_five_points_round_trip_and_unsupported_lead(stratified):
    p, speed, lead, month, pa, y = _sample()
    p[y], p[~y] = .95, .05
    args = p, speed, lead, month, pa
    model = json.loads(json.dumps(fit(*args, y, stratified=stratified), allow_nan=False))
    assert len(model['policy']) == 24
    rule = model['policy']['3']
    assert rule['status'] == 'selected' and rule['hits'] == rule['reference_hits'] == 19
    assert rule['alerts'] == 19 and rule['reference_alerts'] == 20
    assert model['policy']['72']['status'] == 'undefined'
    calibrated, alerts = predict(model, *args)
    np.testing.assert_array_equal(alerts, y)
    assert model['brier'] == pytest.approx(np.mean((calibrated-y)**2))
    lead[:] = 72
    _, alerts = predict(model, *args)
    np.testing.assert_array_equal(alerts, speed >= 30.)


def test_no_pass_when_five_points_unattainable():
    data = _sample(21)
    data[0][:] = data[-1]
    model = fit(*data, stratified=True)
    assert model['policy']['3']['status'] == 'infeasible'
    assert predict(model, *data[:-1])[1].all()


def test_upper_hits_cannot_be_swapped_for_lower_hits():
    p, speed, lead, month, pa, y = _sample(40)
    pa[:12] = 3000.
    y[20:30], speed[30:] = False, 20.
    p[1:20], p[30:], p[0] = .99, .99, .01
    # Removing the upper hit at row 0 increases pooled precision and recall.
    model = fit(p, speed, lead, month, pa, y, stratified=False)
    rule = model['policy']['3']
    assert rule['status'] == 'selected'
    assert rule['retain_upper'] and rule['upper_hits'] == rule['upper_reference_hits'] == 12
    _, alerts = predict(model, p, speed, lead, month, pa)
    assert alerts[:12].all() and not alerts[20:30].any()


def test_sparse_upper_rule_retains_existing_warnings_even_when_false():
    p, speed, lead, month, pa, y = _sample(40)
    y[20:] = False
    p[:] = y
    pa[-1] = 3000.
    args = p, speed, lead, month, pa
    model = fit(*args, y, stratified=True)
    assert model['policy']['3']['status'] == 'selected'
    alerts = predict(model, *args)[1]
    assert alerts[-1] and not alerts[-2] and alerts.sum() == 21


def test_strata_share_parent_and_respect_day_pressure_and_season_boundaries():
    p, speed, lead, month, pa, y = _sample(400)
    y[:] = np.arange(400) >= 200
    month[:200], pa[:], lead[:] = 3, 10000, 24
    model = fit(p, speed, lead, month, pa, y, stratified=True)
    x = [np.full(6,.5), np.full(6,30.), [24,24,24,24,24,27],
         [12,2,3,6,1,1], [10000,10000,10000,10000,10001,10000]]
    c, _ = predict(model, *x)
    assert c[0] == c[1] and c[2] < c[3] < c[0]
    assert c[3] == c[4] == c[5] == .5
    assert [len(g['shift']) for g in model['calibration']] == [1, 3, 12, 48]
    baseline = fit(p, speed, lead, month, pa, y, stratified=False)
    np.testing.assert_allclose(predict(baseline,*x)[0], .5)


def test_missing_events_and_low_support_preserve_reference():
    data = _sample(10)
    assert fit(*data, stratified=False)['policy']['3']['status'] == 'sparse'
    data[-1][:] = False
    data[0][0], data[0][1] = 0., 1.
    model = fit(*data, stratified=True)
    assert model['policy']['3']['status'] == 'undefined'
    calibrated, alerts = predict(model, *data[:-1])
    assert calibrated[0] == 0. and calibrated[1] == 1.
    np.testing.assert_array_equal(alerts, data[1] >= 30.)


@pytest.mark.parametrize('index,value', [(0, -1), (0, np.inf), (1, -1), (2, 0),
                                          (2, 4), (3, 13), (4, 99), (4, 100001), (5, 2)])
def test_invalid_validation_inputs(index, value):
    data = [a.astype(float) for a in _sample()]
    data[index][0] = value
    with pytest.raises(ValueError):
        fit(*data, stratified=True)


def test_reject_incompatible_policy_and_table():
    data = _sample()
    model = fit(*data, stratified=True)
    model['calibration'][-1]['shift'][0] = np.nan
    with pytest.raises(ValueError):
        predict(model, *data[:-1])
    model = fit(*data, stratified=False)
    model['policy']['3']['status'] = 'unknown'
    with pytest.raises(ValueError):
        predict(model, *data[:-1])
