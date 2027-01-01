from datetime import datetime, timezone

import numpy as np
import pytest
from scipy.special import expit

from scripts.recal72_calibrate import apply, design, estimate, objective, phase, training_angles


def test_utc_phase_and_missing_nodes():
    p = np.array([[.1, .9], [np.nan, .5]])
    start = '2024-01-01T03:00:00+03:00'
    assert phase(start) == 0.
    assert phase('2024-07-02T00:00:00Z') == pytest.approx(np.pi)
    np.testing.assert_allclose(apply(p, start, [0., 1.]), p)
    corrected = apply(p, start, [0., 1., 0., .4, .2, .3])
    assert corrected[1, 1] == pytest.approx(expit(.4))
    assert np.array_equal(np.isnan(p), np.isnan(corrected))
    with pytest.raises(ValueError, match='Timezone'):
        apply(p, datetime(2024, 1, 1), [0., 1.])


@pytest.mark.parametrize('coeffs', [[.2], [0., np.inf], [1., -1.], [0., 1., .3, .1, .8, .8]])
def test_reject_invalid_or_seasonally_reversed_calibration(coeffs):
    with pytest.raises(ValueError):
        apply(np.array([.5]), '2024-01-01T00:00:00Z', coeffs)


@pytest.mark.parametrize('width', [2, 6])
def test_interpolated_bce_gradient_and_inference(width):
    rng = np.random.default_rng(461)
    p = rng.uniform(.01, .99, size=(12, 12))
    w = rng.random(p.shape)
    w[:, 0] = 0.
    w /= w.sum(1, keepdims=True)
    times = [datetime(2020, m, 15, 6, tzinfo=timezone.utc) for m in range(1, 13)]
    x = design(p, [phase(t) for t in times])[:, :width]
    b = np.array([.1, .8, -.2, .15, .05, -.1])[:width]
    y = np.tile([False, True], 6)
    args = x, w, np.where(y, 1., -1.)
    value, grad = objective(b, *args)
    nodes = np.stack([apply(row, t, b) for row, t in zip(p, times)])
    q = (w*nodes).sum(1)
    distance = b.copy()
    distance[1] -= 1.
    assert value == pytest.approx(-np.log(np.where(y, q, 1.-q)).mean() + .0005*(distance @ distance))
    delta = np.eye(width)*1.e-6
    numeric = [(objective(b+d, *args)[0]-objective(b-d, *args)[0])/2.e-6 for d in delta]
    np.testing.assert_allclose(grad, numeric, atol=1.e-8)


def test_fit_corrects_synthetic_seasonal_offset():
    angles = np.repeat([0., np.pi], 10)
    w = np.full((20, 2), .5)
    x = design(w, angles)
    y = np.array([True]*8 + [False]*10 + [True]*2)
    b, trace = estimate(x, w, y)
    assert trace['loss'][-1] < trace['loss'][0]
    assert apply(.5, '2024-01-01T00:00:00Z', b) > .75
    assert apply(.5, '2024-07-02T00:00:00Z', b) < .25
    with pytest.raises(ValueError, match='both wind classes'):
        estimate(x, w, np.ones_like(y))


def test_reject_calendar_substitution():
    dates = [datetime(y, m, 15, 6, tzinfo=timezone.utc)
             for y in range(2005, 2023) for m in (1, 4, 7, 10)]
    manifest = [dict(issue=t.isoformat(), pairs=1, events=0) for t in dates]
    data = dict(issue=np.arange(72), event=np.zeros(72, dtype=bool),
                year=np.array([t.year for t in dates]), month=np.array([t.month for t in dates]))
    np.testing.assert_allclose(training_angles(data, manifest), [phase(t) for t in dates])
    data['year'][0] = 2025
    with pytest.raises(ValueError, match='dates'):
        training_angles(data, manifest)
    manifest[0]['issue'] = '2025-01-15T06:00:00Z'
    with pytest.raises(ValueError, match='calendar'):
        training_angles(data, manifest)
