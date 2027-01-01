"""Synthetic contract tests for two conditional event classifiers."""
import json

import numpy as np
import pytest

from scripts.dual72_heads import EXTRA, FEATURES, WIDTH, predict, train


def sample():
    rows = {key: np.zeros(8) for key in EXTRA}
    rows.update(u=np.array([29., 30., 12., 31., 28., 18., 19., 34.]),
                v=np.array([0., 0., 0., 0., 0., 24., 0., 0.]),
                pa=np.array([70000., 70000., 85000., 30000., 70001., 70001., 10000., 10000.]),
                lat=np.arange(8.), month=np.full(8, 6), hours=np.arange(3., 27., 3.),
                year=np.full(8, 2012), issue=np.arange(8), base=np.zeros(8, bool),
                event=np.array([True, False, False, True, True, False, False, False]))
    return rows


def test_conditional_support_and_json_roundtrip():
    rows = sample()
    model = train(rows)
    assert model['width'] == 226 and model['ridge'] == .001
    detect, cancel = (model['heads'][name] for name in ('detect', 'cancel'))
    for head, events, positives in ((detect, 2, 2), (cancel, 1, 3)):
        support = head['support']
        assert (support['n'], support['events'], support['positives']) == (4, events, positives)
        assert sum(r['n'] for r in support['layers'].values()) == 4
        trace = head['trace']
        assert trace['converged'] and trace['first_grad'] > 0 and trace['last'] < trace['first']
    assert detect['support']['layers']['p_gt_700']['n'] == 2
    assert cancel['support']['layers']['p_gt_700']['n'] == 1
    restored = json.loads(json.dumps(model, allow_nan=False))
    issued = {k: rows[k] for k in FEATURES}
    p = predict(restored, issued)
    assert p.shape == (8,) and np.all((0. <= p) & (p <= 1.))
    np.testing.assert_array_equal(p, predict(model, dict(rows, event=~rows['event'], base=~rows['base'])))
    # Forecast batches may contain only one side.
    np.testing.assert_array_equal(p[1::2], predict(model, {k: v[1::2] for k, v in issued.items()}))


def test_speed_boundary_lower_interactions_and_cancel_complement():
    rows = sample()
    model = train(rows)
    for key, intercept in [('detect', 2.), ('cancel', 3.)]:
        beta = np.zeros(WIDTH)
        beta[0] = np.log(intercept)
        beta[WIDTH//2] = np.log(2.)
        model['heads'][key]['coefficients'] = beta.tolist()
    # Both (30, 0) and (18, 24) are alarms. Only p > 70000 Pa gets the deviation.
    np.testing.assert_allclose(predict(model, rows), [2/3, 1/4, 4/5, 1/4, 4/5, 1/7, 2/3, 1/4])
    model['heads']['detect'], model['heads']['cancel'] = model['heads']['cancel'], model['heads']['detect']
    with pytest.raises(ValueError, match='target'):
        predict(model, rows)


def test_no_cross_head_supervision_or_class_rebalancing():
    rows = sample()
    # Equal predictors within each side. The unpenalized intercept must
    # reproduce the empirical event frequency, including the cancel side.
    for k in FEATURES:
        rows[k][:] = rows[k][0]
    rows['u'][1::2] = 30.
    rows['event'][0] = False
    model = train(rows)
    np.testing.assert_allclose(predict(model, rows), .25, atol=1.e-4)
    rows['event'][1::2] = ~rows['event'][1::2]
    changed = train(rows)
    np.testing.assert_allclose(predict(changed, rows)[1::2], .75, atol=1.e-4)
    assert model['heads']['detect'] == changed['heads']['detect']


def test_reject_missing_or_invalid_training_and_issued_data():
    rows = sample()
    model = train(rows)
    for invalid in (dict(base=~rows['base']), dict(year=np.full(8, 2013)), dict(year=np.full(8, 2017)),
                    dict(issue=-np.ones(8)), dict(event=np.ma.masked_all(8, bool)),
                    dict(event=np.zeros(8, bool)), dict(u=np.ones(8))):
        with pytest.raises(ValueError):
            train(dict(rows, **invalid))
    for invalid in (dict(pa=np.zeros(8)), dict(u=np.ones(7)), dict(n2=np.ma.masked_all(8)),
                    dict(hours=np.full(8, np.nan)), dict(du0=np.ones((8, 1)))):
        with pytest.raises(ValueError):
            predict(model, dict(rows, **invalid))
    model['heads']['cancel']['coefficients'][0] = float('nan')
    with pytest.raises(ValueError):
        predict(model, rows)
