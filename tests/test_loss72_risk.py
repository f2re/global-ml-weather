"""Synthetic checks of the LOSS72 wind probability ablations."""
import json

import numpy as np
import pytest

from global_weather import high72_probability as reference
from scripts import loss72_risk as risk


def _block(year):
    issue = np.repeat(np.arange(8), 8)
    speed = np.tile([10., 18., 24., 26., 30., 31., 36., 44.], 8)
    return dict(u=speed, v=np.zeros_like(speed), pa=np.tile([1000., 25000., 50000., 70000.], 16),
                lat=np.where(issue % 2, 35., -42.), hours=np.tile([3., 3.1, 24., 72.], 16),
                year=np.full_like(issue, year), month=issue + 1, issue=issue, base=speed >= 30.,
                event=np.tile([False, False, False, True, False, True, False, True], 8))


def test_mixed_objective_gradient_and_focus():
    design = np.array([[1., 0.], [1., -1.], [1., 1.]])
    event = np.array([True, False, True])
    mass = np.array([.5, .3, .2])
    weight = np.array([6., 2., 2.])

    def objective(beta):
        return risk._mixed_objective(beta, design, event, mass, weight)

    assert objective(np.zeros(2))[0] == pytest.approx(np.log(2.) + .25*(mass @ weight))
    beta = np.array([-.25, .7])
    _, grad = objective(beta)
    assert np.isfinite(grad).all() and np.all(grad != 0.)
    approx = [(objective(beta+d)[0] - objective(beta-d)[0])/2.e-6 for d in 1.e-6*np.eye(2)]
    np.testing.assert_allclose(grad, approx, rtol=1.e-7, atol=1.e-9)
    loss, grad = objective(np.array([1000., -2000.]))
    assert np.isfinite(loss) and np.isfinite(grad).all()


@pytest.mark.parametrize("variant", risk.VARIANTS)
def test_issue_folds_inference_and_alert_guards(variant):
    train, val = _block(2021), _block(2025)
    model = json.loads(json.dumps(risk.fit(train, val, variant=variant), allow_nan=False))
    if variant == "bce":
        assert model == reference.fit(train, val)
    assert len(model["coefficients"]) == (49 if variant.startswith("expanded") else 25)
    assert model["calibration"]["issues_per_fold"] == [2]*4
    assert model["calibration"]["rows_per_fold"] == [16]*4
    features = {k: val[k] for k in reference.INPUTS}
    p = risk.predict(model, features)
    assert np.isfinite(p).all() and np.all((0. <= p) & (p <= 1.)) and p.std() > 0.
    np.testing.assert_array_equal(p, risk.predict(model, dict(val, event=~val["event"])))
    np.testing.assert_allclose(p[::3], risk.predict(model, {k: a[::3] for k, a in features.items()}))
    alert = p >= model["threshold"]
    assert alert.sum() == model["validation"]["alerts"]
    for h in reference.LEADS:
        observed = val["event"] & (3*np.ceil(val["hours"]/3) == h)
        assert (observed & alert).sum() >= (observed & val["base"]).sum()


def test_expanded_terms_and_validation_isolation():
    train, val = _block(2016), _block(2025)
    base = reference._features(train)
    expanded = risk._expand(base)
    np.testing.assert_array_equal(expanded[:, :25], base)
    # Verify the first and last new interactions from physical inputs.
    t = train["hours"]/72.
    np.testing.assert_allclose(expanded[:, 25], t*np.sin(np.deg2rad(train["lat"]))**2)
    np.testing.assert_allclose(expanded[:, -1], (train["u"]-30.)/15.*t*t)
    model = risk.fit(train, val, variant="expanded")
    changed = risk.fit(train, dict(val, event=~val["event"], base=~val["base"]), variant="expanded")
    for key in ("coefficients", "calibration", "balance"):
        assert changed[key] == model[key]
    with pytest.raises(ValueError, match="Invalid LOSS72"):
        risk.predict(dict(model, coefficients=model["coefficients"][:25]), val)
    with pytest.raises(ValueError):
        risk.predict(model, dict(val, u=np.full(len(val["u"]), np.nan)))


def test_reject_ineligible_years_and_empty_class():
    train, val = _block(2022), _block(2025)
    with pytest.raises(ValueError, match="variant"):
        risk.fit(train, val, variant="invalid")
    with pytest.raises(ValueError, match="held-out"):
        risk.fit(_block(2023), val)
    with pytest.raises(ValueError, match="validation"):
        risk.fit(train, _block(2026), variant="bce")
    with pytest.raises(ValueError, match="Both wind classes"):
        risk.fit(dict(train, event=np.zeros_like(train["event"])), val)
    with pytest.raises(ValueError, match="Insufficient training issues"):
        risk.fit(dict(train, issue=train["issue"] % 3), val)
