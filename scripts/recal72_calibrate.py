"""Fit global and seasonal corrections of frozen STABLE72 wind probabilities.

The held-out status of the 72 historical issues applies to the auxiliary
physical core. The frozen STABLE72 classifier used these labels during fit.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from global_weather import high72_probability as ref
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.flow72_validate import revision
from scripts.grid72_fit import PLAN as GRID, grid_features
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stable72_issue import risk_receipt

PLAN = GRID.with_name('recal72.json')
EPS = 1.e-12
TERMS = ('offset', 'slope', 'sin', 'cos', 'sin_logit', 'cos_logit')


def phase(issue):
    """Fraction of the actual UTC year at forecast initialization, in radians."""
    t = utc(issue)
    start = datetime(t.year, 1, 1, tzinfo=timezone.utc)
    end = start.replace(year=t.year + 1)
    return 2.*np.pi*((t-start)/(end-start))


def _checked(coeffs):
    b = np.asarray(coeffs, dtype=float)
    if b.shape not in ((2,), (6,)) or not np.isfinite(b).all():
        raise ValueError('Invalid calibration coefficients')
    if b[1] <= (np.hypot(*b[4:]) if len(b) == 6 else 0.):
        raise ValueError('Nonpositive seasonal slope would reverse the wind ranking')
    return b


def _logits(probability):
    p = np.asarray(probability, dtype=float)
    if np.any((p < 0.) | (p > 1.)):
        raise ValueError('Probability outside [0, 1]')
    return logit(np.clip(p, EPS, 1.-EPS))


def apply(probability, issue, coeffs):
    """Transform supported nodes before interpolation. Preserve NaN masks."""
    b = _checked(coeffs)
    angle = phase(issue)
    offset, slope = b[:2]
    if len(b) == 6:
        offset += np.sin(angle)*b[2] + np.cos(angle)*b[3]
        slope += np.sin(angle)*b[4] + np.cos(angle)*b[5]
    return expit(offset + slope*_logits(probability))


def design(probability, angles):
    z = _logits(probability)
    if (z.ndim != 2 or np.shape(angles) != (len(z),) or not np.isfinite(z).all()
            or not np.isfinite(angles).all()):
        raise ValueError('Expected finite training nodes and one phase per target')
    s, c = np.repeat([np.sin(angles), np.cos(angles)], z.shape[1], axis=1)
    z = z.ravel()
    return np.column_stack((np.ones_like(z), z, s, c, s*z, c*z))


def objective(beta, x, weights, sign):
    """Mean BCE after interpolation, plus ridge towards the identity map."""
    signed = (x @ beta).reshape(weights.shape)*sign[:, None]
    matched = weights*expit(signed)
    mass = matched.sum(axis=1)
    if np.any(mass <= 0.) or not np.isfinite(mass).all():
        raise FloatingPointError('Invalid interpolated class probability')
    derivative = -matched*expit(-signed)*(sign/mass)[:, None]/len(mass)
    delta = beta.copy()
    delta[1] -= 1.
    loss = -np.log(mass).mean() + .5*ref.RIDGE*(delta @ delta)
    return float(loss), x.T @ derivative.ravel() + ref.RIDGE*delta


def estimate(x, weights, event):
    if (event.dtype != np.bool_ or event.shape != (len(weights),)
            or not event.any() or event.all()):
        raise ValueError('Need both wind classes on the training support')
    args = (x, weights, np.where(event, 1., -1.))
    start = np.zeros(x.shape[1])
    start[1] = 1.
    first, gradient = objective(start, *args)
    if not np.isfinite(gradient).all() or not np.linalg.norm(gradient) > 0:
        raise ValueError('Invalid initial gradient')
    history = [first]
    opt = minimize(objective, start, args=args, jac=True, method='L-BFGS-B',
                   callback=lambda b: history.append(objective(b, *args)[0]),
                   options={'maxiter': 400, 'ftol': 1.e-11})
    if (not opt.success or not np.isfinite(opt.jac).all()
            or not np.isfinite(opt.fun) or not opt.fun < first):
        raise RuntimeError(f'Calibration failed: {opt.message}')
    return _checked(opt.x).tolist(), dict(steps=int(opt.nit), loss=history,
                                         first_gradient=gradient.tolist(),
                                         last_gradient=opt.jac.tolist(), reason=str(opt.message))


def training_angles(data, forecasts):
    times = [utc(row['issue']) for row in forecasts]
    index = data['issue']
    if (len(set(times)) != 72 or len(times) != 72 or index.dtype.kind not in 'iu'
            or not np.array_equal(np.unique(index), np.arange(72))
            or any(not 2005 <= t.year <= 2022 for t in times)):
        raise ValueError('Unexpected calibration calendar')
    for i, (t, row) in enumerate(zip(times, forecasts, strict=True)):
        mask = index == i
        if (mask.sum() != row['pairs'] or data['event'][mask].sum() != row['events']
                or np.any(data['year'][mask] != t.year) or np.any(data['month'][mask] != t.month)):
            raise ValueError('Changed training dates or labels')
    return np.array([phase(t) for t in times])[index]


def fit(root, grid, stable):
    output = root/'calibration.json'
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    plan = read_json(PLAN)
    cfg = pinned(GRID, plan['grid_plan'])
    receipt = sha256(GRID.parent/'grid72/inputs/index.json')
    index = pinned(grid/'inputs/index.json', receipt)
    item = index['files']['train']
    if (index['plan'] != plan['grid_plan'] or index['test_read'] is not False
            or any(cfg[k] != plan[k] for k in ('choice', 'probability', 'stable_plan'))
            or index['probability'] != cfg['probability']
            or (item['pairs'], item['events'], item['issues']) != (61683, 8317, 72)):
        raise ValueError('Changed calibration inputs')
    frozen = risk_receipt(stable, cfg['probability'], cfg['choice'])
    data = read_arrays(verified(grid/'inputs/train.npz', item['sha256']), limit=64*1024**2)
    angles = training_angles(data, frozen['forecasts']['train'])
    nodes, weights = grid_features(data)
    p = ref.predict(frozen['model'], nodes).reshape(weights.shape)
    x = design(p, angles)
    result = dict(plan=sha256(PLAN), commit=revision(), grid_plan=plan['grid_plan'],
                  receipt=receipt, train=item, probability=cfg['probability'], choice=cfg['choice'],
                  validation_targets_read=False, test_read=False, core_held_out=True,
                  classifier_held_out=False, terms=TERMS, ridge=ref.RIDGE, epsilon=EPS, trace={})
    for arm, count in [('global', 2), ('seasonal', 6)]:
        result[arm], result['trace'][arm] = estimate(x[:, :count], weights, data['event'])
        print(arm, result[arm], result['trace'][arm]['loss'][-1], flush=True)
    atomic_json(output, result)
    print('Calibration', sha256(output), flush=True)
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'grid', 'stable'):
        parser.add_argument(key, type=Path)
    fit(**vars(parser.parse_args()))
