"""Fit grid and point wind warnings with identical regularization on sealed inputs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from global_weather import high72_probability as ref
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.alert_metrics import counts
from scripts.flow72_validate import revision
from scripts.grid72_extract import PLAN
from scripts.loss72_risk import predict
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified

ARMS = ('point_bce', 'point_mixed', 'grid_bce', 'grid_mixed')
ALL = ('stable_map', 'loss_map', *ARMS)


def grid_features(data):
    w = data['grid_weight']
    if (w.ndim != 2 or w.shape != (len(data['month']), 12) or not np.isfinite(w).all()
            or np.any(w < 0) or not np.allclose(w.sum(1), 1., atol=1.e-12, rtol=0)):
        raise ValueError('Invalid interpolation weights')
    x = {k: data['grid_'+k].ravel() for k in ref.INPUTS if k != 'month'}
    x['month'] = np.repeat(data['month'], w.shape[1])
    return x, w


def evaluate(model, data):
    x, w = grid_features(data)
    return np.clip((w * predict(model, x).reshape(w.shape)).sum(1), 0., 1.)


def objective(beta, design, weights, sign, penalty):
    """Compute -log P(observed class) + penalty * (1-P(observed class))^2.

    Evaluate the complement directly, including for positive logits in the tail.
    """
    logits = (design @ beta).reshape(weights.shape) * sign[:, None]
    prob = expit(logits)
    matched = (prob * weights).sum(1)
    if not np.isfinite(matched).all() or np.any(matched <= 0):
        raise FloatingPointError('Undefined log likelihood')
    error = 1. - matched
    slope = (-1./matched - 2.*penalty*error) * sign / len(sign)
    derivative = slope[:, None] * weights * prob * expit(-logits)
    gradient = design.T @ derivative.ravel()
    gradient[1:] += ref.RIDGE*beta[1:]
    loss = np.mean(-np.log(matched) + penalty*error**2) + .5*ref.RIDGE*(beta[1:] @ beta[1:])
    return float(loss), gradient


def estimate(train, arm):
    x, y, _, _, _ = ref._split(train)
    if not y.any() or y.all() or arm not in ARMS:
        raise ValueError('Need both classes and a registered variant')
    w = np.ones((len(y), 1))
    if arm.startswith('grid_'):
        inputs, w = grid_features(train)
        x = ref._features(inputs)
    speed = np.hypot(train['u'], train['v'])
    penalty = 2.*(1.+2.*np.exp(-.5*((speed-30.)/6.)**2)) if arm.endswith('mixed') else 0.
    args = (x, w, np.where(y, 1., -1.), penalty)
    start = np.zeros(x.shape[1])
    first, grad = objective(start, *args)
    if not np.isfinite(grad).all() or not np.linalg.norm(grad) > 0:
        raise ValueError('Invalid initial gradient')
    curve = [first]
    opt = minimize(objective, start, args=args, jac=True, method='L-BFGS-B',
                   callback=lambda beta: curve.append(objective(beta, *args)[0]),
                   options={'ftol': 1.e-11, 'maxiter': 400})
    if (not opt.success or not np.isfinite(opt.x).all() or not np.isfinite(opt.jac).all()
            or not np.isfinite(opt.fun) or not opt.fun < first):
        raise RuntimeError(str(opt.message))
    return dict(schema=ref.SCHEMA, coefficients=opt.x.tolist(), calibration=dict(slope=1., offset=0.),
                trace=dict(steps=int(opt.nit), loss=curve, reason=str(opt.message),
                           first_grad=float(np.linalg.norm(grad)), last_grad=float(np.linalg.norm(opt.jac))))


def guard(result, control):
    return (result['far'] is not None and control['far'] is not None
            and result['hits'] >= control['hits'] and result['far'] < control['far'])


def choose(scores):
    return min(ARMS[2:], key=lambda k: (not guard(scores[k], scores['stable_map']),
                                         scores[k]['brier'], scores[k]['logloss']))


def inputs(root, receipt):
    index = pinned(root/'inputs/index.json', receipt)
    if index['plan'] != sha256(PLAN) or index['test_read'] is not False:
        raise ValueError('Unsealed inputs')
    data = {}
    for k, (n, count, years) in dict(train=(61683, 72, range(2005, 2023)),
                                      validation=(7547, 16, [2025])).items():
        item = index['files'][k]
        path = verified(root/'inputs'/(k+'.npz'), item['sha256'])
        x = data[k] = read_arrays(path, limit=64*1024**2)
        if (len(x['event']) != n or item['pairs'] != n or item['events'] != int(x['event'].sum())
                or not np.array_equal(np.unique(x['issue']), np.arange(count))
                or not np.isin(x['year'], list(years)).all()):
            raise ValueError('Unexpected training or validation population')
    return data


def fit(root, receipt):
    output = root/'heads.json'
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    cfg = read_json(PLAN)
    data = inputs(root, receipt)
    train, val = data['train'], data['validation']
    _, y, base, groups, _ = ref._split(val)
    previous = pinned(PLAN.parent/'loss72/heads.json', cfg['heads'])
    stable = pinned(PLAN.parent/'stable72/probability.json', cfg['probability'])
    models = dict(stable_map=stable['model'], loss_map=previous['risk'][previous['selected']])
    scores = {}
    for arm in ALL:
        if arm in ARMS:
            models[arm] = estimate(train, arm)
        model = models[arm]
        p = evaluate(model, val)
        if arm in ARMS:
            model['threshold'], model['by_threshold'] = ref._threshold(y, base, groups['lead'], p)
        alerts = p >= model['threshold']
        row = scores[arm] = {**ref.metrics(y, p), **counts(y, alerts)}
        print(arm, row['brier'], row['hits'], row['false'], model['threshold'], flush=True)
    selected = choose(scores)
    atomic_json(output, dict(plan=sha256(PLAN), commit=revision(), receipt=receipt, test_read=False,
                             models=models, validation=scores, selected=selected,
                             validation_guard=guard(scores[selected], scores['stable_map'])))
    print(selected, sha256(output))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('receipt')
    fit(**vars(parser.parse_args()))
