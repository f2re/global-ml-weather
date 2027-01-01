"""Fit point probability and ranking heads once on the same measured wind events."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from global_weather import high72_probability as ref
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from scripts.alert_metrics import counts
from scripts.flow72_validate import revision
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_calendar import PLAN
from scripts.rank72_data import LIMIT, SUPPORT
from scripts.rank72_features import NAMES
from scripts.rank72_loss import RankLoss
from scripts.score_wind_extremes import verified

ARMS = ('point_bce', 'point_rank', 'physical_bce', 'physical_rank')
PRIMARY = 'physical_rank'
EXTRA = NAMES+SUPPORT
WEIGHT = .25


def design(x, arm):
    if arm not in ARMS:
        raise ValueError('Unknown RANK72 classifier')
    matrix = ref._features(x)
    if arm.startswith('point'):
        return matrix
    extra = np.column_stack([x[k] for k in EXTRA])
    if extra.shape != (len(matrix), len(EXTRA)) or not np.isfinite(extra).all():
        raise ValueError('Invalid physical features')
    # Fixed bounded scales. Let the local speed response vary with these
    # predictors, forecast age and layer, without learning on the test dates.
    h = np.tanh(extra)
    speed = np.tanh((np.hypot(x['u'], x['v'])-30.)/15.)
    age = x['hours']/72.
    upper = expit(np.log(10000./x['pa'])/.5)
    return np.column_stack((matrix, h, h*speed[:, None], h*age[:, None], h*upper[:, None]))


def objective(beta, X, y, pairs, weight=WEIGHT):
    logits = X @ beta
    signed = np.where(y, -logits, logits)
    value = np.logaddexp(0., signed).mean()
    grad = (expit(logits)-y)/len(y)
    if pairs is not None:
        ranking, derivative = pairs(logits)
        value += weight*ranking
        grad += weight*derivative
    jac = X.T @ grad
    jac[1:] += ref.RIDGE*beta[1:]
    return float(value + .5*ref.RIDGE*(beta[1:] @ beta[1:])), jac


def predict(model, x):
    X = design(x, model['arm'])
    beta = np.asarray(model['coefficients'], dtype=float)
    if beta.shape != (X.shape[1],) or not np.isfinite(beta).all():
        raise ValueError('Incompatible wind classifier')
    return expit(np.einsum('ij,j->i', X, beta, optimize=False))


def estimate(x, pairs, arm, *, weight=WEIGHT):
    if np.any((x['year'] < 2005) | (x['year'] > 2022)) or x['base'].any():
        raise ValueError('Expected auxiliary historical forecasts only')
    X = design(x, arm)
    if not np.isfinite(weight) or weight < 0:
        raise ValueError('Invalid ranking weight')
    args = (X, x['event'], pairs if arm.endswith('_rank') else None, weight)
    start = np.zeros(X.shape[1])
    first, initial = objective(start, *args)
    if not np.isfinite(initial).all() or not np.linalg.norm(initial) > 0:
        raise ValueError('Invalid initial gradient')
    result = minimize(objective, start, args=args, jac=True, method='L-BFGS-B',
                      options={'ftol': 1.e-11, 'maxiter': 400})
    if (not result.success or not np.isfinite(result.x).all() or not np.isfinite(result.jac).all()
            or not np.isfinite(result.fun) or not result.fun < first):
        raise RuntimeError(str(result.message))
    return dict(arm=arm, coefficients=result.x.tolist(), rank_weight=weight if args[2] else 0.,
                trace=dict(steps=int(result.nit), first=float(first), last=float(result.fun),
                           reason=str(result.message), first_grad=float(np.linalg.norm(initial)),
                           last_grad=float(np.linalg.norm(result.jac))))


def fit(root, seal):
    path = root/'heads.json'
    if path.exists():
        raise FileExistsError(path)
    index = pinned(root/'design/index.json', seal)
    if index['plan'] != sha256(PLAN) or index['test_read'] is not False:
        raise ValueError('Unsealed training design')
    inputs = {}
    for split, (n, events, issues) in dict(train=(205498, 28580, 144), validation=(7547, 1284, 16)).items():
        file = verified(root/'design'/(split+'.npz'), index['files'][split]['sha256'])
        x = inputs[split] = read_arrays(file, limit=LIMIT)
        if (len(x['event']) != n or x['event'].sum() != events
                or not np.array_equal(np.unique(x['issue']), np.arange(issues))):
            raise ValueError('Changed historical or validation support')
    train, val = inputs['train'], inputs['validation']
    _, y, _, groups, ids = ref._split(train)
    _, truth, base, bins, _ = ref._split(val)
    if not np.all(val['year'] == 2025):
        raise ValueError('Expected 2025 validation only')
    pairs = RankLoss(y, groups['lead'], train['pa'], np.hypot(train['u'], train['v']), ids)
    if not pairs.audit['active_groups']:
        raise ValueError('No trainable pairs')
    models, validation = {}, {}
    for arm in ARMS:
        model = models[arm] = estimate(train, pairs, arm)
        p = predict(model, val)
        model['threshold'], model['cuts'] = ref._threshold(truth, base, bins['lead'], p)
        row = validation[arm] = dict(**ref.metrics(truth, p), **counts(truth, p >= model['threshold']))
        print(arm, model['trace']['steps'], model['threshold'], row['hits'], row['false'], row['brier'])
    atomic_json(path, dict(plan=sha256(PLAN), commit=revision(), design=seal, primary=PRIMARY, models=models,
                           validation=validation, ranking=pairs.audit, features=EXTRA, ridge=ref.RIDGE,
                           test_read=False, scientific_acceptance=False))
    print('Heads', sha256(path))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('seal')
    fit(**vars(parser.parse_args()))
