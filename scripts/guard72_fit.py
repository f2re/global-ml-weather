"""GUARD72. Fit four grid heads before opening historical reserve or 2026 labels."""
from argparse import ArgumentParser
from math import hypot
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from global_weather import high72_probability as ref
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.alert_metrics import counts
from scripts.flow72_validate import revision
from scripts.grid72_fit import evaluate, grid_features, inputs
from scripts.guard72_loss import LeadLoss
from scripts.guard72_plan import PLAN, times
from scripts.guard72_short import HEADS, times as short_times
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified

ARMS = ('old_bce', 'old_guard', 'expanded_bce', 'expanded_guard')
PRIMARY = 'expanded_guard'


def historical(root, work, split, receipt, heads_sha=None):
    item = pinned(root/(split+'.json'), receipt)
    dates = short_times() if split == 'short' else times(split)
    if (split not in ('train', 'reserve', 'short') or item['split'] != split or item['plan'] != sha256(PLAN)
            or item['heads'] != heads_sha or (split != 'train') != bool(heads_sha)
            or (split == 'short' and heads_sha != HEADS)
            or item['test_read'] != (split != 'train') or sorted(map(utc, item['issues'])) != dates):
        raise ValueError('Wrong GUARD72 partition or forecast receipt')
    x = read_arrays(verified(work/(split+'.npz'), item['sha256']), limit=256*1024**2)
    _, y, base, groups, ids = ref._split(x)
    if (len(y) != item['pairs'] or int(y.sum()) != item['events'] or base.any()
            or not np.array_equal([hypot(u, v) >= 30. for u, v in x['truth']], y)):
        raise ValueError('Mismatched historical labels or unexpected FLOW72 control')
    for i, t in enumerate(dates, 72 if split == 'train' else 0):
        sel = ids == i
        row = item['issues'][t.isoformat()]
        if (not sel.any() or int(sel.sum()) != row['pairs'] or int(y[sel].sum()) != row['events']
                or np.any(groups['year'][sel] != t.year) or np.any(x['month'][sel] != t.month)):
            raise ValueError('Mismatched issue or event count')
    return item, x


def donors(x):
    features, w = grid_features(x)
    active = w.ravel() > 0
    design = ref._features({k: v[active] for k, v in features.items()})
    return design, np.nonzero(active)[0]//w.shape[1], w.ravel()[active]


def objective(beta, design, index, weights, loss):
    """Differentiate after interpolation. Compute the complement without subtraction."""
    z = design @ beta
    on, off = expit(z), expit(-z)
    p = np.bincount(index, weights=weights*on)
    q = np.bincount(index, weights=weights*off)
    if not np.all((p > 0) & (q > 0)):
        raise FloatingPointError('Invalid matched probabilities')
    value, grad = loss(np.log(p)-np.log(q))
    jac = design.T @ (weights*on*off*(grad*(1./p+1./q))[index])
    jac[1:] += ref.RIDGE*beta[1:]
    return value + .5*ref.RIDGE*(beta[1:] @ beta[1:]), jac


def estimate(train, use_guard):
    _, y, _, groups, _ = ref._split(train)
    if not y.any() or y.all() or np.max(groups['year']) > 2022:
        raise ValueError('Training requires historical pairs of both classes')
    control = np.hypot(train['u'], train['v']) >= 30.
    weight = float(use_guard)
    loss = LeadLoss(y, groups['lead'], control, far_weight=weight, recall_weight=weight)
    args = (*donors(train), loss)
    start = np.zeros(args[0].shape[1])
    first, grad = objective(start, *args)
    if not np.isfinite(grad).all() or not np.linalg.norm(grad) > 0:
        raise ValueError('Invalid initial gradient')
    result = minimize(objective, start, args=args, jac=True, method='L-BFGS-B',
                      options={'ftol': 1.e-11, 'maxiter': 400})
    if (not result.success or not np.isfinite(result.x).all() or not np.isfinite(result.jac).all()
            or not np.isfinite(result.fun) or not result.fun < first):
        raise RuntimeError(str(result.message))
    design, index, w, _ = args
    logits = design @ result.x
    matched = np.log(np.bincount(index, weights=w*expit(logits)))-np.log(
        np.bincount(index, weights=w*expit(-logits)))
    trace = dict(steps=int(result.nit), first=float(first), last=float(result.fun), reason=str(result.message),
                 first_grad=float(np.linalg.norm(grad)), last_grad=float(np.linalg.norm(result.jac)),
                 issues=len(np.unique(train['issue'])), pairs=len(y), events=int(y.sum()),
                 near_tie_changes=int(np.sum(y != (np.round(np.hypot(*train['truth'].T), 10) >= 30.))),
                 audit=loss.summary(matched))
    return dict(schema=ref.SCHEMA, coefficients=result.x.tolist(), calibration=dict(slope=1., offset=0.),
                trace=trace)


def fit(root, work, grid, receipt):
    output = root/'heads.json'
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    cfg = read_json(PLAN)
    item, extra = historical(root, work, 'train', receipt)
    data = inputs(grid, cfg['grid_inputs'])
    old, val = data['train'], data['validation']
    expanded = {k: np.concatenate((v, extra[k])) for k, v in old.items()}
    if not np.array_equal(np.unique(expanded['issue']), np.arange(144)):
        raise ValueError('Expected all training issues exactly once')
    _, y, base, groups, _ = ref._split(val)
    models, validation = {}, {}
    for name in ARMS:
        x = expanded if name.startswith('expanded') else old
        model = models[name] = estimate(x, name.endswith('guard'))
        p = evaluate(model, val)
        model['threshold'], model['by_threshold'] = ref._threshold(y, base, groups['lead'], p)
        row = validation[name] = dict(**ref.metrics(y, p), **counts(y, p >= model['threshold']),
                                      fixed=counts(y, p >= .5))
        print(name, model['trace']['steps'], row['brier'], row['hits'], row['false'], model['threshold'])
    atomic_json(output, dict(plan=sha256(PLAN), commit=revision(), train=receipt, grid=cfg['grid_inputs'],
                             test_read=False, models=models, validation=validation, primary=PRIMARY,
                             history=item['history'], auxiliary=item['auxiliary']))
    print('Heads', sha256(output))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'grid'):
        parser.add_argument(key, type=Path)
    parser.add_argument('receipt')
    fit(**vars(parser.parse_args()))
