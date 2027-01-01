"""Calibrate on historical blocks and seal decisions before the test replay."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_arrays, sha256, write_arrays
from scripts.dual72_data import measured_event, run
from scripts.dual72_fetch import PLAN
from scripts.dual72_fit import DIAGNOSTICS, VARIANTS
from scripts.dual72_heads import FEATURES, predict
from scripts.dual72_history import dates
from scripts.dual72_policy import calibrate
from scripts.flow72_validate import revision
from scripts.layer72_issue import validate_dates
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_data import LIMIT
from scripts.rank72_issue import require_empty
from scripts.score_wind_extremes import verified


def low_cut(x, p):
    """Diagnostic only. Exclude ties at the first disallowed negative."""
    if not np.isin(x['year'], np.arange(2013, 2017)).all() or not np.isfinite(p).all():
        raise ValueError('Expected finite validation predictions')
    select = (~x['base']) & (x['pa'] > 70000)
    y, prob = x['event'][select], p[select]
    budget = len(y)//1000
    negative = np.sort(prob[~y])[::-1]
    if not len(y) or not len(negative):
        raise ValueError('Missing lower-layer calibration')
    boundary = float(negative[budget]) if len(negative) > budget else -1.
    added = prob > boundary
    if int(added[~y].sum()) > budget:
        raise ValueError('Calibration budget exceeded')
    return dict(boundary=boundary, candidates=len(y), events=int(y.sum()), budget=budget,
                hits=int(added[y].sum()), false=int(added[~y].sum()))


def load_fit(root, weights, history):
    fit = pinned(root/'weights.json', weights)
    if (fit['plan'] != sha256(PLAN) or fit['diagnostic'] != sha256(DIAGNOSTICS)
            or fit['history'] != history or tuple(fit['models']) != VARIANTS
            or fit['test_read'] is not False or fit['validation_read'] is not False
            or list(fit['cases']) != [t.isoformat() for t in dates('train')]):
        raise ValueError('Unverified training provenance')
    return fit


def validate(x, cases, split):
    validate_dates(x, cases, [t.isoformat() for t in dates(split)])
    for i, date in enumerate(dates(split)):
        if np.any(x['year'][x['issue'] == i] != date.year):
            raise ValueError('Wrong verification year')
    if (not np.array_equal(np.hypot(x['u'], x['v']) >= 30., x['base'])
            or not np.array_equal(measured_event(x['truth']), x['event'])
            or not np.array_equal(3*np.ceil(x['hours']/3), x['lead'])):
        raise ValueError('Changed speed or lead labels')


def read_panel(root, sha, weights, history, split, policy=None):
    if split not in ('validation', 'test') or (split == 'test') != bool(policy):
        raise ValueError('Missing or unexpected calibration')
    fit = load_fit(root, weights, history)
    item = pinned(root/('issued.json' if policy else 'policy.json'), sha)
    if (item['plan'] != sha256(PLAN) or item['history'] != history or item['weights'] != weights
            or item['test_read'] is not bool(policy) or item['policy'] != policy
            or item['auxiliary'] != fit['auxiliary'] or item['split'] != split):
        raise ValueError('Changed calibration, auxiliary core or split')
    x = read_arrays(verified(root/(split+'.npz'), item['pairs']), limit=LIMIT)
    validate(x, item['cases'], split)
    return item, x


def issue(root, work, stable, net, axis, history, weights, *, split, policy=None):
    if split not in ('validation', 'test') or (split == 'test') != bool(policy):
        raise ValueError('Test requires sealed thresholds')
    path = root/('issued.json' if policy else 'policy.json')
    require_empty(root, path.name, split+'.npz')
    fit = load_fit(root, weights, history)
    if policy:
        read_panel(root, policy, weights, history, 'validation')
    rows, meta = run(work, stable, net, axis, history, split)
    if meta['auxiliary'] != fit['auxiliary']:
        raise ValueError('Changed auxiliary trajectory')
    x = {k: rows[k] for k in ('u', 'v', 'lat', 'lon', 'pa', 'hours', 'year', 'month', 'issue',
                              'event', 'exact3', 'truth')}
    x.update(base=np.hypot(x['u'], x['v']) >= 30., lead=(3*np.ceil(x['hours']/3)).astype(int))
    validate(x, meta['cases'], split)
    cuts = {}
    for name, model in fit['models'].items():
        x[name] = predict(model, {k: rows[k] for k in FEATURES})
        if split == 'validation':
            cells = calibrate(x, x[name])
            cuts[name] = dict(groups=cells, lower=low_cut(x, x[name]))
            print(name, sum(q['reason'] == 'validated' for q in cells.values()), cuts[name]['lower'])
    out = root/(split+'.npz')
    write_arrays(out, **x)
    atomic_json(path, dict(plan=sha256(PLAN), history=history, commit=revision(), weights=weights,
                           split=split, policy=policy, test_read=bool(policy), pairs=sha256(out), cuts=cuts, **meta))
    print('Issued' if policy else 'Policy', sha256(path))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'stable', 'net', 'axis'):
        parser.add_argument(key, type=Path)
    parser.add_argument('history')
    parser.add_argument('weights')
    parser.add_argument('--split', choices=('validation', 'test'), required=True)
    parser.add_argument('--policy')
    issue(**vars(parser.parse_args()))
