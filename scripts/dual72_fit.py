"""Train DUAL72 with and without the disjoint low-level extension."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.dual72_data import run
from scripts.dual72_fetch import PLAN
from scripts.dual72_heads import FEATURES, train
from scripts.flow72_validate import revision
from scripts.grid72_report import stack
from scripts.layer72_calendar import PLAN as LAYER
from scripts.layer72_fit import inputs
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_issue import require_empty

DIAGNOSTICS = PLAN.with_name('dual72_diagnostics.json')
VARIANTS = ('prefix', 'expanded')


def combine(old, panel):
    keys = (*FEATURES, 'year', 'event', 'issue')
    use = old['year'] <= 2012
    first = {k: old[k][use] for k in keys}
    new = {k: panel[k] for k in keys}
    # Identifiers in the inherited design need not be consecutive.
    new['issue'] = new['issue'] + int(first['issue'].max()) + 1
    rows = stack([first, new])
    rows['base'] = np.zeros_like(rows['event'])  # Historical provenance flag in RANK72.
    extra = np.r_[np.zeros(len(first['event']), bool), panel['extra']]
    if (old['base'][use].any() or np.any(rows['year'] > 2012)
            or np.any(rows['pa'][extra] <= 70000) or not extra.any()):
        raise ValueError('Invalid training origin')
    return rows, extra


def fit(root, work, stable, net, axis, rank, history):
    require_empty(root, 'weights.json')
    cfg = pinned(LAYER, read_json(PLAN)['layer_plan'])
    old, source = inputs(rank, cfg)
    panel, info = run(work, stable, net, axis, history, 'train')
    rows, extra = combine(old, panel)
    models = {}
    for name in VARIANTS:
        use = ~extra if name == 'prefix' else np.ones_like(extra)
        models[name] = train({k: v[use] for k, v in rows.items()})
        for task, model in models[name]['heads'].items():
            print(name, task, model['support'], model['trace'], flush=True)
    dest = root/'weights.json'
    atomic_json(dest, dict(plan=sha256(PLAN), diagnostic=sha256(DIAGNOSTICS), commit=revision(), history=history,
                           source=source, models=models, training_issues=len(np.unique(rows['issue'])),
                           added=int(extra.sum()), added_events=int(rows['event'][extra].sum()),
                           validation_read=False, test_read=False, **info))
    print('Weights', sha256(dest))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'stable', 'net', 'axis', 'rank'):
        parser.add_argument(key, type=Path)
    parser.add_argument('history')
    fit(**vars(parser.parse_args()))
