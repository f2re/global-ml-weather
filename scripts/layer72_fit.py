"""Train independent pressure heads on the sealed historical auxiliary forecasts only."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather import high72_probability as ref
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.flow72_validate import revision
from scripts.guard72_plan import times as previous
from scripts.layer72_calendar import PLAN
from scripts.layer72_loss import NearLoss
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_calendar import PLAN as RANK
from scripts.rank72_data import LIMIT
from scripts.rank72_fit import EXTRA, estimate, predict
from scripts.rank72_loss import LAYERS
from scripts.score_wind_extremes import verified
from scripts.season72_history import times as original

ARMS = ('pooled_bce', 'pooled_near', 'layer_bce', 'layer_near')
PRIMARY = 'layer_near'
WEIGHT = .05


def layers(pa):
    p = np.asanyarray(pa)
    if (np.ma.is_masked(p) or p.ndim != 1 or not np.isfinite(p).all()
            or np.any((p < 100) | (p > 100000))):
        raise ValueError('Invalid pressure axis')
    return np.searchsorted([10000., 30000., 70000.], p, side='left')


def subset(x, mask):
    return {k: v[mask] for k, v in x.items()}


def scores(models, x):
    if tuple(models) != ARMS:
        raise ValueError('Incomplete ablation')
    layer = layers(x['pa'])
    result = {}
    for arm, heads in models.items():
        keys = ('all',) if arm.startswith('pooled') else LAYERS
        if tuple(heads) != keys:
            raise ValueError('Missing pressure model')
        out = np.full(len(layer), np.nan)
        for i, name in enumerate(keys):
            m = np.ones(len(layer), bool) if name == 'all' else layer == i
            if m.any():
                out[m] = predict(heads[name], subset(x, m))
        if not np.isfinite(out).all():
            raise ValueError('Incomplete probabilities')
        result[arm] = out
    return result


def train(rows):
    layer = layers(rows['pa'])
    models = {k: {} for k in ARMS}
    audit = {}
    for i, name in enumerate((*LAYERS, 'all')):
        data = rows if name == 'all' else subset(rows, layer == i)
        _, y, _, bins, issue = ref._split(data)
        if not y.any() or y.all():
            raise ValueError('Each training layer needs both classes')
        pairs = NearLoss(y, bins['lead'], data['pa'], np.hypot(data['u'], data['v']), issue)
        groups = pairs.audit['groups']
        scope = 'pooled' if name == 'all' else 'layer'
        details = {k: v for k, v in pairs.audit.items() if k != 'groups'}
        audit[name] = dict(n=len(y), events=int(y.sum()), groups=[r for r in groups if r['n']], **details)
        print(name, len(y), int(y.sum()), details['possible'], details['pairs'], flush=True)
        for kind, parent in [('bce', 'physical_bce'), ('near', 'physical_rank')]:
            heads = models[scope+'_'+kind]
            heads[name] = estimate(data, pairs, parent, weight=WEIGHT)
            print(name, kind, heads[name]['trace'], flush=True)
    if not audit['all']['pairs'] or sum(audit[k]['pairs'] for k in LAYERS) != audit['all']['pairs']:
        raise ValueError('Inconsistent pairing across ablations')
    return models, audit


def inputs(rank, cfg):
    pinned(RANK, cfg['rank_plan'])
    index = pinned(rank/'design/index.json', cfg['rank_design'])
    item = index['files']['train']
    if index['plan'] != cfg['rank_plan'] or index['test_read'] is not False:
        raise ValueError('Wrong training archive')
    x = read_arrays(verified(rank/'design/train.npz', item['sha256']), limit=LIMIT)
    dates = original()+previous('train')
    n = len(x['event'])
    if (len(dates) != 144 or n != item['pairs'] or n != 205498 or int(x['event'].sum()) != 28580
            or not np.array_equal(np.unique(x['issue']), np.arange(144))):
        raise ValueError('Changed training partition')
    for i, t in enumerate(dates):
        row = index['checks'][t.isoformat()]
        m = x['issue'] == i
        if (row['split'] != 'train' or row['core'] != 'aux' or row['n'] != int(m.sum())
                or not np.all(x['year'][m] == t.year) or not np.all(x['month'][m] == t.month)):
            raise ValueError('Changed training dates')
    return x, item


def fit(root, rank):
    path = root/'weights.json'
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    cfg = read_json(PLAN)
    if cfg['primary'] != PRIMARY or tuple(cfg['arms']) != ARMS:
        raise ValueError('Wrong comparison')
    x, item = inputs(rank, cfg)
    models, audit = train(x)
    atomic_json(path, dict(plan=sha256(PLAN), commit=revision(), train=item, design=cfg['rank_design'],
                           models=models, audit=audit, features=EXTRA, ridge=ref.RIDGE, weight=WEIGHT,
                           primary=PRIMARY, validation_read=False, test_read=False))
    print('Weights', sha256(path))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'rank'):
        parser.add_argument(key, type=Path)
    fit(**vars(parser.parse_args()))
