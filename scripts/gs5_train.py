"""Train on 2023–24 only. This entry point receives no 2026 verification paths."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np

from global_weather import wind_hard, wind_strata
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_season import FEATURES, inputs, labelled
from scripts.gs5_prepare import SPEC
from scripts.prepare_qc_retraining import pinned
from scripts.wind_folds import folds


def load_split(cache, meta, name):
    item = meta['files'][name]
    path = cache/(name+'.npz')
    if sha256(path) != item['sha256']:
        raise ValueError('Changed input')
    with np.load(path, allow_pickle=False) as f:
        b = dict(f)
    if len(b['uv']) != item['pairs'] or not np.isfinite(b['obs']).all():
        raise ValueError('Missing labels')
    if name == 'validation' and not np.char.startswith(b['issue'], '2025').all():
        raise ValueError('Non-validation issue')
    return b


def calibrators(models, val, spec):
    output = {}
    for name in spec['arms']:
        key = name.split('_')[0]
        p = wind_hard.predict(models[key], *inputs(val))
        _, speed, lead, y = labelled(val)
        rule = wind_strata.fit(p, speed, lead, val['month'], val['coords'][:, 2], y,
                               stratified=name.endswith('_stratified'))
        output[name] = dict(classifier=key, rule=rule)
    return output


def fit(cache, digest, dest):
    dest.mkdir(exist_ok=False)
    spec = read_json(SPEC)
    meta = pinned(cache/'manifest.json', digest)
    if meta['plan'] != sha256(SPEC) or meta['source'] != spec['selection'] or meta['features'] != FEATURES:
        raise ValueError('Unexpected forecast cohort')
    start = monotonic()
    train = load_split(cache, meta, 'train')
    raw = labelled(train)
    records = []
    for label, left, right in folds(train['issue']):
        row = dict(window=label, train=len(left), evaluation=len(right))
        for key in ('unweighted', 'hard'):
            model = wind_hard.fit(*(a[left] for a in raw), hard=key=='hard')
            p = wind_hard.predict(model, *(a[right] for a in raw[:3]))
            row[key] = float(np.mean((p-raw[3][right])**2))
        records.append(row)
        print(row, flush=True)
    models = {key:wind_hard.fit(*raw, hard=key=='hard') for key in ('unweighted','hard')}
    val = load_split(cache, meta, 'validation')
    arms = calibrators(models, val, spec)
    weights = dest/'weights.json'
    atomic_json(weights, dict(models=models, arms=arms))
    valid = {k:dict(brier=v['rule']['brier'], raw_brier=v['rule']['raw_brier'],
                    selected=[h for h,r in v['rule']['policy'].items() if r['status']=='selected'])
             for k,v in arms.items()}
    commit = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    atomic_json(dest/'selected.json',dict(plan=sha256(SPEC), commit=commit, cache=digest,
                primary=spec['primary'], weights=sha256(weights), folds=records, validation=valid,
                seconds=monotonic()-start, test_opened=False))
    print('Selected', sha256(dest/'selected.json'), flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('digest')
    parser.add_argument('dest',type=Path)
    fit(**vars(parser.parse_args()))
