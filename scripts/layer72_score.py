"""Evaluate locked forecasts on exactly the preregistered LAYER72 windows."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts.flow72_validate import revision
from scripts.guard72_score import write_csv
from scripts.layer72_calendar import PLAN
from scripts.layer72_fit import ARMS, PRIMARY
from scripts.layer72_gate import evaluate
from scripts.layer72_issue import REFERENCES, locked, validate_panel
from scripts.layer72_policy import apply, cells
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_data import LIMIT
from scripts.rank72_issue import frozen
from scripts.score_wind_extremes import verified


def panels(root, rank, weights, policy, issued):
    seal = pinned(root/'issued.json', issued)
    locked(root, weights, seal['history'], policy)
    cuts = pinned(root/'policy.json', policy)
    if (seal['plan'] != sha256(PLAN) or seal['weights'] != weights or seal['policy'] != policy
            or seal['auxiliary'] != cuts['auxiliary'] or seal['split'] != 'test'
            or seal['test_read'] is not True or cuts['split'] != 'validation'):
        raise ValueError('Changed model or split')
    prior = frozen(rank, read_json(PLAN)['rank_heads'])
    for split, item in [('validation', cuts), ('test', seal)]:
        data = read_arrays(verified(root/(split+'.npz'), item['pairs']), limit=LIMIT)
        validate_panel(data, item['cases'], split)
        if not np.array_equal(data['base'], data['speed'] >= 30.):
            raise ValueError('Changed speed control')
        p = {k: data[k] for k in ARMS}
        alerts = apply(cuts['cuts'], data['lead'], data['pa'], data['base'], p)
        for k, source in REFERENCES.items():
            p[k] = data[k]
            alerts[k] = p[k] >= prior[source]['threshold']
        p['raw_near'] = p[PRIMARY]
        alerts['raw_near'] = p[PRIMARY] >= .5
        yield split, dict(**data, scores=p, alerts=alerts), cuts['cuts']


def changes(data, cuts):
    y, base = data['event'], data['base']
    out = []
    for arm in ARMS:
        for k, ix in cells(data['lead'], data['pa']):
            a = data['alerts'][arm][ix]
            row = cuts[arm][k]
            delta = a.astype(int)-base[ix].astype(int)
            out.append(dict(model=arm, group=k, reason=row['reason'], cut=row['cut'],
                            calibration_pairs=row['n'], calibration_events=row['events'],
                            n=len(ix), events=int(y[ix].sum()), changed=int((delta != 0).sum()),
                            delta_hits=int(delta[y[ix]].sum()), delta_false=int(delta[~y[ix]].sum())))
    return out


def run(root, rank, weights, policy, issued):
    dest = root/'evaluation'
    dest.mkdir()
    result = {}
    for split, data, cuts in panels(root, rank, weights, policy, issued):
        folder = dest/split
        folder.mkdir()
        report = evaluate(folder, data, PRIMARY)
        delta = changes(data, cuts)
        write_csv(folder/'changes.csv', delta)
        main = report['models'][PRIMARY]
        if split == 'validation' and (main['lost_cells'] or any(
                row['delta_hits'] < 0 or row['delta_false'] > 0 for row in delta)):
            raise ValueError('Validation constraint was not applied')
        result[split] = report
        print(split, main, flush=True)
    path = dest/'decision.json'
    atomic_json(path, dict(commit=revision(), plan=sha256(PLAN), weights=weights, policy=policy,
                           issued=issued, panels=result, primary=PRIMARY, target_met=result['test']['target_met'],
                           files={str(p.relative_to(dest)): sha256(p) for p in sorted(dest.glob('*/*.csv'))},
                           scientific_acceptance=False))
    print('Decision', sha256(path))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'rank'):
        parser.add_argument(key, type=Path)
    for key in ('weights', 'policy', 'issued'):
        parser.add_argument(key)
    run(**vars(parser.parse_args()))
