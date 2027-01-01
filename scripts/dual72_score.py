"""Independent DUAL72 alert counts, component contributions and layer gates."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from global_weather.high72_probability import metrics
from global_weather.pipeline.io import atomic_json, sha256
from scripts.alert_metrics import counts
from scripts.dual72_fetch import PLAN
from scripts.dual72_fit import DIAGNOSTICS, VARIANTS
from scripts.dual72_issue import read_panel
from scripts.dual72_policy import apply
from scripts.flow72_validate import revision
from scripts.guard72_score import write_csv
from scripts.layer72_gate import evaluate
from scripts.rank72_score import auc, slices


def actions(x, policy):
    alerts, scores = {}, {}
    for name in VARIANTS:
        p = x[name]
        sets = apply(policy[name]['groups'], x['lead'], x['pa'], x['base'], p)
        if name == 'expanded':
            alerts.update(sets)
            scores.update({k: p for k in sets})
        else:
            alerts['prefix'] = sets['dual']
            scores['prefix'] = p
        alerts['raw_'+name] = p >= .5
        scores['raw_'+name] = p
    return dict(x, alerts=alerts, scores=scores)


def conditional(x, policy):
    """Separate conditional scores from the combined binary actions."""
    rows = []
    baseline = x['base']
    for axis, label, ix in slices(x):
        if axis not in ('total', 'layer'):
            continue
        selected = np.arange(len(baseline))[ix]
        for side in ('detect', 'cancel'):
            take = selected[baseline[selected] == (side == 'cancel')]
            for name in VARIANTS:
                p, y = x[name][take], x['event'][take]
                if side == 'cancel':
                    p, y = 1.-p, ~y
                a = x['alerts']['dual' if name == 'expanded' else 'prefix'][take]
                raw = x['alerts']['raw_'+name][take]
                if side == 'cancel':
                    a, raw = ~a, ~raw
                variants = {'calibrated': a, 'raw': raw}
                if side == 'detect' and label == 'p_gt_700':
                    variants['lower_budget'] = p > policy[name]['lower']['boundary']
                for key, pred in variants.items():
                    rows.append(dict(axis=axis, label=label, task=side, model=name, rule=key, n=len(y),
                                     positives=int(y.sum()), issues=len(np.unique(x['issue'][take])),
                                     auc=auc(y, p) if len(y) else None,
                                     brier=metrics(y, p)['brier'] if len(y) else None, **counts(y, pred)))
    return rows


def layer_gate(folder):
    with (folder/'metrics.csv').open() as f:
        layers = {r['label']: r['status'] for r in csv.DictReader(f)
                  if r['model'] == 'dual' and r['axis'] == 'layer'}
    if len(layers) != 4:
        raise ValueError('Missing pressure layer')
    return layers


def score(root, history, weights, policy, issued):
    out = root/'evaluation'
    out.mkdir()
    panels = {}
    lock, val = read_panel(root, policy, weights, history, 'validation')
    _, test = read_panel(root, issued, weights, history, 'test', policy)
    for split, data in (('validation', val), ('test', test)):
        folder = out/split
        folder.mkdir()
        x = actions(data, lock['cuts'])
        panel = evaluate(folder, x, 'dual')
        panel['layers'] = layer_gate(folder)
        panel['joint_pass'] = panel['target_met'] and all(v == 'pass' for v in panel['layers'].values())
        write_csv(folder/'conditional.csv', conditional(x, lock['cuts']))
        if split == 'validation':
            for key, arm in [('expanded', 'dual'), ('prefix', 'prefix')]:
                groups = lock['cuts'][key]['groups']
                total = panel['models'][arm]['total']
                if (panel['models'][arm]['lost_cells'] or any(
                        sum(v['selected'][k] for v in groups.values()) != total[k] for k in ('hits', 'false'))):
                    raise ValueError('Calibration replay failed')
        panels[split] = panel
        print(split, panel['models']['dual'], flush=True)
    dest = out/'decision.json'
    atomic_json(dest, dict(commit=revision(), plan=sha256(PLAN), diagnostics=sha256(DIAGNOSTICS),
                           history=history, weights=weights, policy=policy, issued=issued,
                           panels=panels, primary='dual', target_met=panels['test']['joint_pass'],
                           files={str(f.relative_to(out)): sha256(f) for f in sorted(out.glob('*/*.csv'))},
                           scientific_acceptance=False))
    print('Decision', sha256(dest))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    for key in ('history', 'weights', 'policy', 'issued'):
        parser.add_argument(key)
    score(**vars(parser.parse_args()))
