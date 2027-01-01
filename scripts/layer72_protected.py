"""Confirm the no-veto rule separately from the original, sealed LAYER72 test."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256, write_arrays
from scripts.flow72_validate import revision
from scripts.guard72_zero import memory
from scripts.layer72_calendar import PLAN
from scripts.layer72_confirm import PROTOCOL, independent
from scripts.layer72_fit import ARMS, PRIMARY
from scripts.layer72_gate import evaluate
from scripts.layer72_issue import extract, locked, validate_dates
from scripts.layer72_policy import apply
from scripts.layer72_score import panels
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_calendar import PLAN as RANK
from scripts.rank72_issue import frozen, require_empty
from scripts.season72_history import times as original


def protect(base, candidate):
    """Return decisions with no veto of a speed alert, without reading labels."""
    if (base.ndim != 1 or base.shape != candidate.shape or base.dtype != bool or candidate.dtype != bool
            or np.ma.is_masked(base) or np.ma.is_masked(candidate)):
        raise ValueError('Expected complete paired alert flags')
    return np.logical_or(base, candidate)


def compare(folder, data):
    alarm = data['alerts'][PRIMARY]
    protected = protect(data['base'], alarm)
    # Scores describe the underlying classifier. Protection changes binary decisions only.
    x = dict(data, alerts={PRIMARY: alarm, 'protected': protected},
             scores={name: data[PRIMARY] for name in (PRIMARY, 'protected')})
    folder.mkdir()
    result = evaluate(folder, x, primary='protected')
    report = result['models']['protected']
    if report['total']['lost'] or report['lost_layers'] or report['lost_cells'] or report['lost_hits']:
        raise ValueError('Protected alerts lost an original hit')
    return result


def run(root, work, rank, stable, net, axis, seal):
    require_empty(root, 'safety')
    cfg = read_json(PROTOCOL)
    meta = pinned(work/'samples/index.json', seal)
    dates = independent([utc(w['issue']) for w in meta['windows']], original())
    if (meta['test_read'] is not False or meta['layer72'] != sha256(PLAN)
            or meta['confirmation'] != sha256(PROTOCOL) or meta['archives'] != sha256(work/'archives.json')
            or meta['history'] != read_json(RANK)['history']):
        raise ValueError('Changed confirmation data')
    models = locked(root, cfg['weights'], cfg['history'], cfg['policy'])
    cuts = pinned(root/'policy.json', cfg['policy'])
    prior = frozen(rank, read_json(PLAN)['rank_heads'])
    dest = root/'safety'
    dest.mkdir()
    diagnostics = {}
    for split, x, _ in panels(root, rank, cfg['weights'], cfg['policy'], cfg['issued']):
        diagnostics[split] = compare(dest/split, x)
    panel, cases, auxiliary, device = extract(meta['windows'], work, models, prior, stable, net, axis)
    validate_dates(panel, cases, dates)
    if auxiliary != cuts['auxiliary'] or not np.array_equal(panel['base'], panel['speed'] >= 30.):
        raise ValueError('Changed speed control')
    pairs = dest/'confirmation.npz'
    write_arrays(pairs, **panel)
    receipt = dest/'issued.json'
    atomic_json(receipt, dict(commit=revision(), protocol=sha256(PROTOCOL), history=seal, cases=cases,
                              auxiliary=auxiliary, device=str(device), pairs=sha256(pairs), **memory(device)))
    panel['alerts'] = apply(cuts['cuts'], panel['lead'], panel['pa'], panel['base'], {k: panel[k] for k in ARMS})
    confirmation = compare(dest/'confirmation', panel)
    path = dest/'decision.json'
    atomic_json(path, dict(commit=revision(), protocol=sha256(PROTOCOL), issued=sha256(receipt),
                           prior_diagnostics=diagnostics, confirmation=confirmation,
                           files={str(p.relative_to(dest)): sha256(p) for p in sorted(dest.glob('*/*.csv'))},
                           scores='layer_near before protection', primary='protected',
                           target_met=confirmation['target_met'], scientific_acceptance=False))
    print('Confirmation', sha256(path))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'rank', 'stable', 'net', 'axis'):
        parser.add_argument(key, type=Path)
    parser.add_argument('seal')
    run(**vars(parser.parse_args()))
