"""LAYER72. Freeze validation cuts, then issue separate historical forecasts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256, write_arrays
from scripts.anomaly_train import load
from scripts.flow72_validate import revision
from scripts.grid72_report import stack
from scripts.guard72_features import forecast, level_times
from scripts.guard72_zero import memory
from scripts.layer72_calendar import PLAN, calendar, times
from scripts.layer72_fit import ARMS, PRIMARY, scores
from scripts.layer72_policy import calibrate
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_calendar import PLAN as RANK
from scripts.rank72_data import FIELDS, predictors, setup, stations, thermal_mask
from scripts.rank72_fit import EXTRA, predict
from scripts.rank72_issue import frozen, require_empty
from scripts.season72_history import times as original
from scripts.stable72_fit_risk import match

REFERENCES = dict(physical_bce='physical_bce', rank72='physical_rank')


def history(work, seal, split):
    meta = pinned(work/'samples/index.json', seal)
    windows = meta['windows']
    dates = calendar([utc(w['issue']) for w in windows], original())
    if (meta['test_read'] is not False or meta['layer72'] != sha256(PLAN)
            or meta['archives'] != sha256(work/'archives.json') or meta['history'] != read_json(RANK)['history']
            or any(meta[k] != [t.isoformat() for t in times(k)] for k in ('validation', 'test'))):
        raise ValueError('Changed data, split or archive')
    index = dict(zip(dates, windows, strict=True))
    return [index[t.isoformat()] for t in times(split)]


def locked(root, weights, history_sha, policy_sha):
    cfg = read_json(PLAN)
    pinned(RANK, cfg['rank_plan'])
    fit = pinned(root/'weights.json', weights)
    if (fit['plan'] != sha256(PLAN) or fit['design'] != cfg['rank_design'] or fit['primary'] != PRIMARY
            or fit['validation_read'] is not False or fit['test_read'] is not False or tuple(fit['features']) != EXTRA):
        raise ValueError('Changed weights or training split')
    if policy_sha:
        cuts = pinned(root/'policy.json', policy_sha)
        if (cuts['plan'] != fit['plan'] or cuts['weights'] != weights or cuts['test_read'] is not False
                or cuts['history'] != history_sha or cuts['pairs'] != sha256(root/'validation.npz')
                or list(cuts['cases']) != [t.isoformat() for t in times('validation')]):
            raise ValueError('Changed calibration')
    return fit['models']


def validate_panel(panel, cases, split):
    validate_dates(panel, cases, [t.isoformat() for t in times(split)])


def validate_dates(panel, cases, dates):
    n = len(panel['issue'])
    if (list(cases) != dates or not np.array_equal(np.unique(panel['issue']), np.arange(len(dates)))
            or not all(len(v) == n and np.isfinite(v).all() for v in panel.values())):
        raise ValueError('Incomplete issue set or predictions')
    for i, name in enumerate(dates):
        m = panel['issue'] == i
        if (cases[name]['pairs'] != int(m.sum()) or cases[name]['events'] != int(panel['event'][m].sum())
                or not np.all(panel['month'][m] == utc(name).month)):
            raise ValueError('Misaligned score panel')


@torch.no_grad()
def extract(windows, work, models, prior, stable, net, axis):
    sites = stations(axis)
    _, _, grid, _, device, lock, cores = setup(stable, net)
    core = cores['aux']
    blocks, cases = [], {}
    for i, row in enumerate(windows):
        a = load(local_path(work/'samples', row['file']), row['digest'])
        if utc(a['issue']) != utc(row['issue']):
            raise ValueError('Changed initial condition')
        analysis, wind, digest = forecast(grid, core, a, device)
        field = thermal_mask(wind, wind, core.terrain)
        print('Issued', i, row['issue'], digest, flush=True)
        labels = load(local_path(work/'labels', row['file']), row['labels'])
        # Only the issuing trajectory defines support. Secondary baselines
        # with their own terrain masks cannot remove primary observations.
        fields = dict(new=wind, aux=wind)
        pairs, trace = match(grid, analysis, fields, dict(new=core), labels, i, vector_targets=True, locations=True)
        x = pairs['aux']
        query = {k: x[k] for k in FIELDS}
        z = predictors(grid, sites, a, field, query)
        probabilities = scores(models, z)
        probabilities.update({k: predict(prior[arm], z) for k, arm in REFERENCES.items()})
        exact, timing = level_times(row['issue'], labels['rows'], x)
        speed = np.hypot(x['u'], x['v'])
        blocks.append(dict(lead=(3*np.ceil(x['hours']/3)).astype(int), month=x['month'], issue=x['issue'],
                           pa=x['pa'], event=x['event'], exact3=exact, speed=speed, base=speed >= 30.,
                           **probabilities))
        cases[row['issue']] = dict(analysis=row['digest'], labels=row['labels'], uv=digest,
                                   stations=row['stations'], sites=len(row['input_sites']), h3=timing, **trace)
        del analysis, wind, fields, field
        memory(device)
    panel = stack(blocks)
    return panel, cases, lock['selected']['aux']['sha256'], device


@torch.no_grad()
def issue(root, work, rank, stable, net, axis, weights, history_sha, *, split, policy_sha=None):
    if split not in ('validation', 'test') or (split == 'test') != bool(policy_sha):
        raise ValueError('Only held-out issues require a sealed policy')
    path = root/('policy.json' if split == 'validation' else 'issued.json')
    require_empty(root, path.name, split+'.npz')
    models = locked(root, weights, history_sha, policy_sha)
    prior = frozen(rank, read_json(PLAN)['rank_heads'])
    windows = history(work, history_sha, split)
    panel, cases, auxiliary, device = extract(windows, work, models, prior, stable, net, axis)
    validate_panel(panel, cases, split)
    extra = {}
    if split == 'validation':
        extra['cuts'] = calibrate(panel)
        for k in ARMS:
            print('Validated', k, sum(r['cut'] is not None for r in extra['cuts'][k].values()))
    else:
        extra['policy'] = policy_sha
    dest = root/(split+'.npz')
    write_arrays(dest, **panel)
    atomic_json(path, dict(plan=sha256(PLAN), weights=weights, commit=revision(), split=split, cases=cases,
                           auxiliary=auxiliary, pairs=sha256(dest), history=history_sha,
                           test_read=split == 'test', device=str(device), **memory(device), **extra))
    print('Policy' if split == 'validation' else 'IssuedPanel', sha256(path))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'work', 'rank', 'stable', 'net', 'axis'):
        parser.add_argument(key, type=Path)
    parser.add_argument('weights')
    parser.add_argument('history_sha')
    parser.add_argument('--split', choices=('validation', 'test'), required=True)
    parser.add_argument('--policy-sha')
    issue(**vars(parser.parse_args()))
