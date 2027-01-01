"""Select RECAL72 thresholds on 2025 only, before issuing the 2026 forecasts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather import high72_probability as ref
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_arrays, read_json, sha256
from scripts.alert_metrics import counts
from scripts.anomaly_train import load
from scripts.flow72_validate import revision
from scripts.grid72_fit import evaluate, grid_features, guard
from scripts.grid72_stencil import stencil
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_calibrate import apply
from scripts.recal72_train import PLAN, STABLE, load_core
from scripts.score_wind_extremes import verified
from scripts.stable72_fit_risk import above_terrain, baseline, partitions, rollout
from scripts.stable72_issue import risk_receipt


def threshold(y, p, stable, flow, season, lead):
    """All constraints are lower bounds on hits and therefore upper bounds on the cut."""
    if (not y.any() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or any(a.shape != y.shape for a in (p, stable, flow, season, lead))):
        raise ValueError('Invalid validation support')
    limit = 1.
    for groups, controls in ((season, [stable]), (lead, [stable, flow])):
        for group in np.unique(groups):
            mask = y & (groups == group)
            minimum = max(int(alert[mask].sum()) for alert in controls)
            if minimum:
                limit = min(limit, np.sort(p[mask])[-minimum])
    order = np.argsort(-p)
    hits = y[order].cumsum()
    ends = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True] & (p[order] <= limit))
    best = min(ends, key=lambda i: ((i+1-hits[i])/(i+1), -hits[i]))
    return float(p[order[best]])


def mapped(model, coeffs, t, links):
    data = {'grid_'+k: v for k, v in links.items()}
    data['month'] = np.full(len(links['weight']), t.month)
    x, w = grid_features(data)
    p = ref.predict(model, x).reshape(w.shape)
    nodes = {'raw': p, **{k: apply(p, t, coeffs[k]) for k in ('global', 'seasonal')}}
    return {k: np.clip((v*w).sum(1), 0., 1.) for k, v in nodes.items()}


def forecasts(stable, net, flow, plan, grid, shared, device):
    cfg = pinned(STABLE, plan['stable_plan'])
    other = baseline(net, flow, cfg, grid, shared, device)
    meta = pinned(net/'cache/manifest.json', cfg['cache'])
    lock = pinned(stable/'fit/selected.json', plan['choice'])
    return other, partitions(meta, lock)['validation']


@torch.no_grad()
def validate(root, stable, net, flow, archive, selection, calibration):
    dest = root/'thresholds.json'
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    plan = read_json(PLAN)
    fit = pinned(root/'calibration.json', calibration)
    if fit['plan'] != sha256(PLAN) or fit['test_read'] is not False or fit['validation_targets_read'] is not False:
        raise ValueError('Changed calibration lineage')
    prob = risk_receipt(stable, plan['probability'], plan['choice'])
    model = prob['model']
    core, grid, shared, device = load_core(root, stable, net, selection)
    control, windows = forecasts(stable, net, flow, plan, grid, shared, device)
    index = pinned(archive/'inputs/index.json', fit['receipt'])
    val = index['files']['validation']
    x = read_arrays(verified(archive/'inputs/validation.npz', val['sha256']), limit=64*1024**2)
    _, y, flow_alarm, groups, issue = ref._split(x)
    if len(y) != 7547 or y.sum() != 1284 or not np.array_equal(np.unique(issue), np.arange(16)):
        raise ValueError('Different validation sample')
    p = {'stable': evaluate(model, x), **{k: np.full(len(y), np.nan) for k in ('raw', 'global', 'seasonal')}}
    traces = []
    for i, (w, expected) in enumerate(zip(windows, prob['forecasts']['validation'], strict=True)):
        t = utc(w['issue'])
        mask = issue == i
        a, _ = load(local_path(net/'cache', w['file']), w['digest'])
        if (utc(a['issue']) != t or t.year != 2025 or utc(expected['issue']) != t
                or not np.all(x['month'][mask] == t.month) or mask.sum() != expected['pairs']):
            raise ValueError('Shifted validation case')
        nets = dict(new=core, base=control)
        _, fields, hashes = rollout(grid, a, device, nets)
        if hashes['base'] != expected['uv_sha256']['base']:
            raise ValueError('Changed thermal control')
        uv = fields['new'][..., 2:4].masked_fill(~above_terrain(fields, core.terrain), float('nan'))
        coords = np.column_stack([x[k][mask] for k in ('lat', 'lon', 'pa', 'hours')])
        links = stencil(grid, uv.cpu().numpy(), coords)
        for k in ('weight', 'lat', 'pa', 'hours'):
            if not np.array_equal(links[k], x['grid_'+k][mask]):
                raise ValueError('Changed validation support')
        for k, values in mapped(model, fit, t, links).items():
            p[k][mask] = values
        traces.append(dict(issue=w['issue'], window=w['digest'], uv=hashes))
    cuts = dict(stable=model['threshold'])
    stable_alarm = p['stable'] >= cuts['stable']
    scores = {}
    for k, values in p.items():
        if k != 'stable':
            cuts[k] = threshold(y, values, stable_alarm, flow_alarm, groups['season'], groups['lead'])
        alarm = values >= cuts[k]
        scores[k] = dict(**ref.metrics(y, values), **counts(y, alarm))
        for axis in ('season', 'lead'):
            scores[k][axis] = {str(v): counts(y[m], alarm[m]) for v in np.unique(groups[axis])
                               for m in [groups[axis] == v]}
        print(k, cuts[k], scores[k]['brier'], scores[k]['hits'], scores[k]['false'], flush=True)
    if (scores['stable']['hits'], scores['stable']['false']) != (612, 191):
        raise ValueError('STABLE72 validation mismatch')
    atomic_json(dest, dict(plan=sha256(PLAN), commit=revision(), selection=selection, calibration=calibration,
                           validation_guard=guard(scores['seasonal'], scores['stable']), validation=scores,
                           thresholds=cuts, windows=traces, test_read=False))
    print('Thresholds', sha256(dest))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('root', 'stable', 'net', 'flow', 'archive'):
        parser.add_argument(key, type=Path)
    parser.add_argument('selection')
    parser.add_argument('calibration')
    validate(**vars(parser.parse_args()))
