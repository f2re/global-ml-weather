"""Diagnostic U readout rollback on the fixed RECAL72 profile controls.

Finish and hash all 22 free forecasts before opening any verification panel.
Keep masked winds in RAM only. No optimization, model selection or release.
"""
from argparse import ArgumentParser
from hashlib import sha256 as digest
from pathlib import Path

import numpy as np
import torch

from global_weather.flow_core import prepare_flow
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import load, move
from scripts.cross72_audit import controls, read_pairs
from scripts.cross72_drift import PLAN, RECAL
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.grid72_report import stack
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_issue import check_field, source
from scripts.recal72_metrics import validate
from scripts.recal72_pairs import matched, wind
from scripts.recal72_train import STABLE, load_core
from scripts.season72_verify import _fields
from scripts.stable72_train import models

COUNTS = {'exchange': 8, 'high': 8, 'late': 6}
METHODS = ('stable', 'recal', 'rollback')


@torch.no_grad()
def revert(core, stable):
    """Replace the U row of the final linear map, leaving all feedback active."""
    core.change.weight[2].copy_(stable.change.weight[2])
    core.change.bias[2].copy_(stable.change.bias[2])


@torch.no_grad()
def forecast(core, analysis, reference):
    """Project the same global recurrence onto archived, time-varying UV support."""
    state, delta = analysis['state'], analysis['delta']
    result = []
    for i in range(25):
        if i:
            state, delta, _ = core.advance(state, delta, analysis)
        result.append(analysis['background'][i, ..., 2:4]+delta[..., 2:4])
    uv = torch.stack(result).cpu().numpy()
    if uv.shape != reference.shape or not np.isfinite(uv).all():
        raise ValueError('Invalid wind trajectory')
    uv[~np.isfinite(reference)] = np.nan
    if not np.array_equal(uv[0], reference[0], equal_nan=True):
        raise ValueError('Changed initial wind')
    uv.setflags(write=False)
    return uv


def checksum(uv):
    return digest(np.ascontiguousarray(uv, dtype='<f4')).hexdigest()


def issue(recal, stable, net, archive, exchange, high, seal):
    cfg = read_json(RECAL)
    plan = pinned(STABLE, cfg['stable_plan'])
    core, grid, shared, device = load_core(recal, stable, net, seal['selection'])
    if grid.fingerprint != seal['grid']:
        raise ValueError('Wrong grid')
    reference = models(stable, cfg['choice'], plan, grid, shared, device)['new']
    revert(core, reference)
    meta = pinned(net/'cache/manifest.json', plan['cache'])
    fields, receipts = {}, {}
    for cohort, parent, original in [('exchange', exchange, archive), ('high', high, stable),
                                      ('late', archive/'late', archive/'late')]:
        times, init, prior = source(cohort, parent, original, grid, meta)
        name = 'new' if cohort == 'high' else 'stable'
        if len(times) != COUNTS[cohort]:
            raise ValueError('Incomplete forecast group')
        for t in times:
            key = stamp(t, 'both')
            src, old, new = init['cases'][key], prior['cases'][key], seal['cases'][key]
            path, h = ('wide.pt', src['wide']) if cohort == 'high' else ('analysis.pt', src['field'])
            a = load(parent/'initial'/key/path, h)
            if (utc(a['issue']) != t or key in receipts or new['cohort'] != cohort
                    or new['reference'] != old['files'][name] or new['initial'] != prior['initial']
                    or src['sites'] != old['input_sites'] or src['sites'] != new['input_sites']):
                raise ValueError('Changed initial conditions or calendar')
            base = _fields(original/'issued'/key, old, grid, (name,))[name]
            current = _fields(recal/'issued'/key, new, grid, ('new',))['new']
            check_field(current, base)
            x = move(prepare_flow(grid, a, shared['terrain'].cpu()), device)
            uv = forecast(core, x, current[..., 2:4])
            fields[cohort, t] = uv
            receipts[key] = dict(analysis=h, stable=new['reference'], recal=new['files']['new'],
                                 rollback_uv=checksum(uv))
            print('Issued', key, receipts[key]['rollback_uv'], flush=True)
    if len(receipts) != 22 or set(receipts) != set(seal['cases']):
        raise ValueError('Incomplete forecast set')
    return grid, fields, receipts, device


def collocate(grid, t, uv, current, batch, sealed):
    coords = batch['coords']
    observed = np.column_stack((sealed['u'], sealed['v']))
    stable = np.column_stack((sealed['stable_u'], sealed['stable_v']))
    expected = np.column_stack((sealed['new_u'], sealed['new_v']))
    if (not np.array_equal(observed, batch['obs']) or not np.array_equal(stable, batch['stable'])
            or not np.array_equal(coords[:, 0], sealed['lat'])
            or not np.array_equal(coords[:, 2]/100., sealed['pressure'])
            or not np.array_equal(3*np.ceil(coords[:, 3]/3), sealed['lead'])
            or not np.array_equal(np.isfinite(uv), np.isfinite(current[..., 2:4]))):
        raise ValueError('Changed wind sample or mask')
    # Only winds are scored. Do not attribute the archived omega to a changed trajectory.
    field = np.full(current.shape, np.nan, dtype=current.dtype)
    field[..., 2:4] = uv
    sampled, difference = wind(grid, t, current, field, coords, expected)
    if difference != 0:
        raise ValueError('RECAL72 profile replay was not exact')
    return dict(lead=sealed['lead'], obs=observed, stable=stable, recal=expected, rollback=sampled)


def scores(data, lead):
    mask = np.ones(len(data['lead']), bool) if lead == 'all' else data['lead'] == lead
    if not mask.any():
        return None
    scores = {}
    for method in METHODS:
        error = data[method][mask].astype(float)-data['obs'][mask]
        if not np.isfinite(error).all():
            raise ValueError('Invalid profile error')
        values = {}
        for name, component in zip('uv', error.T, strict=True):
            values['bias_'+name] = float(component.mean())
            values['rmse_'+name] = float(np.sqrt(np.mean(component**2)))
        scores[method] = values
    for a, b in [('recal', 'stable'), ('rollback', 'recal'), ('rollback', 'stable')]:
        scores[a+'_minus_'+b] = {k: scores[a][k]-v for k, v in scores[b].items()}
    return dict(n=int(mask.sum()), **scores)


def summarize(samples):
    summaries, empty = [], []
    for cohort in ('all', *COUNTS):
        group = {k: x for (c, k), x in samples.items() if cohort in ('all', c)}
        data = stack(list(group.values()))
        for lead in ('all', 24, 48, 72):
            absent = [k for k, x in group.items() if lead != 'all' and not (x['lead'] == lead).any()]
            row = dict(cohort=cohort, lead=lead, issues=len(group)-len(absent))
            if absent:
                empty.append(dict(**row, missing=absent))
            values = scores(data, lead)
            if values is not None:
                summaries.append(dict(**row, **values))
    return summaries, empty


def verify(grid, fields, receipts, seal, recal, archive, loss):
    pairs = pinned(recal/'pairs/index.json', read_json(PLAN)['pairs'])
    if (pairs['plan'] != sha256(RECAL) or pairs['issued'] != sha256(recal/'issued/issued.json')
            or pairs['thresholds'] != seal['thresholds'] or set(pairs['checks']) != set(receipts)):
        raise ValueError('Changed RECAL72 pairs')
    folders = {'exchange': archive, 'high': loss/'paired', 'late': archive/'late'}
    panels = {k: controls(folder, k) for k, folder in folders.items()}
    samples, paths = {}, set()
    for (cohort, t), uv in fields.items():
        key = stamp(t, 'both')
        name = f'{cohort}/{t:%Y%m%dT%H}.npz'
        paths.add(name)
        if checksum(uv) != receipts[key]['rollback_uv']:
            raise ValueError('Changed rollback field')
        current = _fields(recal/'issued'/key, seal['cases'][key], grid, ('new',))['new']
        data = matched(folders[cohort], panels[cohort], key, cohort)
        sealed = validate(read_pairs(recal, name, pairs['files'][name]), gfs=cohort != 'late')
        if len(sealed['u']) != pairs['checks'][key]['n']:
            raise ValueError('Unexpected control sample size')
        block = collocate(grid, t, uv, current, data, sealed)
        samples[cohort, key] = block
        receipts[key].update(n=len(block['lead']), pairs=pairs['files'][name])
        print('Matched', key, len(block['lead']), flush=True)
    if paths != set(pairs['files']):
        raise ValueError('Incomplete pair calendar')
    return summarize(samples)


def run(root, recal, stable, net, archive, exchange, high, loss):
    output = root/'rollback.json'
    if output.exists():
        raise FileExistsError(output)
    receipt = sha256(RECAL.parent/'recal72/issued/issued.json')
    seal = pinned(recal/'issued/issued.json', receipt)
    if seal['test_read'] is not False or seal['plan'] != sha256(RECAL):
        raise ValueError('Unsealed forecasts')
    grid, fields, receipts, device = issue(recal, stable, net, archive, exchange, high, seal)
    summaries, empty = verify(grid, fields, receipts, seal, recal, archive, loss)
    result = dict(commit=revision(), plan=sha256(PLAN), issued=receipt, pairs=read_json(PLAN)['pairs'],
                  grid=grid.fingerprint, device=str(device), selection=seal['selection'], inputs=receipts,
                  peak_reserved=torch.cuda.max_memory_reserved() if device.type == 'cuda' else 0,
                  intervention='Only change.weight[2] and change.bias[2] restored from STABLE72.',
                  hashes='SHA256 over C-order little-endian float32 [25, cell, 37, UV], masked with NaN.',
                  aggregation='One vote per paired vector. Bias = forecast minus observation in m/s. Leads round up to 3 h.',
                  diagnostic_only=True, scientific_acceptance=False, test_read=True, exact_recal_replays=len(fields),
                  summaries=summaries, empty=empty)
    atomic_json(output, result)
    print('Rollback', sha256(output), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('root', 'recal', 'stable', 'net', 'archive', 'exchange', 'high', 'loss'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
