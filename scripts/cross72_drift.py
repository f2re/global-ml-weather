"""Intervene on RECAL72 parameters with fixed STABLE72 initial conditions, without targets.

All effects are positive eastward, in m/s. The state is global in every run.
The area and pressure quadratures apply only to the reported means. Static support
over all 25 times allows signed increments to telescope on exactly the same cells.
"""
from argparse import ArgumentParser
import csv
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from global_weather.anomaly_energy import regulate
from global_weather.anomaly_transport import transport
from global_weather.flow_core import prepare_flow
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.vertical import PRESSURE_HPA
from scripts.anomaly_train import load, move, params, restore
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_issue import PLAN as RECAL, check_field, source
from scripts.recal72_train import STABLE, load_core
from scripts.season72_verify import _fields
from scripts.stable72_train import models

PLAN = RECAL.with_name('cross72.json')
FACTORS = {1: 'weight', 2: 'bias', 4: 'rest'}
STAGES = ('transport', 'learned', 'projection', 'exchange')
LAYERS = ('all', 'p_gt_300', '100_lt_p_le_300', 'p_le_100')


def hybrid(old, new, bits):
    """Use bit 0 for change.weight, bit 1 for change.bias, bit 2 for all other tensors."""
    if (old.keys() != new.keys() or not {'change.weight', 'change.bias'} <= old.keys()
            or bits not in range(8)):
        raise ValueError('Invalid parameter intervention')
    flags = {'change.weight': 1, 'change.bias': 2}
    return {k: new[k] if bits & flags.get(k, 4) else old[k] for k in old}


def effects(values):
    """Allocate the three-way interaction by averaging over all six update orders."""
    if set(values) != set(range(8)):
        raise ValueError('Incomplete factorial experiment')
    base = values[0]
    out = dict(total=values[7]-base, weight_only=values[1]-base, bias_only=values[2]-base,
               change_only=values[3]-base, rest_only=values[4]-base,
               revert_weight=values[6]-base, revert_bias=values[5]-base)
    out['change_rest_interaction'] = out['total']-out['change_only']-out['rest_only']
    shares = {bit: 0. for bit in FACTORS}
    for order in permutations(FACTORS):
        active = 0
        for bit in order:
            shares[bit] = shares[bit] + (values[active | bit]-values[active])/6
            active |= bit
    if not np.allclose(sum(shares.values()), out['total'], rtol=0, atol=1.e-11):
        raise ValueError('Unallocated factorial contrast')
    out.update({'shapley_'+FACTORS[k]: v for k, v in shares.items()})
    return out


def quadrature(area, mass, support):
    """Use either A per supported level or A*dp (g cancels in the mean)."""
    p = np.asarray(PRESSURE_HPA)
    if (area.ndim != 1 or mass.shape != (len(area), len(p)) or support.shape != mass.shape
            or support.dtype != bool or np.any(area <= 0) or np.any(mass < 0)
            or not np.isfinite(area).all() or not np.isfinite(mass).all()):
        raise ValueError('Invalid area, layer mass or wind support')
    layers = (p > 0, p > 300, (p > 100) & (p <= 300), p <= 100)
    result, labels = [], []
    for layer, levels in zip(LAYERS, layers, strict=True):
        keep = support & levels & (mass > 0)
        if not keep.any():
            raise ValueError('Empty pressure layer')
        for label, weights in [('area', area[:, None]), ('mass', mass)]:
            w = np.where(keep, weights, 0.).astype(float)
            labels.append(dict(layer=layer, weighting=label, cells_levels=int(keep.sum()), denominator=float(w.sum())))
            result.append((w/w.sum()).ravel())
    return np.stack(result), labels


def increments(core, a, before, state, regulated, after):
    """Reconstruct FlowCore.step at the actual post-latent state and check the projection."""
    if core.decay != 0 or not core.advection or not core.tendency_scale:
        raise ValueError('Unexpected STABLE72 controls')
    scale = torch.cat((core.std[:, :1], torch.ones_like(core.std[:, 1:2]), core.std[:, 2:]), 1)
    advected = (1-core.advection)*before + core.advection*transport(before, a)
    proposed = advected + (.04*core.tendency_scale)*scale*torch.tanh(core.change(state))
    replay = regulate(before[..., 2:4], proposed[..., 2:4], core.supported_mass(a))
    if not torch.equal(replay, regulated):
        raise ValueError('Energy projection did not reproduce')
    # Cast stage endpoints before differencing so each float32 rounding is
    # attributed to the operator that performed it.
    stages = torch.stack((before[..., 2], advected[..., 2], proposed[..., 2],
                          regulated[..., 0], after[..., 2])).double()
    return stages.diff(dim=0)


def trajectory(core, a, weights, reference=None):
    state, delta = a['state'], a['delta']
    trace, vectors = [], []
    for i in range(25):
        if i:
            before = delta
            state, delta, regulated = core.advance(state, delta, a)
            if reference is not None:
                trace.append(increments(core, a, before, state, regulated, delta))
        # decode() adds the background and preserves U,V through thermal
        # reconciliation. Check that identity against both archived endpoints.
        vectors.append(a['background'][i, ..., 2:4]+delta[..., 2:4])
    uv = torch.stack(vectors)
    if not torch.isfinite(uv).all():
        raise ValueError('Invalid wind trajectory')
    mean = (uv[..., 0].double().flatten(1) @ weights.T).cpu().numpy()
    if reference is None:
        return mean, None
    mask = np.isfinite(reference)
    if not np.array_equal(uv.cpu().numpy()[mask], reference[mask]):
        raise ValueError('Archived wind did not reproduce exactly')
    steps = torch.stack(trace).flatten(2) @ weights.T
    return mean, steps.cumsum(0).cpu().numpy()


def case_rows(core, a, area, old, new, stable, recal):
    check_field(recal, stable)
    mass = core.supported_mass(a).cpu().numpy()
    mask = np.isfinite(stable[..., 2:4]).all(axis=(0, 3))
    q, labels = quadrature(area, mass, mask)
    weights = torch.from_numpy(q).to(core.std.device)
    means, stages = {}, {}
    ends = {0: stable[..., 2:4], 7: recal[..., 2:4]}
    for bits in range(8):
        restore(core, hybrid(old, new, bits))
        means[bits], stages[bits] = trajectory(core, a, weights, ends.get(bits))
    result = effects(means)
    # Revert only the U readout row, keeping changes to other channels.
    rollback = dict(new)
    for name in ('change.weight', 'change.bias'):
        rollback[name] = new[name].clone()
        rollback[name][2] = old[name][2]
    restore(core, rollback)
    result['revert_u_row'] = trajectory(core, a, weights)[0]-means[0]
    stage_delta = stages[7]-stages[0]
    # U is stored as float32 background + anomaly. Its rounding is outside
    # the recurrence, so report it explicitly instead of assigning it to mixing.
    rounding = result['total'][1:]-stage_delta.sum(axis=1)
    if np.max(np.abs(rounding)) > 2.e-5 or any(np.any(v[0]) for v in result.values()):
        raise ValueError('Nonclosing U increment budget or changed initial condition')
    for j, meta in enumerate(labels):
        for i in range(24):
            row = {k: float(v[i+1, j]) for k, v in result.items()}
            row.update({'cumulative_'+k: float(stage_delta[i, n, j]) for n, k in enumerate(STAGES)})
            yield dict(**meta, lead=3*(i+1), **row, decode_rounding=float(rounding[i, j]))


def summarize(rows):
    summaries = []
    effects_start = list(rows[0]).index('total')
    columns = list(rows[0])[effects_start:]
    for cohort, expected in [('all', 22), ('exchange', 8), ('high', 8), ('late', 6)]:
        for lead in (24, 48, 72):
            for layer in LAYERS:
                for weighting in ('area', 'mass'):
                    group = [r for r in rows if r['lead'] == lead and r['layer'] == layer
                             and r['weighting'] == weighting and cohort in ('all', r['cohort'])]
                    if len(group) != expected or len({r['issue'] for r in group}) != expected:
                        raise ValueError('Incomplete per-issue decomposition')
                    mean = {k: float(np.mean([r[k] for r in group])) for k in columns}
                    summaries.append(dict(cohort=cohort, issues=expected, layer=layer, weighting=weighting,
                                          lead=lead, eastward=sum(r['total'] > 0 for r in group), **mean))
    return summaries


@torch.no_grad()
def run(root, recal, stable, net, archive, exchange, high):
    dest = root/'drift'
    dest.mkdir()
    plan = read_json(RECAL)
    cfg = pinned(STABLE, plan['stable_plan'])
    receipt = sha256(RECAL.parent/'recal72/issued/issued.json')
    seal = pinned(recal/'issued/issued.json', receipt)
    if seal['test_read'] is not False or seal['plan'] != sha256(RECAL):
        raise ValueError('Unsealed RECAL72 forecasts')
    core, grid, shared, device = load_core(recal, stable, net, seal['selection'])
    reference = models(stable, plan['choice'], cfg, grid, shared, device)['new']
    old, new = params(reference), params(core)
    meta = pinned(net/'cache/manifest.json', cfg['cache'])
    if grid.fingerprint != seal['grid']:
        raise ValueError('Different forecast grid')
    rows, inputs = [], {}
    for cohort, parent, original in [('exchange', exchange, archive), ('high', high, stable),
                                      ('late', archive/'late', archive/'late')]:
        times, init, previous = source(cohort, parent, original, grid, meta)
        wide = cohort == 'high'
        name = 'new' if wide else 'stable'
        for t in times:
            key = stamp(t, 'both')
            src, prior, candidate = init['cases'][key], previous['cases'][key], seal['cases'][key]
            field, checksum = ('wide.pt', src['wide']) if wide else ('analysis.pt', src['field'])
            a = load(parent/'initial'/key/field, checksum)
            if (utc(a['issue']) != t or candidate['initial'] != previous['initial']
                    or candidate['cohort'] != cohort or candidate['reference'] != prior['files'][name]
                    or src['sites'] != prior['input_sites'] or src['sites'] != candidate['input_sites']):
                raise ValueError('Differing analyses or forecast cohort')
            analysis = move(prepare_flow(grid, a, shared['terrain'].cpu()), device)
            base = _fields(original/'issued'/key, prior, grid, (name,))[name]
            updated = _fields(recal/'issued'/key, candidate, grid, ('new',))['new']
            block = list(case_rows(core, analysis, np.asarray(grid.areas_m2), old, new, base, updated))
            rows.extend(dict(cohort=cohort, issue=key, **r) for r in block)
            inputs[key] = dict(analysis=checksum, stable=prior['files'][name], recal=candidate['files']['new'])
            print(key, 'exact archived UV', block[47], flush=True)
    if len(inputs) != 22 or set(inputs) != set(seal['cases']) or len(rows) != 22*24*8:
        raise ValueError('Incomplete 22-issue replay')
    table = dest/'drift.csv'
    with table.open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(plan=sha256(PLAN), commit=revision(), device=str(device), issued=receipt, inputs=inputs,
                  stable_choice=plan['choice'], recal_selection=seal['selection'], grid=grid.fingerprint,
                  stable_u_bias=float(old['change.bias'][2]), recal_u_bias=float(new['change.bias'][2]),
                  change_u_weight_delta_norm=float((new['change.weight'][2]-old['change.weight'][2]).norm()),
                  columns='All U effects in m/s relative to STABLE72, east positive. Revert means residual after rollback.',
                  support='All times common issued UV intersected with positive initial supported mass.',
                  aggregation='Equal issue means after A or A*dp weighting within each pressure layer.',
                  diagnostic='No targets. Stage contrasts are cumulative operator increments, not independent interventions.',
                  factors=FACTORS, exact_uv_replays=44, files={table.name: sha256(table)},
                  peak_reserved=torch.cuda.max_memory_reserved() if device.type == 'cuda' else 0,
                  test_read=False, scientific_acceptance=False, summaries=summarize(rows))
    atomic_json(dest/'summary.json', result)
    print('Drift decomposition', sha256(dest/'summary.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('root', 'recal', 'stable', 'net', 'archive', 'exchange', 'high'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
