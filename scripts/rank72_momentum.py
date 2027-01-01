"""RANK72. Replay meridional anomaly transport on the 22 fixed STABLE72 analyses.

Direct-V intervention only: replace the north component of the rotated,
advected anomaly by the incoming V anomaly before adding the learned tendency.
The same two-component energy projection, exchange and latent feedback follow
in both arms. U can therefore change indirectly. Positive V is local north.
Mass averages of V are diagnostics, not a conserved global Cartesian momentum.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.anomaly_energy import regulate
from global_weather.anomaly_transport import transport
from global_weather.exchange_diagnostics import exchange_diagnostics
from global_weather.flow_core import prepare_flow
from global_weather.interlevel_energy import interlevel
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.anomaly_train import load, move
from scripts.cross72_audit import MONTHS, archive_rows, controls, read_pairs
from scripts.cross72_drift import PLAN as CROSS, RECAL, STAGES, quadrature
from scripts.cross72_rollback import COUNTS, checksum
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.grid72_report import stack
from scripts.guard72_zero import memory
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_issue import source
from scripts.recal72_metrics import LEADS, validate
from scripts.recal72_pairs import wind
from scripts.season72_verify import _fields
from scripts.stable72_train import PLAN as STABLE, archive as open_archive, models

PLAN = Path('experiments/measured-profile-scale/rank72.json')
ARMS = ('stable', 'no_v_transport')
TERMS = (*STAGES, 'background', 'roundoff', 'total')


def resources(device):
    result = memory(device)
    if result['peak_rss'] > 24*2**30:
        raise MemoryError('RANK72 momentum RAM limit exceeded')
    return result


def advect(core, delta, a, disable):
    """Semi-Lagrangian departure stencil frozen at t0, all levels, 10800 s."""
    result = (1-core.advection)*delta + core.advection*transport(delta, a)
    if disable:
        result[..., 3] = delta[..., 3]
    return result


@torch.no_grad()
def replay(core, a, area, reference, disable):
    """Return masked winds, signed mass means, and full-support energy checks."""
    if (core.training or core.decay != 0 or core.advection != .0625 or core.tendency_scale != .125
            or core.upper_hpa != 100 or core.fraction != .04):
        raise ValueError('Changed STABLE72 operator')
    mass, edges = core.supported_mass(a), core.fractions(a)
    support = np.isfinite(reference).all(axis=(0, 3))
    q, labels = quadrature(area, mass.cpu().numpy(), support)
    layers = [r['layer'] for r in labels if r['weighting'] == 'mass']
    weights = torch.from_numpy(q[1::2]).to(mass.device)
    state, delta = a['state'], a['delta']
    winds, projected, trace = [delta[..., 2:4]], [], []
    for _ in LEADS:
        state, scale = core.latent_step(state, delta, a)
        carried = advect(core, delta, a, disable)
        proposal = carried + (.04*core.tendency_scale)*scale*torch.tanh(core.change(state))
        limited = regulate(winds[-1], proposal[..., 2:4], mass)
        after = interlevel(limited, mass, core.fraction, upper_hpa=core.upper_hpa, edge_fraction=edges)
        # Cast endpoints before differencing to attribute each float32 rounding
        # to the substep where it occurred.
        stages = torch.stack((delta[..., 3], carried[..., 3], proposal[..., 3], limited[..., 1], after[..., 1]))
        trace.append(stages.double().diff(dim=0))
        projected.append(limited)
        winds.append(after)
        delta = torch.cat((proposal[..., :2], after, proposal[..., 4:]), -1)
    check = exchange_diagnostics(mass, winds, projected, core.fraction,
                                 upper_hpa=core.upper_hpa, edge_fraction=edges)
    anomalies = torch.stack(winds)
    bg = a['background'][..., 2:4]
    uv = bg + anomalies
    if (reference.shape != uv.shape or np.isinf(reference).any() or not torch.isfinite(uv).all()
            or not torch.isfinite(delta).all() or not torch.isfinite(state).all()):
        raise ValueError('Invalid trajectory')
    # All changes are cumulative relative to t0. Normalized weights are
    # proportional to area * dp / g on the same cells throughout the run.
    def change(x):
        return x[1:]-x[:1]
    v, b, d = (x[..., 1].double() for x in (uv, bg, anomalies))
    extra = torch.stack((change(b), change(v-b-d), change(v)), dim=1)
    parts = torch.cat((torch.stack(trace).cumsum(0), extra), 1)
    residual = (parts[:, :-1].sum(1)-parts[:, -1]).abs().max().item()
    if not np.isfinite(residual) or residual > 1.e-10:
        raise ValueError('Unclosed V budget')
    means = (parts.flatten(2) @ weights.T).cpu().numpy()
    rms = (parts[:, 0].square().flatten(1) @ weights.T).sqrt().cpu().numpy()
    if disable and np.any(rms):
        raise ValueError('Direct V transport still active')
    result = uv.cpu().numpy()
    masked = ~np.isfinite(reference)
    result[masked] = reference[masked]
    if not np.array_equal(result[0], reference[0], equal_nan=True):
        raise ValueError('Changed analysis')
    if not disable and checksum(result) != checksum(reference):
        raise ValueError('STABLE72 wind replay mismatch')
    result.setflags(write=False)
    budget = dict(closure_ms=residual, checked_steps=check['checked_steps'],
                  max_step_excess_j=check['max_step_excess_j'], energy_j=check['total_j'],
                  hours=check['hours'], max_impulse_error=check['exchange']['max_relative_impulse_error'],
                  max_column_error=check['exchange']['max_relative_column_momentum_error'])
    return result, {layer: np.column_stack((means[:, :, i], rms[:, i]))
                    for i, layer in enumerate(layers)}, budget


def issue(stable, net, archive, exchange, high, seal):
    cfg, meta, grid, shared, device = open_archive(net)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    spec = read_json(RECAL)
    plan = read_json(PLAN)
    if (sha256(STABLE) != spec['stable_plan'] or grid.fingerprint != seal['grid']
            or spec['stable_plan'] != plan['stable_plan'] or spec['choice'] != plan['choice']
            or read_json(CROSS)['pairs'] != plan['pairs'] or plan['budget']['vram_gib'] != 3):
        raise ValueError('Changed STABLE72 or grid')
    core = models(stable, spec['choice'], cfg, grid, shared, device)['new']
    fields, receipts, traces = {}, {}, {arm: [] for arm in ARMS}
    for cohort, parent, original in [('exchange', exchange, archive), ('high', high, stable),
                                      ('late', archive/'late', archive/'late')]:
        dates, init, prior = source(cohort, parent, original, grid, meta)
        name = 'new' if cohort == 'high' else 'stable'
        if len(dates) != COUNTS[cohort]:
            raise ValueError('Incomplete calendar')
        for t in dates:
            key = stamp(t, 'both')
            src, old, row = init['cases'][key], prior['cases'][key], seal['cases'][key]
            path, h = ('wide.pt', src['wide']) if cohort == 'high' else ('analysis.pt', src['field'])
            a = load(parent/'initial'/key/path, h)
            if (utc(a['issue']) != t or key in receipts or row['cohort'] != cohort
                    or row['reference'] != old['files'][name] or row['initial'] != prior['initial']
                    or src['sites'] != old['input_sites'] or src['sites'] != row['input_sites']):
                raise ValueError('Changed analysis, calendar or panel reference')
            base = _fields(original/'issued'/key, old, grid, (name,))[name][..., 2:4]
            x = move(prepare_flow(grid, a, shared['terrain'].cpu()), device)
            energy, hashes = {}, {}
            for arm in ARMS:
                uv, trace, energy[arm] = replay(core, x, grid.areas_m2, base, arm != 'stable')
                hashes[arm] = checksum(uv)
                traces[arm].append(trace)
                if arm != 'stable':
                    fields[cohort, t] = uv
                resources(device)
            receipts[key] = dict(analysis=h, reference=row['reference'], cohort=cohort, energy=energy, uv=hashes)
            print('Issued', key, hashes, flush=True)
    if len(receipts) != 22 or set(receipts) != set(seal['cases']):
        raise ValueError('Incomplete issuance')
    columns = (*TERMS, 'rms_transport')
    diagnostics = {}
    for arm, cases in traces.items():
        diagnostics[arm] = {layer: {key: column.tolist() for key, column in zip(
            columns, np.mean([case[layer] for case in cases], axis=0).T, strict=True)}
            for layer in cases[0]}
    return grid, fields, receipts, device, diagnostics


def collocate(grid, t, block, ref, uv, coords, z):
    if not np.array_equal(np.isfinite(uv), np.isfinite(ref[..., 2:4])) or np.isinf(z).any():
        raise ValueError('Different mask or invalid height')
    field = np.full(ref.shape, np.nan, dtype=ref.dtype)
    field[..., 2:4] = uv
    baseline = np.column_stack((block['stable_u'], block['stable_v']))
    alt, error = wind(grid, t, ref, field, coords, baseline)
    if error != 0:
        raise ValueError('Changed STABLE72 sampling')
    data = dict(lead=block['lead'], obs=block['v'], z=z, pressure=block['pressure'],
                season=np.full(len(z), MONTHS[t.month-1]), no_v_transport=alt[:, 1])
    for method in ('stable', 'flow', 'persistence', 'noaa', 'gfs'):
        if method+'_v' in block:
            data[method] = block[method+'_v']
    return data


def interval(parts, upper):
    """Bootstrap paired pooled V errors over complete releases, never individual levels."""
    stats = []
    for x in parts:
        mask = x['z'] > 25000. if upper else slice(None)
        errors = [(x[k]-x['obs'])[mask] for k in ARMS]
        stats.append([len(errors[0]), *(v for e in errors for v in (e.sum(), e@e))])
    if sum(s[0] > 0 for s in stats) < 2:
        return None
    rng = np.random.default_rng(461)
    draw = rng.integers(len(stats), size=(2000, len(stats)))
    n, a, aa, b, bb = np.array(stats)[draw].sum(axis=1).T
    keep = n > 0
    change = np.sqrt(bb[keep]/n[keep])-np.sqrt(aa[keep]/n[keep])
    shift = (np.abs(b[keep])-np.abs(a[keep]))/n[keep]
    return dict(valid=int(keep.sum()), rmse_v=np.percentile(change, [2.5, 97.5]).tolist(),
                abs_bias_v=np.percentile(shift, [2.5, 97.5]).tolist())


def scores(x, mask):
    row = dict(n=int(mask.sum()), missing_z=int(np.isnan(x['z'][mask]).sum()))
    for k in (*ARMS, 'flow', 'persistence', 'noaa', 'gfs'):
        if k not in x:
            continue
        e = x[k][mask]-x['obs'][mask]
        if not np.isfinite(e).all():
            raise ValueError('Incomplete common support')
        row[k] = dict(bias_v=float(e.mean()) if len(e) else None,
                      rmse_v=float(np.sqrt(np.mean(e**2))) if len(e) else None)
    return row


def summarize(samples):
    rows, uncertainty, point_gate = [], {}, {}
    for cohort in (*COUNTS, 'all'):
        group = [x for (c, _), x in samples.items() if cohort in (c, 'all')]
        if cohort == 'all':
            group = [{k: v for k, v in x.items() if k != 'gfs'} for x in group]
        x = stack(group)
        p = x['pressure']
        masks = dict(all=np.ones(len(p), bool), above_25km=x['z'] > 25000., p_gt_300=p > 300,
                     p_le_100=p <= 100, p_100_300=(p > 100) & (p <= 300))
        for season in sorted(set(x['season'])):
            masks[str(season)] = x['season'] == season
        for label, mask in masks.items():
            for h in (('all', *LEADS) if label in ('all', 'above_25km') else ('all',)):
                select = mask if h == 'all' else mask & (x['lead'] == h)
                rows.append(dict(cohort=cohort, slice=label, lead=h, **scores(x, select)))
        uncertainty[cohort] = dict(all=interval(group, False), above_25km=interval(group, True))
        full, upper = (scores(x, masks[k]) for k in ('all', 'above_25km'))
        ref, candidate = (upper[k] for k in ARMS)
        point_gate[cohort] = bool(upper['n'] and candidate['rmse_v'] < ref['rmse_v']
                                  and abs(candidate['bias_v']) < abs(ref['bias_v'])
                                  and full['no_v_transport']['rmse_v'] <= full['stable']['rmse_v'])
    return rows, uncertainty, point_gate


def verify(grid, fields, receipts, seal, recal, stable, archive, loss, device):
    pairs = pinned(recal/'pairs/index.json', read_json(CROSS)['pairs'])
    if (pairs['plan'] != sha256(RECAL) or pairs['issued'] != sha256(recal/'issued/issued.json')
            or pairs['thresholds'] != seal['thresholds'] or set(pairs['checks']) != set(receipts)):
        raise ValueError('Changed RECAL72 pairs')
    folders = dict(exchange=archive, high=loss/'paired', late=archive/'late')
    originals = dict(folders, high=stable)
    panels = {c: controls(folder, c) for c, folder in folders.items()}
    samples, paths = {}, set()
    for (cohort, t), uv in fields.items():
        key = stamp(t, 'both')
        name = f'{cohort}/{t:%Y%m%dT%H}.npz'
        paths.add(name)
        row = receipts[key]
        arm = 'new' if cohort == 'high' else 'stable'
        ref = _fields(originals[cohort]/'issued'/key, {'files': {arm: row['reference']}}, grid, (arm,))[arm]
        if checksum(uv) != row['uv']['no_v_transport'] or checksum(ref[..., 2:4]) != row['uv']['stable']:
            raise ValueError('Changed issued winds')
        x = validate(read_pairs(recal, name, pairs['files'][name]), gfs=cohort != 'late')
        if len(x['u']) != pairs['checks'][key]['n']:
            raise ValueError('Changed paired coverage')
        coords, z = archive_rows(folders[cohort], panels[cohort], key, x)
        samples[cohort, t] = collocate(grid, t, x, ref, uv, coords, z)
        print('Matched', key, len(z), flush=True)
        resources(device)
    if paths != set(pairs['files']):
        raise ValueError('Incomplete pairing')
    return summarize(samples)


def run(root, recal, stable, net, archive, exchange, high, loss):
    output = root/'momentum.json'
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    digest = sha256(RECAL.parent/'recal72/issued/issued.json')
    seal = pinned(recal/'issued/issued.json', digest)
    if seal['test_read'] is not False or seal['plan'] != sha256(RECAL):
        raise ValueError('Unsealed RECAL72 forecasts')
    grid, fields, receipts, device, diagnostics = issue(stable, net, archive, exchange, high, seal)
    rows, intervals, point_gate = verify(grid, fields, receipts, seal, recal, stable, archive, loss, device)
    result = dict(commit=revision(), plan=sha256(PLAN), issued=digest, pairs=read_json(CROSS)['pairs'],
                  choice=read_json(RECAL)['choice'], grid=grid.fingerprint, device=str(device),
                  retrospective=True, scientific_acceptance=False, test_read=True, inputs=receipts,
                  exact_stable_replays=len(fields), point_gate=point_gate, summaries=rows, **resources(device),
                  mass_means=diagnostics, leads=list(LEADS), intervals=intervals,
                  mechanism='Only direct transport of anomaly V removed. Same regulator and latent feedback.',
                  units='Local northward m/s. IGRA bias = forecast minus observed. Measured heights only.',
                  weighting='Cumulative signed contributions from t0. Fixed supported area*dp/g, equal issues. '
                            'rms_transport is the mean of issue RMS. IGRA scores give one vote per vector.',
                  uncertainty='Off minus STABLE72. 2.5/97.5 percentiles from 2000 issue draws, seed 461.',
                  gate='Lower upper RMSE and absolute bias, no larger full RMSE in each group and pooled.')
    atomic_json(output, result)
    print('Momentum', sha256(output), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('root', 'recal', 'stable', 'net', 'archive', 'exchange', 'high', 'loss'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
