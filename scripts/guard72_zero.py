"""GUARD72. Isolate explicit interlevel exchange and subsequent refitting.

Replay STABLE72 and two ablations from each of the 22 original analyses before
opening the fixed IGRA panels. Only the winds are evaluated. Anomaly kinetic
energy on fixed supported masses is not the energy of the full atmosphere.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np
import torch

from global_weather.flow_core import prepare_flow
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.stable_exchange import evolve
from scripts import loss72_core as loss72
from scripts.alert_metrics import counts
from scripts.anomaly_train import load, move
from scripts.cross72_audit import MONTHS, archive_rows, controls, read_pairs
from scripts.cross72_drift import PLAN as CROSS, RECAL
from scripts.cross72_rollback import COUNTS, checksum
from scripts.energy_issuance import stamp
from scripts.flow72_validate import revision
from scripts.grid72_report import stack
from scripts.prepare_qc_retraining import pinned
from scripts.recal72_issue import source
from scripts.recal72_metrics import LEADS, validate
from scripts.recal72_pairs import wind
from scripts.season72_verify import _fields
from scripts.stable72_train import PLAN as STABLE, archive as open_archive, models
from scripts.strata72_train import restore_epoch

PLAN = Path('experiments/measured-profile-scale/guard72.json')
PARENT = 'f427f67bbe292ed87686ef453c06c208a58d985a'
ARMS = ('off', 'zero')


def memory(device):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    reserved = torch.cuda.max_memory_reserved() if device.type == 'cuda' else 0
    if rss > 32*2**30 or reserved > 3*2**30:
        raise MemoryError('GUARD72 resource budget exceeded')
    return dict(peak_rss=rss, peak_reserved=reserved)


def load_zero(loss, cfg, grid, shared, device):
    """Require the entire LOSS72 execution tree plus the sole later RECAL72 addition."""
    issued = read_json(loss72.PLAN.parent/'loss72/issued/issued.json')
    if issued['test_read'] is not False or issued['plan'] != sha256(loss72.PLAN):
        raise ValueError('Changed LOSS72 issuance')
    lock = pinned(loss/'fit/selected.json', issued['choice'])
    loss72.selected_epochs(lock, cfg)
    ident = dict(loss72.identity(cfg, device), commit=lock['identity']['commit'])
    # The historical loader checks scripts/*train.py. The only change through
    # PARENT must be the *addition* of the independent recalibration script.
    paths = ['global_weather', 'scripts/*train.py', 'scripts/exchange72_targets.py',
             'scripts/high72_calendar.py', 'scripts/loss72_core.py', 'scripts/flow72_validate.py']
    delta = subprocess.check_output(['git', 'diff', '--name-status', ident['commit'], PARENT,
                                     '--', *paths], text=True)
    if delta != 'A\tscripts/recal72_train.py\n':
        raise ValueError('Changed historical LOSS72 sources')
    subprocess.run(['git', 'diff', '--exit-code', PARENT, '--', *paths], check=True)
    loss72.verify_files(loss/'fit', lock, ident, loss72.ARMS)
    core = loss72.core_for(grid, shared, device, cfg, 'zero')
    row = lock['selected']['zero']
    restore_epoch(core, loss/'fit/zero', row, ident, 'zero')
    return core.eval(), issued, row['sha256']


def disable(stable):
    """Set only the explicit post-projection mixing cap to zero."""
    if stable.fraction != .04 or stable.upper_hpa != 100:
        raise ValueError('Unexpected STABLE72 exchange policy')
    off = deepcopy(stable)
    off.fraction = 0.
    return off


def check_energy(budget, *, closed):
    """Verify impulse, work and exact zero dissipation on every closed step."""
    e = budget['exchange']
    if (budget['checked_steps'] != 24 or e['hours'] != list(LEADS) or e['upper_hpa'] != 100
            or e['closed_level_max_change_ms'] != 0 or e['fraction'] != (0. if closed else .04)):
        raise ValueError('Changed exchange policy or coverage')
    if closed:
        terms = [e[k] for k in ('work_j', 'increment_energy_j', 'dissipation_j')]
        if (e['stability']['active'] or e['stability']['max_fraction'] != 0
                or np.shape(terms) != (3, 24) or np.any(terms)
                or e['max_relative_impulse_error'] != 0 or np.any(e['net_level_change_j'])):
            raise ValueError('Nonzero exchange in closed trajectory')
    return dict(hours=budget['hours'], total_j=budget['total_j'], checked_steps=budget['checked_steps'],
                max_step_excess_j=budget['max_step_excess_j'], exchange=e)


def forecast(core, x, reference, *, closed):
    raw, diagnostics = evolve(core, x)
    budget = check_energy(diagnostics, closed=closed)
    uv = raw[..., 2:4].copy()
    if uv.shape != reference.shape or np.isinf(reference).any() or not np.isfinite(uv).all():
        raise ValueError('Invalid wind trajectory')
    masked = ~np.isfinite(reference)
    uv[masked] = reference[masked]
    if not np.array_equal(uv[0], reference[0], equal_nan=True):
        raise ValueError('Changed initial wind')
    if not closed and checksum(uv) != checksum(reference):
        raise ValueError('STABLE72 replay mismatch')
    uv.setflags(write=False)
    return uv, budget


def issue(stable, net, archive, exchange, high, loss, seal):
    cfg, meta, grid, shared, device = open_archive(net)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    memory(device)
    spec = read_json(RECAL)
    if (grid.fingerprint != seal['grid'] or spec['choice'] != loss72.REFERENCE
            or sha256(STABLE) != spec['stable_plan'] or spec['stable_plan'] != read_json(CROSS)['stable_plan']):
        raise ValueError('Wrong grid or STABLE72 reference')
    ref = models(stable, spec['choice'], cfg, grid, shared, device)['new']
    zero, previous, checkpoint = load_zero(loss, cfg, grid, shared, device)
    if (previous['parent'] != sha256(stable/'issued/issued.json')
            or previous['grid'] != grid.fingerprint or len(previous['cases']) != COUNTS['high']):
        raise ValueError('Changed LOSS72 high cohort')
    cores = dict(stable=ref, off=disable(ref), zero=zero)
    selection = pinned(stable/'fit/selected.json', spec['choice'])['selected']['new']['sha256']
    fields, receipts = {}, {}
    for cohort, parent, original in [('exchange', exchange, archive), ('high', high, stable),
                                      ('late', archive/'late', archive/'late')]:
        times, init, prior = source(cohort, parent, original, grid, meta)
        name = 'new' if cohort == 'high' else 'stable'
        if len(times) != COUNTS[cohort]:
            raise ValueError('Incomplete forecast group')
        for t in times:
            key = stamp(t, 'both')
            src, old, current = init['cases'][key], prior['cases'][key], seal['cases'][key]
            path, h = ('wide.pt', src['wide']) if cohort == 'high' else ('analysis.pt', src['field'])
            a = load(parent/'initial'/key/path, h)
            if (utc(a['issue']) != t or key in receipts or current['cohort'] != cohort
                    or current['reference'] != old['files'][name] or current['initial'] != prior['initial']
                    or src['sites'] != old['input_sites'] or src['sites'] != current['input_sites']):
                raise ValueError('Changed initial conditions or calendar')
            base = _fields(original/'issued'/key, old, grid, (name,))[name][..., 2:4]
            x = move(prepare_flow(grid, a, shared['terrain'].cpu()), device)
            uv, energy = {}, {}
            for arm, core in cores.items():
                uv[arm], energy[arm] = forecast(core, x, base, closed=arm != 'stable')
                memory(device)
            fields[cohort, t] = {k: uv[k] for k in ARMS}
            receipts[key] = dict(analysis=h, reference=current['reference'], cohort=cohort,
                                 energy=energy, uv={k: checksum(v) for k, v in uv.items()})
            if cohort == 'high':
                prior_zero = previous['cases'][key]
                original_zero = _fields(loss/'issued'/key, prior_zero, grid, ('zero',))['zero']
                if (src['sites'] != prior_zero['input_sites']
                        or checksum(original_zero[..., 2:4]) != receipts[key]['uv']['zero']):
                    raise ValueError('LOSS72 zero replay mismatch')
                receipts[key]['zero_reference'] = prior_zero['files']['zero']
            print('Issued', key, receipts[key]['uv'], flush=True)
    if len(receipts) != 22 or set(receipts) != set(seal['cases']):
        raise ValueError('Incomplete forecast set')
    checkpoints = dict(stable=selection, off=selection, zero=checkpoint, loss_selection=previous['choice'])
    return grid, fields, receipts, device, checkpoints


def collocate(grid, t, uv, reference, coords, z, sealed):
    if set(uv) != set(ARMS) or np.isinf(z).any():
        raise ValueError('Invalid winds or IGRA heights')
    data = dict(lead=sealed['lead'], z=z, obs=np.column_stack((sealed['u'], sealed['v'])),
                pressure=sealed['pressure'], lat=sealed['lat'], season=np.full(len(z), MONTHS[t.month-1]))
    for method in ('stable', 'flow', 'persistence', 'noaa', 'gfs'):
        if method+'_u' in sealed:
            data[method] = np.column_stack((sealed[method+'_u'], sealed[method+'_v']))
    field = np.full(reference.shape, np.nan, dtype=reference.dtype)
    for k, values in uv.items():
        if not np.array_equal(np.isfinite(values), np.isfinite(reference[..., 2:4])):
            raise ValueError('Changed wind mask')
        field[..., 2:4] = values
        data[k], error = wind(grid, t, reference, field, coords, data['stable'])
        if error != 0:
            raise ValueError('STABLE72 vector replay mismatch')
    return data


def scores(data, mask):
    obs = data['obs'][mask].astype(float)
    truth = np.hypot(*obs.T) >= 30.
    out = dict(n=len(obs), events=int(truth.sum()), missing_z=int(np.isnan(data['z'][mask]).sum()))
    for k in ('stable', *ARMS, 'flow', 'persistence', 'noaa', 'gfs'):
        if k == 'gfs' and k not in data:
            continue
        uv = data[k][mask].astype(float)
        error = uv - obs
        if not np.isfinite(error).all():
            raise ValueError('Incomplete common support')
        row = counts(truth, np.hypot(*uv.T) >= 30.)
        for axis, e in zip('uv', error.T, strict=True):
            row['rmse_'+axis] = float(np.sqrt(np.mean(e**2))) if len(e) else None
            row['bias_'+axis] = float(e.mean()) if len(e) else None
        out[k] = row
    return out


def summarize(samples):
    rows = []
    for cohort in (*COUNTS, 'all'):
        group = [x for (c, _), x in samples.items() if cohort in (c, 'all')]
        if cohort == 'all':
            # The late cohort has no GFS. Do not pool the smaller GFS denominator here.
            group = [{k: v for k, v in x.items() if k != 'gfs'} for x in group]
        data = stack(group)
        p = data['pressure']
        slices = dict(all=np.ones(len(p), bool), above_25km=data['z'] > 25000.,
                      arctic=data['lat'] >= 66.5, p_gt_300=p > 300,
                      p_le_100=p <= 100, p_100_300=(p > 100) & (p <= 300))
        for season in sorted(set(data['season'])):
            slices[str(season)] = data['season'] == season
        for label, mask in slices.items():
            leads = ('all', *LEADS) if label in ('all', 'above_25km') else ('all',)
            for lead in leads:
                sel = mask if lead == 'all' else mask & (data['lead'] == lead)
                rows.append(dict(cohort=cohort, slice=label, lead=lead, **scores(data, sel)))
    return rows


def verify(grid, fields, receipts, seal, recal, stable, archive, loss, device):
    pairs = pinned(recal/'pairs/index.json', read_json(CROSS)['pairs'])
    if (pairs['plan'] != sha256(RECAL) or pairs['issued'] != sha256(recal/'issued/issued.json')
            or pairs['thresholds'] != seal['thresholds'] or set(pairs['checks']) != set(receipts)):
        raise ValueError('Changed RECAL72 pairs')
    folders = {'exchange': archive, 'high': loss/'paired', 'late': archive/'late'}
    originals = dict(folders, high=stable)
    panels = {c: controls(folder, c) for c, folder in folders.items()}
    samples, paths = {}, set()
    for (cohort, t), uv in fields.items():
        key = stamp(t, 'both')
        name = f'{cohort}/{t:%Y%m%dT%H}.npz'
        paths.add(name)
        receipt = receipts[key]
        arm = 'new' if cohort == 'high' else 'stable'
        ref = _fields(originals[cohort]/'issued'/key, {'files': {arm: receipt['reference']}}, grid, (arm,))[arm]
        if any(checksum(v) != receipt['uv'][k] for k, v in dict(uv, stable=ref[..., 2:4]).items()):
            raise ValueError('Changed issued winds')
        block = validate(read_pairs(recal, name, pairs['files'][name]), gfs=cohort != 'late')
        if len(block['u']) != pairs['checks'][key]['n']:
            raise ValueError('Changed IGRA support')
        coords, z = archive_rows(folders[cohort], panels[cohort], key, block)
        samples[cohort, key] = collocate(grid, t, uv, ref, coords, z, block)
        receipt.update(n=len(z), pairs=pairs['files'][name])
        print('Matched', key, len(z), flush=True)
        memory(device)
    if paths != set(pairs['files']):
        raise ValueError('Incomplete pair calendar')
    return summarize(samples)


def run(root, recal, stable, net, archive, exchange, high, loss):
    output = root/'zero.json'
    if output.exists():
        raise FileExistsError(output)
    cfg = read_json(PLAN)
    if cfg['parent'] != PARENT or cfg['budget']['vram_gib'] != 3 or cfg['budget']['ram_gib'] != 32:
        raise ValueError('Changed parent or budget')
    receipt = sha256(RECAL.parent/'recal72/issued/issued.json')
    seal = pinned(recal/'issued/issued.json', receipt)
    if seal['test_read'] is not False or seal['plan'] != sha256(RECAL):
        raise ValueError('Unsealed forecasts')
    grid, fields, receipts, device, checkpoints = issue(stable, net, archive, exchange, high, loss, seal)
    summaries = verify(grid, fields, receipts, seal, recal, stable, archive, loss, device)
    result = dict(commit=revision(), plan=sha256(PLAN), cross=sha256(CROSS), issued=receipt,
                  pairs=read_json(CROSS)['pairs'], grid=grid.fingerprint, device=str(device),
                  inputs=receipts, checkpoints=checkpoints, **memory(device),
                  intervention='off: STABLE72 cap 0 at inference. zero: archived LOSS72 fit with cap 0.',
                  energy='Wind anomaly energy (J), fixed supported mass. No thermal or mass budget.',
                  hashes='SHA256 over C-order little-endian float32 [25, cell, 37, UV], masked with NaN.',
                  aggregation='One vote per IGRA vector. Forecast minus observation (m/s), lead rounded up to 3 h.',
                  event='Wind magnitude >=30 m/s. Heights from IGRA only. GFS absent in late and pooled.',
                  retrospective=True, diagnostic_only=True, scientific_acceptance=False, test_read=True,
                  exact_stable_replays=len(fields), summaries=summaries,
                  exact_zero_replays=sum('zero_reference' in r for r in receipts.values()))
    atomic_json(output, result)
    print('Zero', sha256(output), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('root', 'recal', 'stable', 'net', 'archive', 'exchange', 'high', 'loss'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
