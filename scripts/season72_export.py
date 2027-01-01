"""Write sealed seasonal isobaric forecasts with per-variable masks."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from global_weather.grid import build_grid, latlon
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.energy_issuance import stamp
from scripts.issue_real_fields import LIMITS, LEADS, PRESSURE, _write
from scripts.meteo_export import products
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_fetch import PLAN, calendar

RISK = 'wind_probability_30ms'


def _high72_map(raw, coords, issue, model):
    """Evaluate each lead separately, including only finite forecast wind vectors."""
    from global_weather.high72_probability import predict

    out = np.full(raw.shape[:-1], np.nan, dtype=np.float64)
    for i, hours in enumerate(LEADS[1:], start=1):
        u, v = raw[i, ..., 2], raw[i, ..., 3]
        cell, level = np.nonzero(np.isfinite(u) & np.isfinite(v))
        x = dict(u=u[cell, level], v=v[cell, level], pa=PRESSURE[level],
                 lat=coords[cell, 0], hours=np.full(len(cell), hours),
                 month=np.full(len(cell), issue.month))
        p = predict(model, x)
        if p.shape != cell.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Invalid HIGH72 probabilities')
        out[i, cell, level] = p
    return out


def _flow_issues(root, receipt, selection):
    from scripts.flow72_calendar import PLAN as flow_plan, schedule
    from scripts.flow72_validate import NET, read_choice

    cfg = read_json(flow_plan)
    issues, _ = schedule(cfg)
    choice = read_choice(root, receipt['choice'], cfg)
    if (receipt['best'] != choice['best'] or receipt['selection'] != cfg['selection']
            or receipt['cache'] != cfg['cache'] or selection['identity']['manifest'] != cfg['cache']
            or selection['identity']['plan'] != sha256(NET)
            or selection['selected']['expanded']['sha256'] != cfg['checkpoint']
            or set(receipt['cases']) != {stamp(t, 'both') for t in issues}):
        raise ValueError('FLOW72 selection or dates differ from issued fields')
    return issues


def export(root, digest, *, bal72_parent=None, net72=False, flow72=None, strata72=False,
           exchange72=False, high72=False, stable72=False):
    if sum((net72, bal72_parent is not None, flow72 is not None, strata72, exchange72, high72, stable72)) > 1:
        raise ValueError('Conflicting experiment identities')
    receipt = pinned(root/'issued/issued.json', digest)
    plan, dates, parent_run, experiment = PLAN, calendar, root, 'SEASON72'
    if net72:
        from scripts import net72_calendar
        plan, dates, experiment = net72_calendar.PLAN, net72_calendar.calendar, 'NET72'
    if flow72 is not None:
        from scripts import flow72_calendar
        plan, parent_run, experiment = flow72_calendar.PLAN, flow72, 'FLOW72'
    if strata72:
        from scripts.strata72_calendar import PLAN as strata_plan, schedule
        from scripts.strata72_plots import selected_epochs
        plan, experiment = strata_plan, 'STRATA72'
    if exchange72:
        from scripts.exchange72_calendar import PLAN as exchange_plan, schedule
        from scripts.exchange72_train import selected_epochs
        plan, experiment = exchange_plan, 'EXCHANGE72'
    has_risk = high72 or stable72
    if stable72:
        from scripts.high72_calendar import schedule
        from scripts.stable72_issue import risk_receipt
        from scripts.stable72_train import PLAN as stable_plan, selected_epochs
        plan, experiment = stable_plan, 'STABLE72'
    if high72:
        from scripts.high72_calendar import PLAN as high_plan, schedule
        from scripts.high72_issue import risk_receipt
        from scripts.high72_train import selected_epochs
        plan, experiment = high_plan, 'HIGH72'
    if bal72_parent is not None:
        from scripts import bal72_calendar
        plan, dates, parent_run, experiment = bal72_calendar.PLAN, bal72_calendar.calendar, bal72_parent, 'BAL72'
        choice = pinned(root/'validation/choice.json', receipt['choice'])
        if (choice['best'] != receipt['best'] or choice['identity'] != receipt['identity']
                or choice['test_read'] is not False or receipt['selection'] != read_json(plan)['selection']):
            raise ValueError('BAL72 selection differs from issued fields')
    selection = pinned(parent_run/'fit/selected.json', receipt['selection'])
    grid = build_grid(4)
    if (receipt['grid'] != grid.fingerprint or receipt['test_read'] is not False
            or receipt['plan'] != sha256(plan) or selection['test_targets_read'] is not False):
        raise ValueError('Unverified issuance')
    if strata72 or exchange72 or has_risk:
        cfg = read_json(plan)
        issues, _ = schedule(cfg)
        selected_epochs(selection, cfg)
        if (receipt['choice'] != receipt['selection'] or receipt['best'] != 'new'
                or receipt['control'] != cfg['flow_choice']
                or set(receipt['cases']) != {stamp(t, 'both') for t in issues}):
            raise ValueError('Unverified '+experiment+' dynamics')
        for arm in (('thermal', 'expanded') if exchange72 else ('new',)):
            record = selection['selected'][arm]
            if record['file'] != f"epoch-{record['epoch']:03d}.pt":
                raise ValueError('Incorrect selected checkpoint path')
            verified(root/'fit'/arm/record['file'], record['sha256'])
        if exchange72 and receipt['components']['new'] != ['expanded', 'thermal']:
            raise ValueError('Incorrect fused forecast provenance')
        if has_risk:
            frozen = risk_receipt(root, receipt['probability'], receipt['choice'])
            risk = frozen['model']
            if frozen['risk_model'] != receipt['risk_model'] or risk['threshold'] != receipt['threshold']:
                raise ValueError(f'Different {experiment} probability model or threshold')
            if high72 and (selection['identity']['checkpoint'] != cfg['checkpoint'] or receipt['cache'] != cfg['cache']
                    or receipt['components']['new'] != ['new', 'base']
                    or receipt['extended'] != ['wide', 'standard', 'new']):
                raise ValueError('Changed HIGH72 parent checkpoint, inputs or fusion')
            if stable72:
                from scripts.net72_train import SHARED
                if (selection['identity']['shared'] != SHARED or receipt['cache'] != cfg['cache']
                        or receipt['high_issued'] != cfg['high_issued'] or receipt['initial'] != cfg['high_initial']
                        or receipt['components']['new'] != ['new', 'base']
                        or frozen['training']['core'] != 'aux' or not frozen['training']['core_held_out']):
                    raise ValueError('Changed STABLE72 inputs or risk training')
    else:
        issues = _flow_issues(root, receipt, selection) if flow72 is not None else dates(read_json(plan))
        record = selection['selected']['expanded']
    out = root/'netcdf'
    out.mkdir(exist_ok=False)
    coords = latlon(grid.xyz)
    files = {}
    for issue in issues:
        key = stamp(issue, 'both')
        parent = receipt['cases'][key]['files']['new']
        raw = np.load(verified(root/'issued'/key/'new.npy', parent), allow_pickle=False)
        if raw.shape != (len(LEADS), grid.n_cells, len(PRESSURE), 6):
            raise ValueError('Wrong field layout')
        data = products(raw)
        if has_risk:
            data[RISK] = (_high72_map(raw, coords, issue, risk), '1')
        path = out/(key+'.nc')
        with netcdf_file(path, 'w', version=2) as f:
            f.title = experiment+' retrospective isobaric forecast'
            if bal72_parent is not None:
                f.analysis_variant = receipt['best']
                f.validation_sha256 = receipt['choice']
            if flow72 is not None or strata72 or exchange72 or has_risk:
                f.analysis_variant = receipt['best']
                f.dynamics_sha256 = receipt['choice']
            if exchange72:
                f.wind_checkpoint_sha256 = record['sha256']
                f.thermal_checkpoint_sha256 = selection['selected']['thermal']['sha256']
            if has_risk:
                f.wind_checkpoint_sha256 = record['sha256']
                f.thermal_checkpoint_sha256 = cfg['checkpoint']
                f.risk_model_sha256 = receipt['risk_model']
                f.probability_sha256 = receipt['probability']
                f.alert_probability_threshold = np.float64(receipt['threshold'])
            f.comment = LIMITS
            f.issue_time = issue.isoformat()
            f.checkpoint_sha256 = record['sha256']
            f.source_sha256 = parent
            f.grid_sha256 = grid.fingerprint
            f.omega_note = 'Diagnostic pressure velocity from horizontal divergence. Fixed zero at 1 hPa.'
            for axis, length in [('time', len(LEADS)), ('cell', grid.n_cells), ('pressure', len(PRESSURE))]:
                f.createDimension(axis, length)
            _write(f, 'time', ('time',), LEADS, 'i', units=issue.strftime('hours since %Y-%m-%d %H:%M:%S +00:00'))
            _write(f, 'lead_hours', ('time',), LEADS, 'i', units='h')
            _write(f, 'is_analysis', ('time',), LEADS == 0, 'b')
            _write(f, 'pressure', ('pressure',), PRESSURE, 'i', units='Pa', positive='down')
            _write(f, 'latitude', ('cell',), coords[:, 0], 'd', units='degrees_north')
            _write(f, 'longitude', ('cell',), coords[:, 1], 'd', units='degrees_east')
            _write(f, 'cell_area', ('cell',), grid.areas_m2, 'd', units='m2')
            dims = ('time', 'cell', 'pressure')
            for name, (values, unit) in data.items():
                # Preserve the alert decision even at the selected probability threshold.
                dtype = 'd' if name == RISK else 'f'
                with np.errstate(over='raise', invalid='raise'):
                    stored = values.astype(dtype)
                if np.isinf(stored).any() or not np.array_equal(np.isfinite(stored), np.isfinite(values)):
                    raise ValueError('Infinite data')
                _write(f, name, dims, stored, dtype, units=unit, coordinates='latitude longitude',
                       _FillValue=stored.dtype.type(np.nan))
                _write(f, name+'_mask', dims, np.isfinite(values), 'b')
            if has_risk:
                variable = f.variables[RISK]
                variable.long_name = 'Probability of wind speed >= 30 m s-1'
                variable.alert_probability_threshold = np.float64(receipt['threshold'])
        with netcdf_file(path, 'r', mmap=False) as f:
            if (flow72 is not None or strata72 or exchange72 or has_risk) and (
                    f.analysis_variant != receipt['best'].encode('ascii')
                    or f.dynamics_sha256 != receipt['choice'].encode('ascii')
                    or f.checkpoint_sha256 != record['sha256'].encode('ascii')):
                raise ValueError('Failed dynamics metadata round trip')
            if exchange72 and (f.wind_checkpoint_sha256 != record['sha256'].encode('ascii')
                               or f.thermal_checkpoint_sha256 != selection['selected']['thermal']['sha256'].encode('ascii')):
                raise ValueError('Failed separate checkpoint metadata round trip')
            if has_risk and (f.wind_checkpoint_sha256 != record['sha256'].encode('ascii')
                           or f.thermal_checkpoint_sha256 != cfg['checkpoint'].encode('ascii')
                           or f.risk_model_sha256 != receipt['risk_model'].encode('ascii')
                           or f.probability_sha256 != receipt['probability'].encode('ascii')
                           or f.alert_probability_threshold != receipt['threshold']
                           or f.variables[RISK].alert_probability_threshold != receipt['threshold']
                           or f.variables[RISK].units != b'1'):
                raise ValueError(f'Failed {experiment} probability metadata round trip')
            for name, (values, _) in data.items():
                dtype = 'd' if name == RISK else 'f'
                if (not np.array_equal(f.variables[name][:], values.astype(dtype), equal_nan=True)
                        or not np.array_equal(f.variables[name+'_mask'][:], np.isfinite(values))):
                    raise ValueError('Failed forecast round trip')
        files[path.name] = sha256(path)
        print(path.name, files[path.name], flush=True)
    atomic_json(out/'index.json', dict(issued=digest, files=files, scientific_acceptance=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('digest')
    parser.add_argument('--bal72-parent', type=Path)
    parser.add_argument('--net72', action='store_true')
    parser.add_argument('--strata72', action='store_true')
    parser.add_argument('--exchange72', action='store_true')
    parser.add_argument('--high72', action='store_true')
    parser.add_argument('--stable72', action='store_true')
    parser.add_argument('--flow72', type=Path, metavar='NET72_ROOT',
                        help='Export FLOW72 with frozen weights selected under NET72_ROOT/fit')
    export(**vars(parser.parse_args()))
