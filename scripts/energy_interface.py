"""Research-only hydrostatic boundary experiment at the top of the NOAA support."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.column_balance import reconcile
from global_weather.joint_forecast_physics import G0
from global_weather.joint_monthly_verification import _climate_frame
from global_weather.joint_observation_data import admitted_profiles
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256, write_arrays
from global_weather.profile_innovation import readout
from global_weather.profile_physics import EPSILON, RD
from scripts.aviation_assimilation import profile_scores
from scripts.energy_issuance import CASES, HOUR, LEADS, MODES, PLAN, PRESSURE, atmosphere, checked_load, stamp
from scripts.energy_score import pool, stability
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stability_score import upper_wind

POLICY = PLAN.with_name('energy-interface.json')


def balance(column, above, pressure, std):
    """Prevent model geopotential above the reference domain from driving T below it."""
    edge = int((pressure >= 1000).sum()) - 1
    if not 0 < edge < len(pressure)-1 or pressure[edge] != 1000:
        raise ValueError("Need an explicit 10 hPa interface")
    section = slice(None, edge+1)
    y = column.clone()
    t, phi = reconcile(column[:, section, 0], column[:, section, 1], column[:, section, 4],
                       pressure[section], std[section, 0], std[section, 4], above[:, section])
    y[:, section, 0], y[:, section, 4] = t, phi
    tv = y[:, edge:, 0].double()*(1+(1/EPSILON-1)*y[:, edge:, 1].double())
    p = pressure[edge:].double()
    dz = .5*RD*(tv[:, 1:]+tv[:, :-1])*torch.log(p[:-1]/p[1:])
    y[:, edge+1:, 4] = phi[:, -1:].double()+dz.cumsum(-1)
    return y


def produce(model, source, parent, folder, issue, arm):
    key = stamp(issue, arm)
    files = parent['cases'][key]
    raw = read_arrays(verified(source/key/'internal.npz', files['internal.npz']))['raw']
    rows = read_json(verified(source/key/'profiles.json', files['profiles.json']))
    x, counts = readout(model, issue, PRESSURE, rows, raw)
    for i, frame in enumerate(x):
        c = torch.as_tensor(frame, device=model.xyz.device)
        above = torch.as_tensor(raw[i, ..., 4], device=c.device) >= G0*model.terrain_elevation_m[:, None]
        x[i] = balance(c, above, model.pressure_pa, model.std).cpu().numpy()
    path = folder/(key+'.npz')
    write_arrays(path, interface=atmosphere(model, x))
    print('Issued interface', key, flush=True)
    return dict(sha256=sha256(path), counts=counts)


def run(training, wp, additional, root):
    source, scores, folder = root/'issued', root/'scores', root/'interface'
    folder.mkdir(exist_ok=False)
    parent_hash = read_json(POLICY)['parent']
    sealed = pinned(scores/'sealed.json', parent_hash)
    parent = pinned(source/'issued.json', sealed['parent'])
    if sealed['target_windows_read'] is not False or parent['target_windows_read'] is not False:
        raise ValueError("Missing forecast barrier")
    model, data, _, _ = checked_load(training, wp, additional)
    cases = {stamp(*c):produce(model, source, parent, folder, *c) for c in CASES}
    atomic_json(folder/'sealed.json', dict(parent=parent_hash, cases=cases, plan=sha256(POLICY),
                commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                targets_read_in_this_run=False, previously_inspected=True))
    results = {}
    for issue, arm in CASES:
        key = stamp(issue, arm)
        files = parent['cases'][key]
        fields = {k:read_arrays(verified(source/key/(k+'.npz'), files[k+'.npz']))['profiles'] for k in MODES}
        fields.update(read_arrays(verified(scores/(key+'.npz'), sealed['cases'][key]['sha256'])))
        fields.update(read_arrays(verified(folder/(key+'.npz'), cases[key]['sha256'])))
        original = np.logical_and.reduce([np.isfinite(v) for k,v in fields.items() if k != 'interface'])
        common = original & np.isfinite(fields['interface'])
        hist = read_json(verified(source/key/'profiles.json', files['profiles.json']))
        raw = data.profile.records(issue, issue+72*HOUR, split='test')
        rows = admitted_profiles(raw, len(raw), policy=model.physical_policy)
        stability_check = stability({'interface':fields['interface']}, common)['interface']
        fields['noaa'] = np.stack([_climate_frame(model, issue+int(h)*HOUR).profiles.numpy() for h in LEADS])
        matched = common & np.isfinite(fields['noaa'])

        def score(subset):
            if not subset:
                return {}
            return profile_scores(model, fields, matched, hist, subset, expected_arms=tuple(fields), issue=issue)

        results[key] = dict(arm=arm, stability=stability_check, matched=score(rows), upper=score(upper_wind(rows)),
                            removed_wind_nodes=int((original[..., 2] & ~common[..., 2]).sum()))
        atomic_json(folder/(key+'.json'), results[key])
        print('Matched', key, flush=True)
    data.verify()
    model.climatology.verify_sources()
    atomic_json(folder/'summary.json', dict(sealed=sha256(folder/'sealed.json'), scientific_acceptance=False,
                pooled={group:pool(results, group) for group in ('matched','upper')},
                results={k:sha256(folder/(k+'.json')) for k in results}))
    print('Final', sha256(folder/'summary.json'))


if __name__ == '__main__':
    parser = ArgumentParser()
    for name in ('training','wp','additional','root'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
