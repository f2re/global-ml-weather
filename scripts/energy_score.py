"""Seal causal readouts before querying targets and compare matched observation equivalents."""
from argparse import ArgumentParser
from datetime import datetime, timezone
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
from scripts.aviation_assimilation import profile_scores, station_scores, wind_growth
from scripts.cold_attribution import hydro_error
from scripts.energy_issuance import (
    CASES, HOUR, LEADS, MODES, PLAN, PRESSURE, WP, atmosphere, checked_load, stamp,
)
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stability_score import upper_wind

INNOVATION = PLAN.with_name("profile-innovation.json")


@torch.no_grad()
def project(model, estimate, raw):
    """Use the energy trajectory to identify connected above-terrain levels."""
    out = estimate.copy()
    for x, original in zip(out, raw, strict=True):
        column = torch.as_tensor(x, device=model.xyz.device)
        above = torch.as_tensor(original[..., 4], device=model.xyz.device) >= G0 * model.terrain_elevation_m[:, None]
        t, phi = reconcile(column[..., 0], column[..., 1], column[..., 4],
                           model.pressure_pa, model.std[:, 0], model.std[:, 4], above)
        x[..., 0], x[..., 4] = t.cpu().numpy(), phi.cpu().numpy()
    return out


def seal(model, source, receipt, output):
    meta = pinned(source/'issued.json', receipt)
    if (meta["target_windows_read"] is not False or meta["checkpoint_sha256"] != model.frozen_checkpoint_sha256
            or meta["wp_sha256"] != WP or meta["plan_sha256"] != sha256(PLAN)
            or set(meta['cases']) != {stamp(*c) for c in CASES}):
        raise ValueError("Wrong forecast archive")
    cases = {}
    for issue, arm in CASES:
        key = stamp(issue, arm)
        folder = source/key
        files = meta['cases'][key]
        raw = read_arrays(verified(folder/'internal.npz', files['internal.npz']))['raw']
        inputs = read_json(verified(folder/'profiles.json', files['profiles.json']))
        stat, counts = readout(model, issue, PRESSURE, inputs, raw)
        path = output/(key+'.npz')
        write_arrays(path, anomaly=atmosphere(model, stat), projected=atmosphere(model, project(model, stat, raw)))
        cases[key] = dict(sha256=sha256(path), counts=counts, history=len(inputs))
        print("Readout", key, counts, flush=True)
    atomic_json(output/'sealed.json', dict(parent=receipt, cases=cases, target_windows_read=False,
                commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                plan_sha256=sha256(INNOVATION), sealed=datetime.now(timezone.utc).isoformat()))
    print('Sealed readouts', sha256(output/'sealed.json'), flush=True)
    return meta, cases


def stability(fields, common):
    diagnostics = wind_growth(fields, common)
    for k, x in fields.items():
        peaks = diagnostics[k]['peak_ms']
        speed = np.hypot(x[..., 2], x[..., 3])
        if len(peaks) != 25 or not np.isfinite(peaks).all():
            raise ValueError("Missing lead")
        defects = [hydro_error(v, PRESSURE, np.isfinite(v[..., [0, 1, 4]]).all(-1)) for v in x]
        diagnostics[k].update(
            over150=(speed > 150).sum((1, 2)).tolist(),
            support=np.isfinite(speed).sum((1, 2)).tolist(),
            hydro=defects, max_hydro=max(defects), delta48_72=peaks[-1]-peaks[16],
            peak_index=list(map(int, np.unravel_index(np.nanargmax(speed), speed.shape))))
    return diagnostics


def evaluate(model, data, climate, archive, issue, arm, folder, files, path):
    fields, stations = {}, {}
    for mode in MODES:
        a = read_arrays(verified(folder/(mode+'.npz'), files[mode+'.npz']))
        fields[mode], stations[mode] = a['profiles'], a['stations']
    fields.update(read_arrays(path))
    stations.update(read_arrays(verified(folder/'surface_heads.npz', files['surface_heads.npz'])))
    if not np.array_equal(stations["baseline"], stations["base"], equal_nan=True):
        raise ValueError("Station control changed")
    common = np.logical_and.reduce([np.isfinite(x) for x in fields.values()])
    history = read_json(verified(folder/'profiles.json', files['profiles.json']))
    inputs = read_arrays(verified(folder/'surface.npz', files['surface.npz']))
    raw = data.profile.records(issue, issue+72*HOUR, split="test")
    rows = admitted_profiles(raw, len(raw), policy=model.physical_policy)
    upper = upper_wind(rows)
    noaa = np.stack([_climate_frame(model, issue+int(h)*HOUR).profiles.numpy() for h in LEADS])
    matched = common & np.isfinite(noaa)

    def compare(targets, restricted):
        if not targets:
            return {}
        forecasts = dict(fields, noaa=noaa) if restricted else fields
        return profile_scores(model, forecasts, matched if restricted else common,
                              history, targets, expected_arms=tuple(forecasts), issue=issue)

    return dict(issue=issue.isoformat(), arm=arm, profiles=compare(rows, False),
                matched=compare(rows, True), upper=compare(upper, True),
                upper_native=compare(upper, False), stability=stability(fields, common),
                stations=station_scores(archive, stations, inputs, climate,
                                        expected_arms=tuple(stations), issue=issue))


def pool(cases, group, ref='full', lead=None):
    """Aggregate squared errors per measured variable, never average RMSEs or include cold."""
    arms = [case[group] for case in cases.values() if case['arm'] == 'both']
    if len(arms) != len(CASES)-1:
        raise ValueError("Incomplete issue set")
    totals = {}
    for variable in set.intersection(*(set(x) for x in arms)):
        values = [a[variable] if lead is None else a[variable]['by_lead'][str(lead)] for a in arms]
        bins = [x[ref] for x in values if ref in x]
        if not bins:
            continue
        n = sum(b['n'] for b in bins)
        totals[variable] = dict(n=n, issues=len(bins), rmse={
            k: float(np.sqrt(sum(b['n']*b['rmse'][k]**2 for b in bins)/n))
            for k in bins[0]['rmse']})
    return totals


def run(training, wp, additional, source, receipt, output):
    output.mkdir(parents=True, exist_ok=False)
    model, data, climate, archive = checked_load(training, wp, additional)
    if receipt == "-":
        print("Waiting for forecast digest on stdin", flush=True)
        receipt = input().strip()
    meta, sealed = seal(model, source, receipt, output)
    results = {}
    for issue, arm in CASES:
        key = stamp(issue, arm)
        results[key] = evaluate(model, data, climate, archive, issue, arm, source/key, meta['cases'][key],
                                verified(output/(key+'.npz'), sealed[key]['sha256']))
        atomic_json(output/(key+'.json'), results[key])
        print("Compared", key, flush=True)
    summary = {k: pool(results, k) for k in ('profiles', 'matched', 'upper', 'stations')}
    summary.update(native=pool(results, 'profiles', 'climate'), native_upper=pool(results, 'upper_native', 'climate'),
                   station_norm=pool(results, 'stations', 'climate'),
                   by_lead={str(h):pool(results, 'matched', lead=h) for h in LEADS[1:]})
    data.verify()
    model.climatology.verify_sources()
    verified(source/'issued.json', receipt)
    atomic_json(output/'summary.json', dict(pooled=summary, retrospective=True, scientific_acceptance=False,
                sealed_sha256=sha256(output/'sealed.json'), results={
                    key: sha256(output/(key+'.json')) for key in results}))
    print('Final', sha256(output/'summary.json'), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    for name in ('training', 'wp', 'additional', 'source', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument("receipt")
    run(**vars(parser.parse_args()))
