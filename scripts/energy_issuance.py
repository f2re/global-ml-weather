"""Issue 72h causal pressure/energy trials; no verification targets are queried."""
from argparse import ArgumentParser
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy as np

from global_weather.column_balance import joint_column
from global_weather.joint_forecast_physics import apply_forecast_physics
from global_weather.joint_observation_inference import timed_forecast, validate_history
from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256, write_arrays
from global_weather.station_climatology import StationClimatology
from global_weather.station_localization import localize_stations
from global_weather.surface_recovery import recover_surface
from global_weather.terrain_localization import localize_terrain
from global_weather.wave_energy import energy_adjustment
from scripts.aviation_assimilation import WP
from scripts.issue_real_fields import ISSUE, LEADS, PRESSURE
from scripts.prepare_qc_retraining import ISSUES, HOUR, pinned
from scripts.prepare_wind_extremes import load
from scripts.prepare_wind_tail import Replay
from scripts.score_wind_extremes import verified

PLAN = Path("experiments/measured-profile-scale/energy-69.json")
CASES = [(ISSUE, "cold"), (ISSUE, "both")] + [(t, "both") for t in ISSUES]
MODES = ("base", "joint", "wave", "energy")


def stamp(t, arm):
    return t.strftime("%Y%m%dT%H") + "_" + arm


def atmosphere(model, x):
    if not np.isfinite(x[..., :5]).all() or np.isfinite(x[..., 5]).any():
        raise ValueError("Invalid raw forecast")
    return apply_forecast_physics(x, np.isfinite(x), model.grid,
                                  model.terrain_elevation_m.cpu().numpy(), copy=True)[0]


def forecast(model, climate, history, issue, mode):
    trace = []
    with ExitStack() as stack:
        if mode != 'base':
            stack.enter_context(localize_stations(model))
            stack.enter_context(localize_terrain(model))
            stack.enter_context(joint_column(model))
        if mode in ('wave', 'energy'):
            trace = stack.enter_context(energy_adjustment(model, controlled=mode == 'energy', substeps=96))
        frames = timed_forecast(model, *history, issue, horizon_hours=72, device=model.xyz.device,
                                warmups=0, repeats=1)[0]
    if (len(frames) != 25 or any(f.lead_hours != h or f.valid_time != issue + int(h)*HOUR
                                 for h, f in zip(LEADS, frames, strict=True))):
        raise ValueError("Expected 25 frames with correct times")
    if mode in ('wave', 'energy') and [r['lead'] for r in trace] != LEADS[1:].tolist():
        raise ValueError("Incomplete pressure trace")
    raw = np.stack([f.profiles.cpu().numpy() for f in frames])
    native = np.stack([f.native_physical.cpu().numpy() for f in frames])
    if not np.isfinite(native).all() or any(f.profile_variable_mask[..., 5].any() for f in frames):
        raise ValueError("Unexpected decoder outputs")
    covered = climate.monthly_counts[[f.valid_time.month-1 for f in frames]] > 0
    return raw, np.where(covered, native, np.nan), trace


def checked_load(training, wp, additional):
    manifest = pinned(wp/'manifest.json', WP)
    model, data = load(training)
    ident = model.frozen_metadata['identity']
    if (model.training or model.frozen_checkpoint_sha256 != manifest['checkpoint_sha256']
            or model.frozen_checkpoint_sha256 != read_json(PLAN)['checkpoint']
            or model.grid.fingerprint != manifest['grid_fingerprint']
            or model.static_fingerprint != manifest['static_sha256']
            or model.climatology.fingerprint != manifest['climate_sha256']
            or data.profile.manifest_sha256 != manifest['profile_data_sha256']
            or ident['station_climatology_sha256'] != manifest['station_norm_sha256']
            or ident['norm_sha256'] != manifest['profile_norm_sha256']
            or not np.array_equal(model.pressure_pa.cpu().numpy(), PRESSURE)):
        raise ValueError("Changed direct-10 inputs")
    climate = StationClimatology.load(ident['station_climatology_path'])
    pinned(additional/'surface/dataset.json', manifest['station_data']['dataset_sha256'])
    archive = ObservationDataset(additional/'surface')
    if (archive.manifest['hourly_sha256'] != manifest['station_data']['hourly_sha256']
            or not np.array_equal(data.surface.latlon, archive.latlon)):
        raise ValueError("Wrong surface archive")
    return model, data, climate, archive


def inputs_for(wp, model, replay, issue, arm):
    if issue == ISSUE:
        files = pinned(wp/'manifest.json', WP)['files']
        x = read_arrays(verified(wp/'inputs.npz', files['inputs.npz']))
        if not np.array_equal(x['station_latlon'], replay.surface.latlon):
            raise ValueError("Wrong station order")
        values, mask = x['surface'], x['surface_mask']
        rows = read_json(verified(wp/'profile_inputs.json', files['profile_inputs.json']))
    else:
        values, mask, rows = replay.forecast_history(issue, limit=2000, policy=model.physical_policy)
    validate_history(values, mask, rows, issue)
    if (len({r['observation_id'] for r in rows}) != len(rows)
            or any(utc(r['available_at']) < utc(r['observed_at']) for r in rows)):
        raise ValueError("Duplicate message or invalid chronology")
    if arm == "cold":
        return np.zeros_like(values), np.zeros_like(mask), []
    return values, mask, rows


def issue_all(training, wp, additional, output):
    output.mkdir(parents=True, exist_ok=False)
    model, data, climate, archive = checked_load(training, wp, additional)
    replay = Replay(data, archive)
    print("Verified source archives and frozen checkpoint", flush=True)
    cases = {}
    for t, arm in CASES:
        key = stamp(t, arm)
        folder = output/key
        folder.mkdir()
        history = inputs_for(wp, model, replay, t, arm)
        write_arrays(folder/'surface.npz', surface=history[0], surface_mask=history[1])
        atomic_json(folder/'profiles.json', history[2])
        for mode in MODES:
            raw, st, trace = forecast(model, climate, history, t, mode)
            if mode == 'base':
                baseline = st
            if mode == 'energy':
                exact = recover_surface(baseline, *history[:2], climate, t)
                readout = recover_surface(baseline, *history[:2], climate, t, mode='analysis')
                if not np.array_equal(exact, baseline, equal_nan=True):
                    raise ValueError("Independent surface branch lost identity")
                write_arrays(folder/'surface_heads.npz', baseline=exact, analysis=readout)
                write_arrays(folder/'internal.npz', raw=raw)
            if trace:
                atomic_json(folder/(mode+'.json'), trace)
            profiles = atmosphere(model, raw)
            write_arrays(folder/(mode+'.npz'), profiles=profiles, stations=st)
            peak = np.nanmax(np.hypot(profiles[..., 2], profiles[..., 3]), axis=(1, 2))
            print(key, mode, float(peak.max()), int(LEADS[peak.argmax()]), float(peak[-1]), flush=True)
        cases[key] = {p.name:sha256(p) for p in sorted(folder.iterdir())}
        atomic_json(folder/'issued.json', cases[key])
    replay.history.verify()
    model.climatology.verify_sources()
    atomic_json(output/'issued.json', dict(cases=cases, wp_sha256=WP, plan_sha256=sha256(PLAN),
                checkpoint_sha256=model.frozen_checkpoint_sha256, commit=subprocess.check_output(
                    ['git','rev-parse','HEAD'], text=True).strip(), target_windows_read=False,
                sealed=datetime.now(timezone.utc).isoformat(), scientific_acceptance=False))
    print("Sealed", sha256(output/'issued.json'))


if __name__ == '__main__':
    parser = ArgumentParser()
    for name in ('training','wp','additional','output'):
        parser.add_argument(name, type=Path)
    issue_all(**vars(parser.parse_args()))
