"""Read-only direct-10 replay and paired interventions on one archived issue.

The step hook is process-local. Run one forecast at a time in a dedicated process.
"""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from copy import copy
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import torch

from global_weather import joint_direct_wind_model as joint
from global_weather.direct_wind_momentum import (
    G0, _physical_wind, _with_wind, direct_wind_step, forced_coriolis,
)
from global_weather.grid import latlon
from global_weather.joint_forecast_physics import apply_forecast_physics
from global_weather.joint_observation_inference import timed_forecast
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256, write_arrays
from global_weather.station_climatology import StationClimatology
from global_weather.station_localization import localize_stations
from scripts.aviation_assimilation import WP, withdraw
from scripts.issue_real_fields import ISSUE, PRESSURE
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_extremes import load
from scripts.score_wind_extremes import verified
from scripts.stability_budget import budget

LEGACY_MODES = ('base', 'M11', 'M10', 'M01', 'M00', 'L0', 'F0', 'localized',
         'balanced', 'combined', 'projected')
MODES = LEGACY_MODES + ('terrain', 'column', 'terrain_column', 'joint', 'fixed_phi', 'wave48', 'wave96')


def excess_pressure_step(w, rotated, physical):
    """Component of the initial imbalance aligned with PG, capped at |P|.

    This diagnostic counterfactual leaves pure rotation and an initially
    geostrophic wind unchanged. Genuine acceleration from rest can be lost.
    """
    p = physical - rotated
    squared = (p * p).sum(dim=-1, keepdim=True)
    along = ((physical - w) * p).sum(dim=-1, keepdim=True)
    alpha = along / squared.clamp_min(torch.finfo(p.dtype).tiny)
    return p * alpha.clamp(0., 1.)


def remove_initial_imbalance(wind, valid, pressure_support, initial):
    """Subtract the frozen local 3 h momentum residual, not the velocity.

    R(W-W0) + W0 + B(a-a0) + L is exact for a stationary reference.
    At a change of pressure stencil keep the original operator. This research
    variant also suppresses real initial imbalance, so verify against IGRA.
    """
    residual, initial_support = initial
    use = valid & (pressure_support & initial_support)[..., None]
    return torch.where(use, wind - residual, wind)


def advance(args, mode):
    """Toggle PG on the explicit path and in edge weights independently."""
    model, state, learned, frame, forcing, issue, lead, gradient, decode = args
    if mode in ('M11', 'localized', 'balanced', 'combined', 'projected'):
        return direct_wind_step(*args)
    if mode not in MODES or mode == 'base':
        raise ValueError('Unknown intervention')
    flow = model._flow_neighbours

    def messages(hidden, source):
        if mode == 'F0':
            source = _with_wind(source, learned.profiles[..., 2:4])
        if mode in ('M00', 'M10'):
            source = copy(source)
            source.profiles = source.profiles.clone()
            source.profiles[..., 4] = 0.  # Only the edge difference sees this constant.
        return flow(hidden, source)

    class NoPressure:
        def acceleration(self, phi, above):
            a, valid = gradient.acceleration(phi, above)
            return torch.zeros_like(a), valid

    operator = NoPressure() if mode in ('M00', 'M01') else gradient
    with patch.object(model, '_flow_neighbours', messages):
        out = direct_wind_step(*args[:7], operator, decode)
    if mode == 'L0':
        latent, new, wind, support, pg = out
        physical, _, _ = _physical_wind(frame, model.terrain_elevation_m, model.coriolis_f, gradient)
        valid = additive_mask(model, new, support)
        return latent, new, torch.where(valid, physical, wind), support, pg
    return out


def additive_mask(model, decoded, support):
    above = decoded.profiles[..., 4] >= G0 * model.terrain_elevation_m[:, None]
    return (support & above)[..., None] & decoded.profile_variable_mask[..., 2:4]


def tensor_array(x):
    return x.detach().cpu().numpy()


def analyse(args, out, folder, arm):
    model, _, learned, frame, _, _, lead, gradient, _ = args
    _, decoded, wind, support, pg = out
    valid = additive_mask(model, decoded, support)
    w = frame.profiles[..., 2:4]
    rotation = forced_coriolis(w, torch.zeros_like(w), model.coriolis_f)
    physical, _, _ = _physical_wind(frame, model.terrain_elevation_m, model.coriolis_f, gradient)
    inc = decoded.profiles[..., 2:4] - learned.profiles[..., 2:4]
    row = budget(*map(tensor_array, (w, rotation, physical, inc, wind, valid)))
    if not row['n']:
        raise ValueError("No additive wind support")
    row.update(lead=lead, pg_cells=int(pg.sum()), fallback=int((~valid.all(-1)).sum()))
    if lead != 3:
        return row
    trace = dict(w=w, rotated=rotation, physical=physical, increment=inc, valid=valid,
                 pg=pg, before=frame.profiles[..., :5])
    # Each call uses exactly the same latent state and decoded frame.
    for tag in ('M11', 'repeat', 'M00', 'M01', 'M10', 'L0'):
        alt = out if tag == 'M11' else advance(args, 'M11' if tag == 'repeat' else tag)
        trace[tag] = alt[2]
        trace['valid_' + tag] = additive_mask(model, alt[1], alt[3])
    # Phi = anchor + thickness. Use the actual support, including at terrain.
    phi = frame.profiles[..., 4]
    above = frame.profile_variable_mask[..., 4] & (phi >= G0 * model.terrain_elevation_m[:, None])
    for name, field in [('anchor', phi[:, :1].expand_as(phi)), ('thickness', phi - phi[:, :1])]:
        a, _ = gradient.acceleration(field, above)
        trace[name] = forced_coriolis(torch.zeros_like(w), a, model.coriolis_f)
    arrays = {k: tensor_array(v) for k, v in trace.items()}
    arrays['latlon'] = latlon(model.grid.xyz)
    arrays['pressure_pa'] = np.asarray(PRESSURE)
    write_arrays(folder / ('trace_' + arm + '.npz'), **arrays)
    return row


@contextmanager
def freeze_gradient(model):
    """Freeze only explicit pressure forcing where both stencils are valid."""
    op = model.isobaric_gradient
    original = op.acceleration
    reference = None

    def frozen(phi, above):
        nonlocal reference
        a, support = original(phi, above)
        if reference is None:
            reference = a, support
        fixed, first = reference
        return torch.where((support & first)[..., None], fixed, a), support

    with patch.object(op, 'acceleration', frozen):
        yield


def predict(model, history, arm, mode, hours, folder):
    rows = []
    initial = None

    def step(*args):
        nonlocal initial
        out = advance(args, mode)
        if mode == 'M11':
            rows.append(analyse(args, out, folder, arm))
        if mode in ('balanced', 'combined', 'projected'):
            latent, decoded, wind, support, pg = out
            valid = additive_mask(model, decoded, support)
            if initial is None:
                if args[6] != 3:
                    raise ValueError('Missing initial analysis')
                physical, _, _ = _physical_wind(
                    args[3], model.terrain_elevation_m, model.coriolis_f, args[7])
                w = args[3].profiles[..., 2:4]
                residual = physical - w
                if mode == 'projected':
                    rotated = forced_coriolis(w, torch.zeros_like(w), model.coriolis_f)
                    residual = excess_pressure_step(w, rotated, physical)
                initial = (residual, pg & valid.all(-1))
            wind = remove_initial_imbalance(wind, valid, pg, initial)
            out = latent, decoded, wind, support, pg
        return out

    def run():
        return timed_forecast(model, *history, ISSUE, horizon_hours=hours,
                              device=model.xyz.device, warmups=0, repeats=1)[0]

    if mode == 'base':
        frames = run()
    else:
        from global_weather.column_balance import joint_column
        from global_weather.terrain_localization import localize_terrain
        with ExitStack() as stack:
            wave = mode in ('wave48', 'wave96')
            if wave or mode in ('localized', 'combined', 'joint'):
                stack.enter_context(localize_stations(model))
            if wave or mode in ('terrain', 'terrain_column', 'joint'):
                stack.enter_context(localize_terrain(model))
            if wave or mode in ('column', 'terrain_column', 'joint'):
                stack.enter_context(joint_column(model))
            if wave:
                from global_weather.hydrostatic_adjustment import wave_adjustment
                stack.enter_context(wave_adjustment(model, int(mode[4:])))
            elif mode == 'fixed_phi':
                stack.enter_context(freeze_gradient(model))
            elif mode not in ('terrain', 'column', 'terrain_column', 'joint'):
                stack.enter_context(patch.object(joint, 'direct_wind_step', step))
            frames = run()
    if [f.lead_hours for f in frames] != list(range(0, hours + 1, 3)):
        raise ValueError("Missing forecast step")
    if mode == 'M11' and len(rows) != hours // 3:
        raise ValueError('Missed direct wind step')
    fields = np.stack([tensor_array(f.profiles) for f in frames])
    mask = np.stack([tensor_array(f.profile_variable_mask) for f in frames])
    if not np.isfinite(fields[..., :5]).all() or mask[..., 5].any():
        raise ValueError("Unexpected forecast")
    fields, _, _ = apply_forecast_physics(fields, mask, model.grid,
                                          tensor_array(model.terrain_elevation_m), copy=False)
    station = np.stack([tensor_array(f.native_physical) for f in frames])
    if not np.isfinite(station).all():
        raise ValueError("Non-finite station output")
    return fields, station, rows


def main(args):
    out = args.output
    if len(set(args.modes)) != len(args.modes) or len(set(args.arms)) != len(args.arms):
        raise ValueError("Repeated forecast request")
    out.mkdir(parents=True, exist_ok=False)
    wm = pinned(args.wp / 'manifest.json', WP)
    for filename in ('inputs.npz', 'profile_inputs.json'):
        verified(args.wp / filename, wm['files'][filename])
    inputs = read_arrays(args.wp / 'inputs.npz')
    profiles = read_json(args.wp / 'profile_inputs.json')
    model, data = load(args.training)
    print("Verified frozen model, training data and norms", flush=True)
    ident = model.frozen_metadata['identity']
    if (model.training or model.frozen_checkpoint_sha256 != wm['checkpoint_sha256']
            or model.grid.fingerprint != wm['grid_fingerprint']
            or model.static_fingerprint != wm['static_sha256']
            or model.climatology.fingerprint != wm['climate_sha256']
            or data.profile.manifest_sha256 != wm['profile_data_sha256']
            or not np.array_equal(inputs['station_latlon'], data.surface.latlon)
            or ident['station_climatology_sha256'] != wm['station_norm_sha256']
            or ident['norm_sha256'] != wm['profile_norm_sha256']
            or not np.array_equal(tensor_array(model.pressure_pa), PRESSURE)):
        raise ValueError("Different checkpoint inputs or grid")
    climate = StationClimatology.load(ident['station_climatology_path'])
    covered = climate.monthly_counts[ISSUE.month - 1] > 0  # Fixed January 20–23 replay.
    summaries = {}
    for arm in args.arms:
        history = withdraw(arm, inputs['surface'], inputs['surface_mask'], profiles)
        for mode in args.modes:
            fields, station, rows = predict(model, history, arm, mode, args.hours, out)
            speed = np.hypot(fields[..., 2], fields[..., 3])
            key = arm + '_' + mode
            write_arrays(out / (key + '.npz'), profiles=fields, stations=np.where(covered, station, np.nan))
            summaries[key] = dict(peak=np.nanmax(speed, axis=(1, 2)).tolist(),
                                  above150=(speed > 150).sum(axis=(1, 2)).tolist(), budget=rows)
            print(key, summaries[key]['peak'][-1], flush=True)
    atomic_json(out/'summary.json', summaries)
    atomic_json(out/'issued.json', dict(issue=ISSUE.isoformat(), hours=args.hours, wp_sha256=WP,
                checkpoint_sha256=model.frozen_checkpoint_sha256, target_windows_read=False,
                commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                device=str(model.xyz.device), torch_version=str(torch.__version__),
                sealed=datetime.now(timezone.utc).isoformat(), scientific_acceptance=False,
                files={p.name: sha256(p) for p in sorted(out.glob('*.npz'))},
                summary_sha256=sha256(out/'summary.json')))
    print("Forecast sealed", sha256(out/'issued.json'), flush=True)
    return model, data


if __name__ == '__main__':
    parser = ArgumentParser()
    for key in ('training', 'wp', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--hours', type=int, choices=(3, 72), default=3)
    parser.add_argument('--arms', nargs='+', choices=('cold', 'both', 'stations', 'soundings'),
                        default=['cold', 'both'])
    parser.add_argument('--modes', nargs='+', choices=MODES, default=['base', 'M11'])
    main(parser.parse_args())
