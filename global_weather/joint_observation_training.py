"""Bounded joint measured-observation experiment with an explicit mesh-8 qualifier.

The historical measured GHCNh+IGRA contour remains reproducible.  Mesh level 8
is admitted only through a deliberately bounded end-to-end qualification run:
3 h rollout, small hidden width, chunked edge exchange and explicit static and
climatology artifacts.  A 72 h mesh-8 science run is a later experiment and is
not silently enabled by this module.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch

from .grid import build_grid, build_mesh8_grid, grid_cell_count, nominal_area_scale_km
from .joint_observation_data import JointObservationDataset
from .joint_observation_model import ARCHITECTURE, JointObservationModel
from .observation_training import checkpoint_path, digest, save, sync_directory
from .observations import utc
from .pipeline.io import digest as digest_payload
from .profile_normalization import load_normalization
from .profile_physics import parse_policy
from .profile_training import DEFAULT_CONFIG as PROFILE_DEFAULT_CONFIG, identity, _restore_rng
from .profile_training_v2 import objective
from .station_anomaly_model import anomaly_loss
from .station_climatology import StationClimatology
from .vertical import PRESSURE_HPA, PROFILE_VARIABLES

STATUS = 'joint_measured_observation_research_trained'
MESH8_ROLE = 'mesh8_end_to_end_qualification'
MESH8_TRAIN_ROLE = 'mesh8_research_training'
MESH8_72H_RESUME_SOURCE_SHA256 = 'fdedba47d34338b1056889f73990a162d57725ded57b737b5e143818747a3f11'
WIND_PILOT_SOURCE_COMMIT = '076fe28f3594e50e2b087cc4dd70a9604202a496'
WIND_PILOT_TRAINER_SHA256 = 'e9a73249677613b34d145d47eeb5c5652090ef40b0d4791d8f497351a2fedcc6'
WIND_PILOT_EPOCH_2 = {
    'measured-profile-mesh4-241-wind-training-control': 'edca599a2a6bb06f3f82a626b00b49c5f80db9e7b349ecbe4b3c6cd6226b6a1a',
    'measured-profile-mesh4-241-wind-training-direct': '33cdeeeb3496363365fb0d97942192b726a30f6d05950f93ebaa43cde8ba9414',
}
JOINT_SOURCE_FILES = (
    'grid.py', 'joint_observation_model.py', 'joint_observation_training.py',
    'joint_observation_data.py', 'mesh8_climatology.py', 'observation_data.py',
    'station_pressure_qc.py', 'station_variable_qc.py', 'providers/ghcnh.py',
    'profile_hydrostatic_model.py', 'profile_model_v2.py', 'profile_physics.py',
    'profile_seasonal_model.py', 'station_climatology.py',
    'analysis/observation_operator.py', 'analysis/batched_profile_operator.py',
    'profile_training.py', 'vertical.py',
)


def _joint_source_hashes(config=None):
    source = Path(__file__).parent
    files = JOINT_SOURCE_FILES
    if config and config.get('direct_wind_momentum', False):
        files += ('direct_wind_momentum.py', 'joint_direct_wind_model.py', 'joint_forecast_physics.py')
    return {name: digest(source / name) for name in files}


def _is_authorized_mesh8_72h_resume(previous, ref, expected):
    """Allow only the reviewed epoch-4500, 3 h to 72 h curriculum transition."""
    previous_identity = previous.get('identity', {})
    previous_config = previous_identity.get('config', {})
    expected_config = expected.get('config', {})
    return (
        previous.get('epoch') == 4500
        and previous.get('best_epoch') == 4500
        and ref.get('epoch') == 4500
        and ref.get('sha256') == MESH8_72H_RESUME_SOURCE_SHA256
        and previous_identity.get('experiment_id') == 'joint-mesh8-training-4500'
        and expected.get('experiment_id') == 'joint-mesh8-training-72h'
        and previous_identity.get('experiment_role') == MESH8_TRAIN_ROLE
        and expected.get('experiment_role') == MESH8_TRAIN_ROLE
        and previous_identity.get('grid_level') == 8
        and expected.get('grid_level') == 8
        and previous_config.get('rollout_hours') == 3
        and expected_config.get('rollout_hours') == 72
        and previous_config.get('learning_rate') == 1e-4
        and expected_config.get('learning_rate') == 5e-5
    )


def _is_authorized_wind_pilot_resume(previous, ref, expected):
    """Continue either archived wind pilot with the corrected buffer loader."""
    prior = previous['identity']
    experiment = prior['experiment_id']
    if (previous['epoch'] != 2 or previous['best_epoch'] != 2 or ref['epoch'] != 2
            or experiment not in WIND_PILOT_EPOCH_2 or ref['sha256'] != WIND_PILOT_EPOCH_2[experiment]
            or prior['commit'] != WIND_PILOT_SOURCE_COMMIT):
        return False
    prior_config, config = prior['config'], expected['config']
    schedule = {'epochs', 'patience', 'checkpoint_keep_every'}
    if (config['epochs'] <= previous['epoch']
            or any(prior_config.get(key) != config.get(key) for key in (prior_config.keys() | config.keys()) - schedule)
            or not _frozen_source_matches(prior, config)):
        return False
    # A copied run uses a new path for byte-identical station climatology.
    # Compare its digest and provenance with the rest of the numerical identity.
    relocation = {'commit', 'config', 'joint_source_sha256', 'station_climatology_path'}
    return all(prior.get(key) == expected.get(key) for key in (prior.keys() | expected.keys()) - relocation)


def _profile_config(value):
    """Validate shared training bounds without inheriting the old mesh<=2 pilot gate."""
    if set(value) - set(PROFILE_DEFAULT_CONFIG):
        raise ValueError('Unknown joint profile training configuration: ' + ', '.join(sorted(set(value)-set(PROFILE_DEFAULT_CONFIG))))
    result = dict(PROFILE_DEFAULT_CONFIG)
    result.update(value)
    for key in ('mesh_level', 'hidden', 'epochs', 'patience', 'threads', 'seed',
                'max_train_issues', 'max_validation_issues', 'max_test_issues',
                'max_records_per_window'):
        if type(result[key]) is not int:
            raise ValueError('Joint integer configuration differs: '+key)
    for key in ('hidden', 'epochs', 'patience', 'threads', 'max_train_issues',
                'max_validation_issues', 'max_test_issues', 'max_records_per_window'):
        if result[key] <= 0:
            raise ValueError('Invalid joint training bound: '+key)
    if not 0 <= result['mesh_level'] <= 8:
        raise ValueError('Joint mesh_level must be within 0..8.')
    if result['epochs'] > 8000 or result['max_records_per_window'] > 20000:
        raise ValueError('Joint experiment exceeds reviewed research limits.')
    for key in ('learning_rate', 'weight_decay', 'gradient_clip'):
        number = result[key]
        if type(number) not in (int, float) or not np.isfinite(number) or number < 0:
            raise ValueError('Invalid joint optimizer configuration: '+key)
    if result['learning_rate'] <= 0 or result['gradient_clip'] <= 0:
        raise ValueError('Positive learning rate and gradient clip are required.')
    return result


def _config(value):
    value = dict(value)
    policy = parse_policy(value.pop('physical_policy', {'architecture': 'hydrostatic_flow'}))
    if policy.architecture != 'hydrostatic_flow':
        raise ValueError('Joint experiment uses reviewed hydrostatic flow architecture.')
    surface_weight = value.pop('surface_weight', .5)
    if type(surface_weight) not in (int, float) or not 0 < surface_weight < 1:
        raise ValueError('Both measured branches require a positive loss weight.')
    surface_bias_weight = value.pop('surface_bias_weight', 0.5)
    if type(surface_bias_weight) not in (int, float) or not 0 <= surface_bias_weight <= 10:
        raise ValueError('surface_bias_weight must be a finite float >= 0.')
    rollout_hours = value.pop('rollout_hours', 72)
    edge_chunk_size = value.pop('edge_chunk_size', None)
    checkpoint_keep_every = value.pop('checkpoint_keep_every', None)
    target_limit = value.pop('max_profile_targets_per_window', None)
    segment_hours = value.pop('segment_hours', 6)
    validation_reduction = value.pop('validation_reduction', 'full_window')
    experiment_id = value.pop('experiment_id', 'joint-measured-observation-pilot')
    experiment_role = value.pop('experiment_role', 'joint_measured_science_pilot')
    scientific_acceptance = value.pop('scientific_acceptance', False)
    direct_wind = value.pop('direct_wind_momentum', False)
    if (type(rollout_hours) is not int or rollout_hours < 3 or rollout_hours > 72
            or rollout_hours % 3):
        raise ValueError('Joint rollout_hours must be a 3-hour step within 3..72.')
    if edge_chunk_size is not None and (type(edge_chunk_size) is not int or edge_chunk_size < 1):
        raise ValueError('edge_chunk_size must be a positive integer or null.')
    if checkpoint_keep_every is not None and (type(checkpoint_keep_every) is not int or checkpoint_keep_every < 1):
        raise ValueError('checkpoint_keep_every must be a positive integer or null.')
    if target_limit is not None and (type(target_limit) is not int or not 1 <= target_limit <= 20_000):
        raise ValueError('max_profile_targets_per_window must be an integer within 1..20000.')
    if type(segment_hours) is not int or not 3 <= segment_hours <= 72 or segment_hours % 3:
        raise ValueError('Training segments must be a 3-hour step within 3..72.')
    if validation_reduction not in ('full_window', 'segmented'):
        raise ValueError('Unknown joint validation reduction.')
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError('A nonempty experiment_id is required.')
    if not isinstance(experiment_role, str) or not experiment_role.strip():
        raise ValueError('A nonempty experiment_role is required.')
    if type(direct_wind) is not bool:
        raise ValueError('direct_wind_momentum must be boolean.')
    if scientific_acceptance is not False:
        raise ValueError('Joint research configuration cannot predeclare scientific acceptance.')

    result = _profile_config(value)
    if direct_wind:
        if result['mesh_level'] > 4 or experiment_role != 'joint_measured_science_pilot':
            raise ValueError('Direct wind momentum is available only in the Mesh-4-or-coarser science pilot.')
        result['direct_wind_momentum'] = True
    if result['hidden'] > 128:
        raise ValueError('Joint hidden exceeds reviewed budget.')
    if result['mesh_level'] == 8:
        if segment_hours > 6:
            raise ValueError('Mesh-8 segment length exceeds the reviewed 6-hour memory limit.')
        if experiment_role == MESH8_ROLE:
            if rollout_hours != 3:
                raise ValueError('Mesh-8 qualification is intentionally limited to a 3-hour rollout.')
            if result['hidden'] > 4:
                raise ValueError('Mesh-8 qualification hidden width is capped at 4 pending measured VRAM telemetry.')
            if result['epochs'] != 1:
                raise ValueError('Mesh-8 qualification performs exactly one training epoch.')
            if result['max_train_issues'] > 4 or result['max_validation_issues'] > 2 or result['max_test_issues'] > 2:
                raise ValueError('Mesh-8 qualification issue counts exceed the reviewed execution envelope.')
        elif experiment_role == MESH8_TRAIN_ROLE:
            if (type(rollout_hours) is not int or rollout_hours < 3 or rollout_hours > 72
                    or rollout_hours % 3 != 0):
                raise ValueError('Mesh-8 research training requires a 3-hour step rollout within 3..72.')
            if result['hidden'] > 4:
                raise ValueError('Mesh-8 research training hidden width is capped at 4 from measured 24 GiB VRAM.')
            if result['epochs'] < 1 or result['epochs'] > 8000:
                raise ValueError('Mesh-8 research training epochs must be within 1..8000.')
            if result['max_train_issues'] > 256 or result['max_validation_issues'] > 128 or result['max_test_issues'] > 128:
                raise ValueError('Mesh-8 research training issue counts exceed supported dataset issues.')
        else:
            raise ValueError('mesh_level=8 requires a supported mesh8 role (qualification or research training).')
        if edge_chunk_size is None or edge_chunk_size > 65536:
            raise ValueError('Mesh-8 requires explicit edge chunks <= 65536.')
        if policy.memory_budget_mib < 16384:
            raise ValueError('Mesh-8 requires at least a declared 16 GiB activation budget.')
        if grid_cell_count(8) != 655_362 or not 27.0 < nominal_area_scale_km(8) < 29.0:
            raise RuntimeError('Mesh-8 geometry contract differs from the reviewed experiment.')
    result.update(surface_weight=float(surface_weight), surface_bias_weight=float(surface_bias_weight),
                  physical_policy=policy.payload(),
                  rollout_hours=rollout_hours, edge_chunk_size=edge_chunk_size,
                  experiment_id=experiment_id, experiment_role=experiment_role,
                  scientific_acceptance=False)
    if checkpoint_keep_every is not None:
        result['checkpoint_keep_every'] = checkpoint_keep_every
    if target_limit is not None:
        result['max_profile_targets_per_window'] = target_limit
    if segment_hours != 6:
        result['segment_hours'] = segment_hours
    if validation_reduction != 'full_window':
        result['validation_reduction'] = validation_reduction
    return result


def _device(name='auto'):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)


def _build(dataset, norms, config, station_climate, device, climate_path=None, static_path=None):
    # The joint model consumes only the finest grid. Building 8->0 pyramids here
    # wasted memory and made the 655k-cell qualification needlessly expensive.
    # Mesh8 remains an explicit opt-in so historical callers keep the old guard.
    grid = build_mesh8_grid() if config['mesh_level'] == 8 else build_grid(config['mesh_level'])
    climate = None
    if climate_path is not None:
        if config['mesh_level'] == 8:
            from .mesh8_climatology import Mesh8SeasonalClimatology
            climate = Mesh8SeasonalClimatology(climate_path, grid)
        else:
            from .seasonal_climatology import SeasonalClimatology
            climate = SeasonalClimatology(climate_path, grid=grid)
    static = None
    if static_path is not None:
        from .joint_static import load_static
        loaded = load_static(static_path, grid)
        static = {'terrain_elevation_m': loaded['elevation_m'],
                  'terrain_land_fraction': loaded['land_mask'].astype(np.float32),
                  'terrain_slope': loaded['slope'], 'fingerprint': loaded['static_sha256']}
    model_class = JointObservationModel
    if config.get('direct_wind_momentum', False):
        from .joint_direct_wind_model import JointDirectWindModel
        model_class = JointDirectWindModel
    model = model_class(grid, norms, dataset.surface.latlon, station_climate.std,
                        station_climate.monthly, config['hidden'], climate, static).to(device)
    model.station_climatology_provenance = station_climate.metadata.get('joint_train_provenance')
    model.surface_bias_weight = config.get('surface_bias_weight', 0.5)
    model.static_path = static_path
    model.static_fingerprint = static.get('fingerprint') if static is not None else None
    model.physical_policy = parse_policy(config['physical_policy'])
    model.edge_chunk_size = config.get('edge_chunk_size')
    model.diagnose_measured_layers = config.get('validation_reduction') == 'segmented'
    return model


def normalized_history(model, raw, mask, issue):
    origin = utc(issue)
    months = torch.tensor([(origin - timedelta(hours=11-h)).month-1 for h in range(12)], device=model.xyz.device)
    x = torch.as_tensor(raw, dtype=torch.float32, device=model.xyz.device)
    m = torch.as_tensor(mask, dtype=torch.bool, device=model.xyz.device)
    baseline = model.surface_monthly[months]
    return torch.where(m, (x-baseline)/model.surface_scales, torch.zeros_like(x)), m


def supported_issues(dataset, split, limit, rollout_hours):
    """Select chronologically bounded issues that have real profile target coverage."""
    if not hasattr(dataset, 'profile') or not hasattr(dataset.profile, 'root'):
        return dataset.issues(split, limit)
    sqlite_path = dataset.profile.root / 'observations.sqlite'
    if not sqlite_path.is_file():
        return dataset.issues(split, limit)
    import sqlite3
    uri = sqlite_path.resolve().as_uri() + '?mode=ro'
    all_issues = dataset.issues(split)
    candidates = []
    with sqlite3.connect(uri, uri=True) as database:
        cursor = database.cursor()
        for issue in all_issues:
            start = issue.isoformat()
            end = (issue + timedelta(hours=rollout_hours)).isoformat()
            cursor.execute(
                'SELECT 1 FROM records WHERE split = ? AND observed > ? AND observed <= ? LIMIT 1',
                (split, start, end)
            )
            if cursor.fetchone() is not None:
                candidates.append(issue)
    if limit is not None and len(candidates) > limit:
        candidates = [candidates[i] for i in np.linspace(0, len(candidates) - 1, limit, dtype=int)]
    return candidates


def _batch(model, dataset, issue, limit, rollout_hours, *, do_backward=False, surface_weight=0.5,
           target_limit=None, segment_hours=6, segmented_validation=False):
    report = {}
    sample_options = {'target_horizon_hours': rollout_hours, 'policy': model.physical_policy, 'report': report}
    if target_limit is not None:
        sample_options['target_limit'] = target_limit
    raw, mask, target, target_mask, inputs, targets = dataset.sample(issue, limit, **sample_options)
    x, m = normalized_history(model, raw, mask, issue)
    cutoff = utc(issue) + timedelta(hours=rollout_hours)
    targets = [row for row in targets if utc(row['observed_at']) <= cutoff]
    steps = rollout_hours // 3
    target = target[:steps]
    target_mask = target_mask[:steps]

    if rollout_hours > 3 and ((do_backward and model.training) or segmented_validation):
        segment_steps = segment_hours // 3
        segments = [(start, min(start + segment_steps, steps)) for start in range(0, steps, segment_steps)]
        issue_dt = utc(issue)
        seg_target_lists = [
            [
                r for r in targets
                if issue_dt + timedelta(hours=start * 3) < utc(r['observed_at']) <= issue_dt + timedelta(hours=stop * 3)
            ]
            for start, stop in segments
        ]
        active_profile_segments = sum(1 for rows in seg_target_lists if rows)
        active_surface_steps = sum(stop - start for start, stop in segments if target_mask[start:stop].any())
        if not active_profile_segments and not active_surface_steps:
            raise ValueError('Joint issue has no admitted profile or surface targets.')
        state = None
        total_p = 0.0
        total_s = 0.0
        raw_profile = 0.0
        base_profile = 0.0
        thickness_loss = 0.0
        thickness_pairs = 0
        thickness_squares = 0.0
        squared_profile_errors = np.zeros(5)
        total_coverage = np.zeros(5, dtype=int)
        accepted_by_level = np.zeros((len(PRESSURE_HPA), 5), dtype=int)
        ym_sum = target_mask.sum((0, 1))

        for seg, (start_step, end_step) in enumerate(segments):
            start_hour = start_step * 3
            end_hour = end_step * 3

            if seg == 0:
                seg_frames = model(inputs, issue, surface_inputs=x, surface_mask=m, horizon_hours=end_hour)
            else:
                seg_frames = model([], issue, horizon_hours=end_hour, start_lead=start_hour, initial_state=state)

            seg_targets = seg_target_lists[seg]
            if seg_targets:
                loss_p, cov = objective(model, seg_frames, seg_targets)
                total_coverage += np.asarray(cov, dtype=int)
                objective_report = getattr(model, 'last_objective_report', {})
                raw_profile += float(objective_report.get(
                    'unpenalized_loss', loss_p.detach())) / active_profile_segments
                base_profile += float(objective_report.get(
                    'loss_without_thickness', loss_p.detach())) / active_profile_segments
                thickness_loss += objective_report.get('hydrostatic_thickness_loss', 0.) / active_profile_segments
                n_layers = objective_report.get('hydrostatic_thickness_pairs', 0)
                thickness_pairs += n_layers
                if n_layers:
                    thickness_squares += n_layers * objective_report['hydrostatic_thickness_rmse_k'] ** 2
                for index, variable in enumerate(PROFILE_VARIABLES[:5]):
                    rmse = objective_report.get('physical_rmse', {}).get(variable)
                    if rmse is not None:
                        squared_profile_errors[index] += cov[index] * rmse ** 2
                if 'accepted_by_level' in objective_report:
                    accepted_by_level += np.asarray(objective_report['accepted_by_level'])
            else:
                loss_p = None

            losses = []
            if target_mask[start_step:end_step].any():
                pred = torch.stack([f.native_normalized for f in seg_frames[1:]])
                y_seg = torch.as_tensor(target[start_step:end_step], dtype=torch.float32, device=model.xyz.device)
                ym_seg = torch.as_tensor(target_mask[start_step:end_step], dtype=torch.bool, device=model.xyz.device)
                months_seg = torch.tensor([f.valid_time.month-1 for f in seg_frames[1:]], device=model.xyz.device)
                anom_seg = (y_seg - model.surface_monthly[months_seg]) / model.surface_scales
                loss_s = anomaly_loss(pred, anom_seg, ym_seg, bias_weight=getattr(model, 'surface_bias_weight', 0.5))
                surface_fraction = (end_step - start_step) / active_surface_steps
                losses.append(surface_fraction * surface_weight * loss_s)
                total_s += float(loss_s.detach()) * surface_fraction
                del pred, loss_s
            if loss_p is not None:
                losses.append((1.0 - surface_weight) * loss_p / active_profile_segments)
                total_p += float(loss_p.detach()) / active_profile_segments
            if losses:
                seg_loss = sum(losses)
                if not torch.isfinite(seg_loss):
                    raise FloatingPointError('Nonfinite joint loss in segmented rollout.')
                if do_backward:
                    seg_loss.backward()
                del seg_loss

            state = model._final_state.detach()
            if do_backward:
                state.requires_grad_(True)
            del seg_frames, loss_p, losses
            if do_backward and model.xyz.device.type == 'cuda':
                torch.cuda.empty_cache()

        model.last_objective_report = {
            'unpenalized_loss': raw_profile,
            'loss_without_thickness': base_profile,
            'hydrostatic_thickness_loss': thickness_loss,
            'hydrostatic_thickness_pairs': thickness_pairs,
            'hydrostatic_thickness_rmse_k': (thickness_squares / thickness_pairs) ** .5 if thickness_pairs else None,
            'physical_rmse': {variable: float((squared_profile_errors[index] / total_coverage[index]) ** .5)
                              for index, variable in enumerate(PROFILE_VARIABLES[:5]) if total_coverage[index]},
            'accepted_by_level': accepted_by_level.tolist(),
        }
        p_tensor = torch.tensor(total_p, device=model.xyz.device)
        s_tensor = torch.tensor(total_s, device=model.xyz.device)
        return p_tensor, s_tensor, total_coverage, targets, ym_sum, report

    frames = model(inputs, issue, surface_inputs=x, surface_mask=m, horizon_hours=rollout_hours)
    if not targets:
        profile_loss = torch.tensor(0.0, device=model.xyz.device)
        counts = [0] * 5
        model.last_objective_report = {'unpenalized_loss': 0.0}
    else:
        profile_loss, counts = objective(model, frames, targets)
    prediction = torch.stack([f.native_normalized for f in frames[1:]])
    y = torch.as_tensor(target, dtype=torch.float32, device=model.xyz.device)
    ym = torch.as_tensor(target_mask, dtype=torch.bool, device=model.xyz.device)
    months = torch.tensor([f.valid_time.month-1 for f in frames[1:]], device=model.xyz.device)
    anomalies = (y-model.surface_monthly[months])/model.surface_scales
    bias_weight = getattr(model, 'surface_bias_weight', 0.5)
    surface_loss = anomaly_loss(prediction, anomalies, ym, bias_weight=bias_weight)
    return profile_loss, surface_loss, counts, targets, ym.sum((0, 1)).cpu().numpy(), report


def score(model, dataset, config, split, issues=None):
    model.eval()
    rows = []
    raw_profile_rows = []
    augmented_profile_rows = []
    thickness_pairs = 0
    thickness_squares = 0.0
    paired_counts = np.zeros(5, dtype=int)
    squared_profile_errors = np.zeros(5)
    with torch.no_grad():
        if issues is None:
            issues = supported_issues(dataset, split, config['max_'+split+'_issues'], config['rollout_hours'])
        for issue in issues:
            p, s, coverage, *_ = _batch(model, dataset, issue, config['max_records_per_window'], config['rollout_hours'],
                              target_limit=config.get('max_profile_targets_per_window'),
                              segment_hours=config.get('segment_hours', 6),
                              segmented_validation=config.get('validation_reduction') == 'segmented')
            report = getattr(model, 'last_objective_report', {})
            rows.append((float(report.get('loss_without_thickness', p)), float(s)))
            raw_profile_rows.append(float(report.get('unpenalized_loss', p)))
            augmented_profile_rows.append(float(p))
            n_layers = report.get('hydrostatic_thickness_pairs', 0)
            thickness_pairs += n_layers
            if n_layers:
                thickness_squares += n_layers * report['hydrostatic_thickness_rmse_k'] ** 2
            for index, variable in enumerate(PROFILE_VARIABLES[:5]):
                rmse = report.get('physical_rmse', {}).get(variable)
                if rmse is not None:
                    paired_counts[index] += coverage[index]
                    squared_profile_errors[index] += coverage[index] * rmse ** 2
    if not rows:
        raise ValueError('No joint '+split+' support.')
    means = np.mean(rows, axis=0)
    raw_p_mean = float(np.mean(raw_profile_rows))
    return {'profile': float(means[0]), 'surface': float(means[1]),
            'joint': float((1-config['surface_weight'])*means[0]+config['surface_weight']*means[1]),
            'profile_raw': raw_p_mean,
            'profile_augmented': float(np.mean(augmented_profile_rows)),
            'hydrostatic_thickness_pairs': thickness_pairs,
            'hydrostatic_thickness_rmse_k': (thickness_squares / thickness_pairs) ** .5 if thickness_pairs else None,
            'profile_physical': {variable: {'rmse': float((squared_profile_errors[index] / paired_counts[index]) ** .5),
                                            'count': int(paired_counts[index])}
                                 for index, variable in enumerate(PROFILE_VARIABLES[:5]) if paired_counts[index]},
            'issues': len(rows), 'rollout_hours': config['rollout_hours'],
            'reduction': config.get('validation_reduction', 'full_window'),
            'dataset_horizon_hours': dataset.horizon_hours}


def _state(model, state):
    persistent = model.state_dict()
    for name, buffer in model.named_buffers():
        if name not in persistent:
            continue
        if name not in state:
            raise ValueError('Checkpoint fixed buffer differs: '+name)
        restored = state[name].to(buffer.device)
        if buffer.is_sparse or restored.is_sparse:
            equal = buffer.is_sparse and restored.is_sparse and buffer.shape == restored.shape
            if equal:
                current, saved = buffer.coalesce(), restored.coalesce()
                equal = (torch.equal(current.indices(), saved.indices())
                         and torch.equal(current.values(), saved.values()))
        else:
            equal = torch.equal(buffer, restored)
        if not equal:
            raise ValueError('Checkpoint fixed buffer differs: '+name)
    model.load_state_dict(state, strict=True)


def _verify(dataset, norms, norm_path, norm_hash, model, station_path, station_hash):
    dataset.verify()
    norms.verify_sources()
    if digest(norm_path) != norm_hash or digest(station_path) != station_hash:
        raise ValueError('Joint fixed normalization changed.')
    if hasattr(model, 'climatology'):
        model.climatology.verify_sources()
    if model.static_path is not None:
        from .joint_static import load_static
        if load_static(model.static_path, model.grid)['static_sha256'] != model.static_fingerprint:
            raise ValueError('Immutable terrain changed.')


def _prune_intermediate_checkpoints(output, current_epoch, best_epoch, *, keep_every=None):
    """Retain milestone checkpoints (every 50 epochs or configured stride), latest, and best; prune intermediate state.pt to preserve disk space."""
    if keep_every is not None:
        stride = keep_every
        start_k = 1
    else:
        free_bytes = shutil.disk_usage(output).free
        low_disk = free_bytes < 30 * (1024**3)
        stride = 50
        start_k = 1 if low_disk else 2001
    for k in range(start_k, current_epoch):
        if k % stride != 0 and k != best_epoch:
            state_file = output / f'epoch-{k:04d}' / 'state.pt'
            if state_file.is_file():
                try:
                    state_file.unlink()
                except OSError:
                    pass


def _station_climatology(dataset, path, *, allow_fit):
    provenance = dataset.station_climatology_provenance()
    if path.is_symlink():
        raise ValueError('Joint station climatology symlink is forbidden.')
    if path.exists():
        station = StationClimatology.load(path)
        if station.metadata.get('joint_train_provenance') != provenance:
            raise ValueError('Joint station climatology train provenance differs or is missing.')
        if station.metadata.get('schema') != StationClimatology.SCHEMA:
            raise ValueError('Joint training requires station anomaly scales. Use a new experiment.')
        return station
    if not allow_fit:
        raise ValueError('Resume or frozen station climatology is missing.')
    first, stop = provenance['native_rows']
    times = [dataset.surface_start + timedelta(hours=hour) for hour in range(first, stop)]
    station = StationClimatology.fit(dataset.surface.values[first:stop], dataset.surface.mask[first:stop],
                                    times, np.ones(len(times), dtype=bool))
    station.metadata['joint_train_provenance'] = provenance
    station.metadata['data_kind'] = dataset.surface.manifest.get('data_kind', 'unknown')
    with tempfile.TemporaryDirectory(prefix='.joint-climatology-', dir=path.parent) as tmp:
        prepared = Path(tmp) / path.name
        station.save(prepared)
        with prepared.open('rb') as stream:
            os.fsync(stream.fileno())
        prepared.replace(path)
        sync_directory(path.parent)
    return station


def _frozen_station_climatology(dataset, identity):
    if identity.get('station_climatology_provenance') != dataset.station_climatology_provenance():
        raise ValueError('Frozen joint station climatology train provenance differs or is missing.')
    return _station_climatology(dataset, Path(identity['station_climatology_path']), allow_fit=False)


def _load_joint_warm_start(path, expected, device):
    path = Path(path)
    checkpoint_sha256 = digest(path)
    state = torch.load(path, map_location=device, weights_only=True)
    if digest(path) != checkpoint_sha256:
        raise ValueError('Warm-start joint checkpoint changed during loading.')
    parent = state.get('identity', {})
    required = ('architecture', 'joint_fingerprint', 'joint_source_sha256', 'grid_fingerprint',
                'norm_sha256', 'station_climatology_provenance', 'station_climatology_sha256',
                'climatology_sha256', 'static_fingerprint')
    if any(key not in parent or parent[key] != expected[key] for key in required):
        raise ValueError('Warm-start joint source, data or normalization identity differs.')
    return state, {'checkpoint_sha256': checkpoint_sha256, 'identity_sha256': digest_payload(parent),
                   'epoch': state['epoch']}


def train(dataset_path, norm_path, output, config, climatology_path=None, static_path=None, warm_start=None):
    config = _config(config)
    dataset = JointObservationDataset(dataset_path)
    dataset.surface.require_pressure_qc()
    if dataset.horizon_hours != 72:
        raise ValueError('Joint dataset identity currently requires the reviewed 72-hour guarded archive.')
    if config['rollout_hours'] > dataset.horizon_hours:
        raise ValueError('Experiment rollout exceeds the prepared guarded dataset horizon.')
    if config['mesh_level'] == 8 and (climatology_path is None or static_path is None):
        raise ValueError('Mesh-8 qualification requires verified climatology and static terrain artifacts.')
    norm_path = Path(norm_path).resolve()
    norm_hash = digest(norm_path)
    norms = load_normalization(json.loads(norm_path.read_text()))
    if norms.payload['source_identity'] != {
            'dataset_manifest_sha256': dataset.profile.manifest_sha256,
            **{key: dataset.profile.manifest[key] for key in ('database_sha256', 'source_sha256', 'admission_sha256')}}:
        raise ValueError('GraphCast norms belong to another admitted profile dataset.')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = _device()
        if config['mesh_level'] == 8 and device.type != 'cuda':
            raise ValueError('Mesh-8 end-to-end qualification requires a CUDA compute node.')
        torch.set_num_threads(config['threads'])
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
        station_path = output/'station_climatology.npz'
        station_climate = _station_climatology(dataset, station_path, allow_fit=not (output/'latest.json').exists())
        station_hash = digest(station_path)
        model = _build(dataset, norms, config, station_climate, device, climatology_path, static_path)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
        expected = {**identity(dataset.profile, config, device), 'architecture': ARCHITECTURE,
                    'experiment_id': config['experiment_id'], 'experiment_role': config['experiment_role'],
                    'grid_level': model.grid.level, 'grid_cells': model.grid.n_cells,
                    'grid_fingerprint': model.grid.fingerprint,
                    'grid_area_method': model.grid.area_method,
                    'nominal_area_scale_km': model.grid.nominal_area_scale_km,
                    'rollout_hours': config['rollout_hours'],
                    'joint_dataset_path': str(Path(dataset_path).resolve()), 'joint_fingerprint': dataset.fingerprint,
                    'norm_path': str(norm_path), 'norm_sha256': norm_hash,
                    'station_climatology_path': str(station_path), 'station_climatology_sha256': station_hash,
                    'station_climatology_provenance': station_climate.metadata['joint_train_provenance'],
                    'climatology_path': str(Path(climatology_path).resolve()) if climatology_path else None,
                    'climatology_sha256': model.climatology.fingerprint if climatology_path else None,
                    'static_path': str(Path(static_path).resolve()) if static_path else None,
                    'static_fingerprint': model.static_fingerprint,
                    'joint_source_sha256': _joint_source_hashes(config)}
        completed, best, best_epoch, stale = 0, float('inf'), None, 0
        best_ref = None
        trained = np.zeros((37, 5), dtype=bool)
        if (output/'latest.json').exists():
            ref = json.loads((output/'latest.json').read_text())
            previous = torch.load(checkpoint_path(output, ref), map_location=device, weights_only=True)
            prev_ident = previous['identity']
            ancestor = prev_ident.get('warm_start')
            if warm_start is not None and (ancestor is None or digest(Path(warm_start)) != ancestor['checkpoint_sha256']):
                raise ValueError('Warm-start checkpoint differs from the resumed ancestry.')
            if ancestor is not None:
                expected['warm_start'] = ancestor
            rollout_transition = _is_authorized_mesh8_72h_resume(previous, ref, expected)
            wind_pilot_transition = _is_authorized_wind_pilot_resume(previous, ref, expected)
            schedule_keys = {'epochs', 'patience', 'experiment_id', 'surface_bias_weight', 'checkpoint_keep_every'}
            if rollout_transition:
                schedule_keys.update({'rollout_hours', 'learning_rate', 'edge_chunk_size'})
            policy_schedule_keys = {'bias_weight', 'bias_mode', 'quadrature_mode', 'coupled_wind_loss', 'bias_gate_min_count'}
            prev_cfg = dict(prev_ident.get('config', {}))
            exp_cfg = dict(expected.get('config', {}))
            prev_pol = {k: v for k, v in prev_cfg.get('physical_policy', {}).items() if k not in policy_schedule_keys}
            exp_pol = {k: v for k, v in exp_cfg.get('physical_policy', {}).items() if k not in policy_schedule_keys}
            shared_keys = (set(prev_cfg) | set(exp_cfg)) - schedule_keys - {'physical_policy'}
            config_match = (
                all(prev_cfg.get(k) == exp_cfg.get(k) for k in shared_keys) and
                prev_pol == exp_pol and
                exp_cfg.get('epochs', 0) >= previous['epoch']
            )
            ignore_keys = {'commit', 'config', 'experiment_id'} if config_match else set()
            if config_match and rollout_transition:
                ignore_keys.add('rollout_hours')
            ident_match = (
                prev_ident == expected or (
                    config_match and
                    all(prev_ident.get(k) == expected.get(k) for k in set(prev_ident) | set(expected) if k not in ignore_keys)
                )
            )
            if not (ident_match or wind_pilot_transition):
                raise ValueError('Joint C2 source/data/norm/optimizer/numerical identity changed.')
            _state(model, previous['model']); optimizer.load_state_dict(previous['optimizer'])
            if rollout_transition:
                for group in optimizer.param_groups:
                    group['lr'] = config['learning_rate']
            _restore_rng(previous, device)
            completed, best, best_epoch, stale = previous['epoch'], previous['best'], previous['best_epoch'], previous['stale']
            best_ref = ref if best_epoch == completed else previous.get('best_ref')
            if best_ref is None and (output/'best.json').exists():
                best_ref = json.loads((output/'best.json').read_text())
            if exp_cfg.get('epochs', 0) > completed and (
                wind_pilot_transition
                or stale >= exp_cfg.get('patience', config['patience'])
                or prev_cfg.get('surface_bias_weight', 0.0) != exp_cfg.get('surface_bias_weight', 0.0)
                or prev_pol != exp_pol
                or prev_cfg.get('physical_policy') != exp_cfg.get('physical_policy')
                or prev_cfg.get('rollout_hours') != exp_cfg.get('rollout_hours')
            ):
                best = float('inf')
                best_epoch = completed
                best_ref = ref
                stale = 0
            if best_ref is None or best_ref['epoch'] != best_epoch:
                raise ValueError('Joint C2 best checkpoint reference is missing or inconsistent.')
            checkpoint_path(output, best_ref)
            save(output/'best.json', best_ref)
            if (output/'complete.json').exists() and exp_cfg.get('epochs', 0) > completed:
                (output/'complete.json').unlink()
            trained = np.asarray(previous['trained_variable_mask'], dtype=bool)
        elif warm_start is not None:
            warm_state, expected['warm_start'] = _load_joint_warm_start(warm_start, expected, device)
            _state(model, warm_state['model'])
            if 'trained_variable_mask' in warm_state:
                trained = np.asarray(warm_state['trained_variable_mask'], dtype=bool)
        cached_train_issues = supported_issues(dataset, 'train', config['max_train_issues'], config['rollout_hours'])
        cached_val_issues = supported_issues(dataset, 'validation', config['max_validation_issues'], config['rollout_hours'])
        if not cached_train_issues or not cached_val_issues:
            raise ValueError('No supported joint train/validation issues.')
        for epoch in range(completed+1, config['epochs']+1):
            started = time.monotonic()
            _verify(dataset, norms, norm_path, norm_hash, model, station_path, station_hash)
            verification_seconds = time.monotonic() - started
            train_started = time.monotonic()
            model.train(); losses = []; gradients = {}; counts = np.zeros(5, int); native_counts = np.zeros(6, int)
            thickness_pairs = 0
            thickness_losses = []
            if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
            issues = list(cached_train_issues)
            random.shuffle(issues)
            for issue in issues:
                optimizer.zero_grad(set_to_none=True)
                if config['rollout_hours'] > 3:
                    p, s, coverage, _, nc, qc = _batch(
                        model, dataset, issue, config['max_records_per_window'], config['rollout_hours'],
                        do_backward=True, surface_weight=config['surface_weight'],
                        target_limit=config.get('max_profile_targets_per_window'),
                        segment_hours=config.get('segment_hours', 6))
                    loss = (1-config['surface_weight'])*p+config['surface_weight']*s
                else:
                    p, s, coverage, _, nc, qc = _batch(
                        model, dataset, issue, config['max_records_per_window'], config['rollout_hours'],
                        target_limit=config.get('max_profile_targets_per_window'))
                    loss = (1-config['surface_weight'])*p+config['surface_weight']*s
                    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite joint loss.')
                    loss.backward()
                counts += coverage; native_counts += nc
                objective_report = getattr(model, 'last_objective_report', {})
                thickness_pairs += objective_report.get('hydrostatic_thickness_pairs', 0)
                thickness_losses.append(objective_report.get('hydrostatic_thickness_loss', 0.))
                for name, param in model.named_parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all(): raise FloatingPointError('Nonfinite gradient: '+name)
                    gradients[name] = gradients.get(name, False) or (param.grad is not None and bool(param.grad.abs().sum() > 0))
                if 'accepted_by_level' in objective_report:
                    trained |= np.asarray(objective_report['accepted_by_level']) > 0
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
                optimizer.step(); losses.append(float(loss.detach()))
                save(output/'progress.json', {'epoch': epoch, 'optimizer_steps': len(losses), 'train_issues': len(issues),
                    'loss': losses[-1], 'profile_loss': float(p.detach()), 'surface_loss': float(s.detach()),
                    'seconds': time.monotonic()-started, 'device': str(device), 'source_commit': expected['commit'],
                    'experiment_id': config['experiment_id'], 'mesh_level': model.grid.level,
                    'grid_cells': model.grid.n_cells, 'rollout_hours': config['rollout_hours'], 'qc': qc})
            if not losses or not all(gradients.values()) or not (counts > 0).all() or not (native_counts > 0).all():
                raise ValueError('Incomplete joint branch or measured variable gradient support.')
            if config['physical_policy'].get('hydrostatic_thickness_weight', 0.) > 0 and thickness_pairs == 0:
                raise ValueError('Measured hydrostatic layers provided no training support.')
            validation_started = time.monotonic()
            train_seconds = validation_started - train_started
            validation = score(model, dataset, config, 'validation', issues=cached_val_issues)
            validation_seconds = time.monotonic() - validation_started
            improved = validation['joint'] < best
            if improved: best, best_epoch, stale = validation['joint'], epoch, 0
            else: stale += 1
            verification_started = time.monotonic()
            _verify(dataset, norms, norm_path, norm_hash, model, station_path, station_hash)
            verification_seconds += time.monotonic() - verification_started
            temporary = output/f'.epoch-{epoch:04d}'; temporary.mkdir()
            rng = np.random.get_state()
            state = {'identity': expected, 'epoch': epoch, 'best': best, 'best_epoch': best_epoch, 'stale': stale,
                     'best_ref': best_ref,
                     'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'trained_variable_mask': trained.tolist(),
                     'python_rng': random.getstate(), 'numpy_rng': (rng[0], rng[1].tolist(), *rng[2:]),
                     'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}
            torch.save(state, temporary/'state.pt')
            with (temporary/'state.pt').open('rb') as file: os.fsync(file.fileno())
            metrics = {'epoch': epoch, 'train_loss': float(np.mean(losses)), 'validation': validation,
                       'seconds': time.monotonic()-started, 'nonzero_gradients': gradients,
                       'timing': {'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
                                  'source_verification_seconds': verification_seconds},
                       'profile_target_counts': counts.tolist(), 'native_target_counts': native_counts.tolist(),
                       'hydrostatic_thickness_pairs': thickness_pairs,
                       'hydrostatic_thickness_loss': float(np.mean(thickness_losses)),
                       'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                       'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
                       'parameters': sum(p.numel() for p in model.parameters()),
                       'experiment_id': config['experiment_id'], 'experiment_role': config['experiment_role'],
                       'mesh_level': model.grid.level, 'grid_cells': model.grid.n_cells,
                       'grid_fingerprint': model.grid.fingerprint, 'grid_area_method': model.grid.area_method,
                       'nominal_area_scale_km': model.grid.nominal_area_scale_km,
                       'rollout_hours': config['rollout_hours'], 'edge_chunk_size': config.get('edge_chunk_size'),
                       'scientific_acceptance': False}
            save(temporary/'metrics.json', metrics); sync_directory(temporary)
            final = output/f'epoch-{epoch:04d}'
            if final.exists():
                raise FileExistsError('Unindexed joint epoch exists; preserve it for reconciliation.')
            temporary.rename(final); sync_directory(output)
            ref = {'directory': final.name, 'epoch': epoch, 'sha256': digest(final/'state.pt')}
            save(output/'latest.json', ref)
            if improved:
                best_ref = ref
                save(output/'best.json', best_ref)
            _prune_intermediate_checkpoints(output, epoch, best_epoch, keep_every=config.get('checkpoint_keep_every'))
            print(json.dumps(metrics), flush=True)
            if stale >= config['patience']: break
        save(output/'complete.json', {'identity': expected, 'status': STATUS, 'best_epoch': best_epoch,
            'experiment_id': config['experiment_id'], 'experiment_role': config['experiment_role'],
            'mesh_level': model.grid.level, 'grid_cells': model.grid.n_cells,
            'nominal_area_scale_km': model.grid.nominal_area_scale_km,
            'rollout_hours': config['rollout_hours'], 'scientific_acceptance': False,
            'omega': 'unavailable_no_measured_targets',
            'below_ground_issuance': 'unknown_global_surface_pressure',
            'test_independence': 'previously seen periods; diagnostic only',
            'trained_variable_mask': trained.tolist(),
            'lead_hours': list(range(3, config['rollout_hours']+1, 3)),
            'dataset_lead_hours': dataset.lead_hours})


def _frozen_source_matches(expected, config):
    current = _joint_source_hashes(config)
    saved = expected.get('joint_source_sha256')
    if saved == current:
        return True
    # The archived pilot predates restoration of derived, nonpersistent buffers.
    # Only the trainer may differ, and resume separately pins both checkpoint hashes.
    if expected.get('commit') != WIND_PILOT_SOURCE_COMMIT:
        return False
    current['joint_observation_training.py'] = WIND_PILOT_TRAINER_SHA256
    return saved == current


def _restore_joint_checkpoint(dataset_path, expected, state, checkpoint_sha256, device='auto'):
    """Restore a joint checkpoint already checked against its artifact digest."""
    if state.get('identity') != expected or expected.get('architecture') != ARCHITECTURE:
        raise ValueError('Frozen joint checkpoint identity differs.')
    config = expected.get('config')
    if not isinstance(config, dict) or not _frozen_source_matches(expected, config):
        raise ValueError('Frozen joint model source map or configuration is incomplete or changed.')
    dataset = JointObservationDataset(dataset_path)
    if dataset.fingerprint != expected['joint_fingerprint']:
        raise ValueError('Frozen joint dataset changed.')
    norms = load_normalization(json.loads(Path(expected['norm_path']).read_text()))
    station = _frozen_station_climatology(dataset, expected)
    model = _build(dataset, norms, expected['config'], station, _device(device), expected['climatology_path'], expected.get('static_path'))
    _verify(dataset, norms, expected['norm_path'], expected['norm_sha256'], model,
            expected['station_climatology_path'], expected['station_climatology_sha256'])
    if model.grid.fingerprint != expected.get('grid_fingerprint') or model.grid.n_cells != expected.get('grid_cells'):
        raise ValueError('Frozen mesh geometry differs.')
    if model.static_fingerprint != expected.get('static_fingerprint'):
        raise ValueError('Frozen terrain fingerprint differs.')
    if hasattr(model, 'climatology') and model.climatology.fingerprint != expected['climatology_sha256']:
        raise ValueError('Frozen climate fingerprint differs.')
    _state(model, state['model']); model.eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    model.trained_variable_mask = np.asarray(state['trained_variable_mask'], dtype=bool)
    model.frozen_metadata = {'config': expected['config'], 'epoch': state['epoch'],
                             'identity': expected, 'trained_variable_mask': state['trained_variable_mask']}
    model.frozen_checkpoint_sha256 = checkpoint_sha256
    return model, dataset


def load_frozen(dataset_path, training, device='auto'):
    training = Path(training)
    completion = json.loads((training/'complete.json').read_text())
    if completion['status'] != STATUS:
        raise ValueError('Joint training is incomplete.')
    ref = json.loads((training/'best.json').read_text())
    state = torch.load(checkpoint_path(training, ref), map_location='cpu', weights_only=True)
    if ref['epoch'] != completion['best_epoch'] or state['epoch'] != ref['epoch']:
        raise ValueError('Joint best checkpoint epoch differs.')
    return _restore_joint_checkpoint(dataset_path, completion['identity'], state, ref['sha256'], device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True); parser.add_argument('--norm', required=True)
    parser.add_argument('--output', required=True); parser.add_argument('--config', required=True)
    parser.add_argument('--climatology'); parser.add_argument('--static')
    parser.add_argument('--warm-start')
    args = parser.parse_args(argv)
    train(args.dataset, args.norm, args.output, json.loads(Path(args.config).read_text()),
          args.climatology, args.static, warm_start=args.warm_start)


if __name__ == '__main__': main()
