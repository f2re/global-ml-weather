"""Batch the forecast-to-profile observation operator without changing its support."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from functools import cache

import numpy as np
import torch

from ..grid import unit_xyz
from ..vertical import PROFILE_UNITS, PROFILE_VARIABLES, validate_levels
from .observation_operator import _finite, _utc, _vertical


@dataclass(frozen=True)
class _Sampling:
    cells: torch.Tensor
    levels: torch.Tensor
    variable: torch.Tensor
    horizontal: torch.Tensor
    active_cells: torch.Tensor
    vertical: torch.Tensor
    source_basis: torch.Tensor
    target_direction: torch.Tensor


def _enu_basis(latitude, longitude):
    east = np.stack((-np.sin(longitude), np.cos(longitude), np.zeros_like(longitude)), axis=-1)
    north = np.stack((-np.sin(latitude) * np.cos(longitude), -np.sin(latitude) * np.sin(longitude),
                      np.cos(latitude)), axis=-1)
    return np.stack((east, north), axis=-2)


def _sampling(reference, grid, latitude, longitude, levels, vertical, variable, neighbours):
    # A list of ranks keeps the neighbour axis even for k=1.
    ranks = list(range(1, min(neighbours, grid.n_cells) + 1))
    distance, cells = grid.tree.query(unit_xyz(latitude, longitude), k=ranks)
    horizontal = 1.0 / np.maximum(distance, 1e-9)**2
    horizontal /= horizontal.sum(axis=1, keepdims=True)
    centres = distance[:, 0] < 1e-12
    horizontal[centres] = 0
    horizontal[centres, 0] = 1

    xyz = grid.xyz[cells]
    source_longitude = np.arctan2(xyz[..., 1], xyz[..., 0])
    source_latitude = np.arctan2(xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1]))
    source_basis = _enu_basis(source_latitude, source_longitude)
    target_basis = _enu_basis(np.deg2rad(latitude), np.deg2rad(longitude))
    target_direction = target_basis[np.arange(len(variable)), np.where(np.asarray(variable) == 2, 0, 1)]

    def indices(values):
        return torch.as_tensor(values, dtype=torch.long, device=reference.device)

    return _Sampling(indices(cells), indices(levels), indices(variable), reference.new_tensor(horizontal),
                     torch.as_tensor(horizontal > 0, device=reference.device),
                     reference.new_tensor(np.asarray(vertical)), reference.new_tensor(source_basis),
                     reference.new_tensor(target_direction))


def _sample(frame, sampling, rows):
    cells = sampling.cells[rows, :, None]
    levels = sampling.levels[rows, None, :]
    variable = sampling.variable[rows, None, None]
    horizontal = sampling.horizontal[rows, :, None]
    vertical = sampling.vertical[rows, None, :]
    values = frame.profiles[cells, levels, variable]
    valid = frame.profile_mask[cells, levels] & sampling.active_cells[rows, :, None]
    variable_mask = getattr(frame, 'profile_variable_mask', None)
    if variable_mask is not None:
        valid &= variable_mask[cells, levels, variable]

    bad_vector = torch.zeros(len(rows), dtype=torch.bool, device=values.device)
    if getattr(frame, 'wind_basis', None) == 'local_enu_vector':
        wind = (variable == 2) | (variable == 3)
        pair = frame.profiles[cells, levels, 2:4]
        pair_valid = valid
        if variable_mask is not None:
            pair_valid = pair_valid & variable_mask[cells, levels, 2:4].all(dim=-1)
        pair_finite = torch.isfinite(pair).all(dim=-1)
        bad_vector = (wind & pair_valid & ~pair_finite).any(dim=(1, 2))
        pair = torch.where((wind & pair_valid & pair_finite)[..., None], pair, 0)
        vectors = torch.einsum('nklv,nkvd->nkld', pair, sampling.source_basis[rows])
        projected = torch.einsum('nkld,nd->nkl', vectors, sampling.target_direction[rows])
        values = torch.where(wind, projected, values)
        valid = torch.where(wind, pair_valid, valid)

    # The two pressure endpoints must be present in the same horizontal cell.
    valid = valid.all(dim=2, keepdim=True)
    weights = horizontal * vertical * valid
    total = weights.sum(dim=(1, 2))
    supported = total > 0
    finite = torch.isfinite(values)
    bad_scalar = supported & (valid & ~finite).any(dim=(1, 2))
    values = torch.where(valid & finite, values, 0)
    result = (values * weights).sum(dim=(1, 2)) / torch.where(supported, total, 1)
    return result, supported, torch.where(bad_vector, 2, bad_scalar.to(torch.int8))


def predict_profiles_batched(frames, grid, pressure_axis_pa, records, *, neighbours=3):
    """Return differentiable equivalents and Boolean support in input record order.

    Accepts admitted profile targets only. Uses the original operator's UTC
    time brackets, log-pressure interpolation, spherical IDW and ENU projection.
    Unsupported rows have NaN equivalents. A frame visit gathers all its
    requested observations together, with one finite-value check for the batch.
    """
    if not frames:
        raise ValueError('Нет кадров прогноза.')
    if type(neighbours) is not int or neighbours < 1 or grid.n_cells < 1:
        raise ValueError('Нужна непустая сетка и положительное целое число соседей.')
    frames = sorted(frames, key=lambda frame: _utc(frame.valid_time))
    times = [_utc(frame.valid_time) for frame in frames]
    if len(set(times)) != len(times):
        raise ValueError('Повторное время кадра прогноза.')
    if isinstance(pressure_axis_pa, torch.Tensor):
        pressure_axis_pa = pressure_axis_pa.detach().cpu().numpy()
    pressure_axis = validate_levels(pressure_axis_pa)
    reference = frames[0].profiles
    shape = (grid.n_cells, len(pressure_axis), len(PROFILE_VARIABLES))
    for frame in frames:
        if (frame.profiles.shape != shape or frame.profiles.device != reference.device
                or frame.profiles.dtype != reference.dtype or not torch.is_floating_point(frame.profiles)
                or frame.profile_mask.shape != shape[:2] or frame.profile_mask.dtype != torch.bool
                or frame.profile_mask.device != reference.device):
            raise ValueError('Несовместимые профильные кадры.')
        variable_mask = getattr(frame, 'profile_variable_mask', None)
        if variable_mask is not None and (
                not isinstance(variable_mask, torch.Tensor) or variable_mask.dtype != torch.bool
                or variable_mask.shape != shape or variable_mask.device != reference.device):
            raise ValueError('invalid_profile_variable_mask')

    # Some reports repeat the same pressure across quantities or profiles.
    vertical_links = cache(lambda pressure: _vertical(pressure_axis, pressure))
    records = list(records)
    requested_frames = [[] for _ in frames]
    record_indices, latitude, longitude, variables, levels, vertical = [], [], [], [], [], []
    endpoints, temporal = [], []
    for index, record in enumerate(records):
        when = _utc(record.get('observed_at'))
        right = bisect_left(times, when)
        if right == len(times) or (right == 0 and when < times[0]):
            continue
        left = right if when == times[right] else right - 1
        lat = _finite(record.get('latitude'), 'широта', -90, 90)
        lon = _finite(record.get('longitude'), 'долгота', -180, 180)
        variable = PROFILE_VARIABLES.index(record.get('variable'))
        if record.get('units') != PROFILE_UNITS[variable]:
            raise ValueError('Единицы наблюдения не совпадают с выходом модели.')
        links = vertical_links(_finite(record.get('pressure_pa'), 'давление', 1, 120000))
        if links is None:
            continue
        pressure_indices, weights = links
        if len(pressure_indices) == 1:
            pressure_indices = (pressure_indices[0], pressure_indices[0])
            weights = (1., 0.)
        row = len(record_indices)
        record_indices.append(index)
        latitude.append(lat)
        longitude.append(lon)
        variables.append(variable)
        levels.append(pressure_indices)
        vertical.append(weights)
        left_position = len(requested_frames[left])
        requested_frames[left].append(row)
        right_position, alpha = left_position, 0.0
        if left != right:
            right_position = len(requested_frames[right])
            requested_frames[right].append(row)
            alpha = (when - times[left]).total_seconds() / (times[right] - times[left]).total_seconds()
        endpoints.append((left, left_position, right, right_position))
        temporal.append((1 - alpha, alpha))

    values = reference.new_full((len(records),), torch.nan)
    support = torch.zeros(len(records), dtype=torch.bool, device=reference.device)
    if not record_indices:
        return values, support
    sampling = _sampling(reference, grid, latitude, longitude, levels, vertical, variables, neighbours)

    offsets = np.cumsum([0] + [len(rows) for rows in requested_frames])
    positions = np.asarray(endpoints)
    left_rows = torch.as_tensor(offsets[positions[:, 0]] + positions[:, 1], device=reference.device)
    right_rows = torch.as_tensor(offsets[positions[:, 2]] + positions[:, 3], device=reference.device)
    samples = [_sample(frame, sampling, torch.as_tensor(rows, device=reference.device))
               for frame, rows in zip(frames, requested_frames) if rows]
    sampled, available, errors = (torch.cat(items) for items in zip(*samples))
    # Match the single-row operator's short-circuit when the left frame has
    # no support. Wind validity in that frame is checked before this decision.
    error = torch.maximum(errors[left_rows], torch.where(available[left_rows], errors[right_rows], 0))
    error_code = int(error.max())
    if error_code:
        raise ValueError('nonfinite_vector_prediction' if error_code == 2 else 'nonfinite_prediction')

    temporal_weights = reference.new_tensor(temporal)
    prediction = temporal_weights[:, 0] * sampled[left_rows] + temporal_weights[:, 1] * sampled[right_rows]
    supported = available[left_rows] & available[right_rows]
    positions = torch.as_tensor(record_indices, device=reference.device)
    return (values.index_copy(0, positions, torch.where(supported, prediction, torch.nan)),
            support.index_copy(0, positions, supported))
