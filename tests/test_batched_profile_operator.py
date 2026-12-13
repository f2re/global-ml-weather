"""Compare batched profile equivalents and gradients to the single-row operator."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.analysis.observation_operator import _prediction
from global_weather.grid import build_grid, latlon
from global_weather.vertical import PROFILE_UNITS, PROFILE_VARIABLES


ISSUE = datetime(2026, 12, 9, 0, tzinfo=timezone.utc)
LEVELS = (90_000, 70_000, 50_000)


def _record(variable, when, pressure, coordinates):
    lat, lon = map(float, coordinates)
    return {
        'variable': variable,
        'units': PROFILE_UNITS[PROFILE_VARIABLES.index(variable)],
        'observed_at': when,
        'pressure_pa': pressure,
        'latitude': lat,
        'longitude': lon,
    }


def _frames(grid, dtype, wind_basis):
    generator = torch.Generator().manual_seed(42)
    frames = []
    for hour in (0, 3, 6):
        values = torch.randn(grid.n_cells, len(LEVELS), len(PROFILE_VARIABLES),
                             dtype=dtype, generator=generator)
        frames.append(SimpleNamespace(
            valid_time=ISSUE + timedelta(hours=hour),
            profiles=values,
            profile_mask=torch.ones(values.shape[:2], dtype=torch.bool),
            profile_variable_mask=torch.ones_like(values, dtype=torch.bool),
            wind_basis=wind_basis,
        ))
    return frames


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('wind_basis,neighbours', [('local_enu_vector', 3), (None, 1)])
def test_batched_profile_values_support_and_gradients_match_single_rows(dtype, wind_basis, neighbours):
    grid = build_grid(1)
    frames = _frames(grid, dtype, wind_basis)
    at_centre = tuple(latlon(grid.xyz[0]))
    frames[0].profile_variable_mask[0, 1, 3] = False  # A masked north wind also masks vector U.
    frames[0].profiles[0, 1, 3] = torch.nan
    frames[1].profile_mask[0, 0] = False  # No pressure extrapolation at this cell.
    frames[1].profiles[0, 0, :] = torch.nan
    frames[2].profile_variable_mask[..., 4] = False
    frames[2].profiles[..., 4] = torch.nan
    for frame in frames:
        frame.profiles.requires_grad_()

    non_grid_time = (ISSUE + timedelta(hours=1, minutes=45, microseconds=1)).astimezone(
        timezone(timedelta(hours=3)),
    ).isoformat()
    records = [_record(variable, non_grid_time, 63_000, (89, 179.5)) for variable in PROFILE_VARIABLES]
    records.extend([
        _record('temperature', ISSUE + timedelta(hours=6), 50_000, at_centre),
        _record('specific_humidity', ISSUE, 90_000, (-10, -179.9)),
        _record('u', ISSUE, 70_000, at_centre),
        _record('v', ISSUE, 70_000, at_centre),
        _record('temperature', ISSUE + timedelta(hours=3), 80_000, at_centre),
        _record('temperature', ISSUE + timedelta(hours=3), 70_000, at_centre),
        _record('geopotential', ISSUE + timedelta(hours=4), 60_000, (32, 29)),
        _record('temperature', ISSUE + timedelta(hours=7), 70_000, at_centre),
        _record('temperature', ISSUE - timedelta(microseconds=1), 70_000, at_centre),
        _record('temperature', ISSUE, 92_000, at_centre),
        _record('temperature', ISSUE, 42_000, at_centre),
    ])
    values, support = predict_profiles_batched(frames[::-1], grid, torch.tensor(LEVELS), records,
                                               neighbours=neighbours)
    references = [_prediction(frames, grid, row, LEVELS, neighbours) for row in records]
    expected_support = torch.tensor([result is not None for result in references])
    torch.testing.assert_close(support, expected_support)
    assert values[~support].isnan().all()
    expected = torch.stack([result[0] for result in references if result is not None])
    torch.testing.assert_close(values[support], expected)

    coefficients = torch.linspace(0.5, 2, len(expected), dtype=dtype)
    fields = [frame.profiles for frame in frames]
    expected_grad = torch.autograd.grad((expected * coefficients).sum(), fields)
    batched_grad = torch.autograd.grad((values[support] * coefficients).sum(), fields)
    for actual, expected in zip(batched_grad, expected_grad):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected)


def test_wind_nonfinite_check_short_circuits_an_unsupported_left_frame():
    grid = build_grid(1)
    frames = _frames(grid, torch.float64, 'local_enu_vector')
    at_centre = latlon(grid.xyz[0])
    row = _record('u', ISSUE + timedelta(hours=1), 70_000, at_centre)
    frames[0].profile_variable_mask[0, 1, 3] = False
    frames[1].profiles[0, 1, 3] = torch.nan
    values, support = predict_profiles_batched(frames, grid, LEVELS, [row])
    assert not support.item()
    assert values.isnan().item()

    frames[0].profile_variable_mask[0, 1, 3] = True
    with pytest.raises(ValueError, match='nonfinite_vector_prediction'):
        predict_profiles_batched(frames, grid, LEVELS, [row])


def test_nonfinite_scalar_on_effective_support_is_an_error():
    grid = build_grid(1)
    frames = _frames(grid, torch.float64, 'local_enu_vector')
    frames[0].profiles[0, 1, 0] = torch.nan
    row = _record('temperature', ISSUE, 70_000, latlon(grid.xyz[0]))
    with pytest.raises(ValueError, match='nonfinite_prediction'):
        predict_profiles_batched(frames, grid, LEVELS, [row])
    frames[0].profile_variable_mask[0, 1, 0] = False
    value, support = predict_profiles_batched(frames, grid, LEVELS, [row])
    assert not support.item()
    assert value.isnan().item()


def test_batched_operator_requires_aware_times_and_matching_units():
    grid = build_grid(1)
    frames = _frames(grid, torch.float64, 'local_enu_vector')
    row = _record('temperature', ISSUE.replace(tzinfo=None), 70_000, (20, 30))
    with pytest.raises(ValueError, match='часовой пояс'):
        predict_profiles_batched(frames, grid, LEVELS, [row])
    with pytest.raises(ValueError, match='Единицы'):
        predict_profiles_batched(frames, grid, LEVELS, [dict(row, observed_at=ISSUE, units='deg C')])
