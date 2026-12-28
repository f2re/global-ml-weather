import json

import numpy as np
import pytest

from scripts.stability_budget import budget


def test_cross_term_counted_once_and_rotation_error_separate():
    # W=(3,4), rotated=(-4,4), P=(2,0), L=(-1,1).
    row = budget([3, 4], [-4, 4], [-2, 4], [-1, 1], [-3, 5], [True, True])
    assert row == pytest.approx({
        "n": 1, "n_pressure": 1, "mean_rotation": 3.5, "max_abs_rotation_error": 3.5,
        "mean_pressure": -6, "mean_learned": 9, "mean_cross": -2,
        "mean_delta_k": 4.5, "rms_pressure": 2, "rms_learned": np.sqrt(2),
        "compensation_fraction": 1, "max_abs_velocity_residual": 0,
        "max_abs_energy_residual": 0,
    })
    json.dumps(row, allow_nan=False)


def test_partial_vectors_excluded_and_zero_pressure_has_no_direction():
    wind = np.array([[[3, 4], [np.nan, 1]]], dtype=np.float32)
    rotated = np.array([[[-4, 3], [np.nan, 1]]], dtype=np.float32)
    result = rotated.copy()
    result[0, 0, 1] += 1
    row = budget(wind, rotated, rotated, np.zeros_like(wind), result,
                 [[[True, True], [False, True]]])
    assert row["n"] == 1
    assert row["n_pressure"] == 0
    assert row["compensation_fraction"] is None
    assert row["max_abs_rotation_error"] == 0
    assert row["max_abs_velocity_residual"] == 1
    assert row["max_abs_energy_residual"] == 3.5


def test_vector_rms_and_compensation_denominator():
    pressure = np.array([[3, 4], [0, 0], [-3, 4]])
    zero = np.zeros_like(pressure)
    learned = np.array([[-1, 0], [1, 0], [-1, 0]])
    row = budget(zero, zero, pressure, learned, pressure + learned, np.ones_like(zero, dtype=bool))
    assert row["n"] == 3
    assert row["n_pressure"] == 2
    assert row["rms_pressure"] == pytest.approx(np.sqrt(50 / 3))
    assert row["compensation_fraction"] == 0.5


def test_empty_and_invalid_support():
    x = np.array([[np.nan, 0]])
    row = budget(x, x, x, x, x, [[False, False]])
    assert row["n"] == row["n_pressure"] == 0
    assert all(value is None for key, value in row.items() if not key.startswith("n"))
    json.dumps(row, allow_nan=False)
    with pytest.raises(ValueError, match="finite"):
        budget(x, x, x, x, x, [[True, True]])
    with pytest.raises(ValueError, match="boolean"):
        budget(x, x, x, x, x, [[1, 1]])
    with pytest.raises(ValueError, match="shape"):
        budget(x, x, x, x, x, [True, True])
