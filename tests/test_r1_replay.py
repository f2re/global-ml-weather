"""Regression checks for direct-10 archival replay, using synthetic arrays only."""
import numpy as np
import pytest

from scripts.r1_determinism import diff_per_var
from scripts.r1_replay import TOL, compare_field


def test_byte_mask_selects_cells_instead_of_gathering_rows_zero_and_one():
    x = np.zeros((3, 2), np.float32)
    x[0, 1] = np.nan
    y = x.copy()
    y[2, 1] = 1
    row = compare_field(x, np.isfinite(x), y, np.isfinite(y).astype(np.int8),
                        "u", "both", 3, True)
    assert row["n_compared"] == 5
    assert row["max_abs_diff"] == 1
    assert row["mean_abs_diff"] == pytest.approx(0.2)
    assert row["n_above_tol"] == 1
    assert row["first_cell"] == row["max_cell"] == 2
    assert row["first_level"] == row["max_level"] == 1
    assert not row["pass_d5"] and not row["pass"]


def test_lost_support_fails_even_if_all_common_values_match():
    x = np.zeros((2, 2), np.float32)
    y = x.copy()
    y[0, 1] = np.nan
    row = compare_field(x, np.isfinite(x), y, np.isfinite(y), "v", "both", 3, False)
    assert row["mask_mismatch"] == 1 and row["n_compared"] == 3
    assert not row["pass"] and not row["pass_d5"] and not row["bitwise"]


@pytest.mark.parametrize(("value", "mask"), [(1, 2), (1, 0), (np.nan, 1), (np.nan, 0), (np.inf, 0)])
def test_rejects_invalid_or_empty_support(value, mask):
    x = np.full((1, 2), value, np.float32)
    m = np.full_like(x, mask, dtype=np.int8)
    with pytest.raises(ValueError):
        compare_field(x, m, x, m, "u", "both", 3, True)


def test_strict_and_d5_are_separate_decisions():
    x = np.zeros((1, 1), np.float32)
    m = np.isfinite(x)
    y = np.full_like(x, TOL["u"])
    row = compare_field(x, m, y, m, "u", "cold", 3, True)
    assert not row["pass"] and row["pass_d5"]
    assert not compare_field(x, m, y, m, "u", "cold", 0, True)["pass_d5"]
    assert not compare_field(x, m, -x, m, "u", "cold", 0, True)["bitwise"]


def test_probe_cannot_hide_missing_values_or_truncated_arrays():
    raw = np.zeros((2, 1, 37, 6), np.float32)
    raw[..., 5] = np.nan
    assert diff_per_var(raw, raw)["lead3"]["v"] == 0
    with pytest.raises(ValueError):
        diff_per_var(raw, raw[:1])
    raw[1, 0, 0, 3] = np.nan
    with pytest.raises(ValueError, match="Nonfinite v"):
        diff_per_var(raw, raw)
