"""Synthetic calendar checks only. These tests make no weather skill claims."""
import numpy as np
import pytest

from scripts.wind_folds import folds


ISSUES = [
    '20230103T06_both',
    '20230701T12_both',
    '20231229T00_both',
    '20240101T12_both',
    '20240701T12_both',
]


def test_expanding_by_issue_in_original_row_order():
    issues = np.array(ISSUES)[[2, 3, 4, 0, 1, 3, 0, 2]]
    splits = list(folds(issues))
    assert [(label, train.tolist(), valid.tolist()) for label, train, valid in splits] == [
        ('2023H2', [3, 6], [0, 4, 7]),
        ('2024H1', [0, 3, 4, 6, 7], [1, 5]),
        ('2024H2', [0, 1, 3, 4, 5, 6, 7], [2]),
    ]
    for _, train, valid in splits:
        assert not set(issues[train]) & set(issues[valid])
        assert train.dtype == valid.dtype == np.intp


def test_purge_windows_crossing_boundary_then_admit_only_as_history():
    # Both rows of the straddling issue are withheld in the 2024H1 split.
    issues = np.array([ISSUES[0], '20230920T00_both', '20231230T00_both',
                       '20240105T00_both', '20240701T12_both', '20231230T00_both'])
    first, second, third = folds(issues)
    assert first[2].tolist() == [1]
    assert second[1].tolist() == [0, 1]
    assert second[2].tolist() == [3]
    assert third[1].tolist() == [0, 1, 2, 3, 5]


def test_no_validation_history_before_half_year():
    issues = np.array([ISSUES[0], '20230701T06_both', '20230801T00_both', *ISSUES[3:]])
    first, _, _ = folds(issues)
    assert first[2].tolist() == [2]


@pytest.mark.parametrize('stamp', [
    '20250201T00_both', '20220101T00_both', '20240230T00_both',
    '20240106T24_both', '20240401T00_cold', '20240701T12_both_extra',
])
def test_excludes_external_years_aliases_and_invalid_times(stamp):
    with pytest.raises(ValueError):
        list(folds(np.array([*ISSUES, stamp])))


@pytest.mark.parametrize('values', [[], ISSUES[:-1], [ISSUES], [1, 2], [*ISSUES, '20240704T23_both']])
def test_fail_closed_on_empty_incomplete_malformed_or_overlapping(values):
    with pytest.raises(ValueError):
        list(folds(np.array(values)))
