import numpy as np
import pytest

from global_weather.pipeline.io import sha256
from scripts.dual72_annual import combine, hash_bytes, replay
from scripts.dual72_extend import remaining
from scripts.guard72_score import write_csv


def test_remaining_dates_and_no_double_count():
    assert [x.month for x in remaining()] == [2, 3, 5, 6, 8, 9, 11, 12]
    a = np.array([[0., 1.], [np.nan, np.nan]])
    b = a[::-1]
    combined, old, new = combine(a, b, np.full(2, 2022))
    assert np.isfinite(combined).all() and not (old & new).any()
    for second, year in [(a, 2022), (b, 2021)]:
        with pytest.raises(ValueError):
            combine(a, second, np.full(2, year))


def test_original_totals_and_common_mask_are_immutable(tmp_path):
    path = tmp_path/'gfs.csv'
    mask = np.array([True, False])
    row = dict(axis='total', label='all', model='gfs', n=1, events=1, issues=1,
               alerts=1, hits=1, false=0, misses=0, rmse_u=1., rmse_v=2.,
               bias_u=1., bias_v=2., mae_u=1., mae_v=2.)
    write_csv(path, [row])
    spec = dict(table=sha256(path), support=hash_bytes(mask.tobytes()).hexdigest())
    assert replay(path, spec, mask, [row]) == 0
    for changed, take in [(row, ~mask), (dict(row, hits=0), mask), (dict(row, bias_u=1.01), mask)]:
        with pytest.raises(ValueError):
            replay(path, spec, take, [changed])
