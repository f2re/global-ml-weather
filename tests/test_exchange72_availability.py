import numpy as np
import pytest

from scripts.exchange72_availability import coverage


def test_distinct_stations_same_hour_and_monthly_support():
    mask = np.zeros((12, 6, 6), bool)
    mask[:, :5, 0] = True
    mask[:2, 1:5, 2:4] = True
    mask[3, 2, 4] = True
    mask[:2, 3:5, 4] = True
    assert coverage(mask, 1) == dict(
        any_data=5, paired_uv=4, same_hour_uv_ps=2, eligible=1,
        excluded=dict(no_uv=1, no_pressure=1, different_hour=1, missing_wind_norm=1))
    with pytest.raises(ValueError):
        coverage(mask, 3)
