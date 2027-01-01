import numpy as np
import pytest

from scripts.flow72_inputs import compare_station, surface_history


def test_shared_station_values_must_stay_unchanged():
    x = np.arange(4)
    m = np.array([True, True, False, False])
    n = np.array([True, False, True, False])
    assert compare_station(x, m, (x, n)) == dict(overlap=1, added=1, removed=1, mismatched=0)
    with pytest.raises(ValueError):
        compare_station(x, m, (x+1, n))
    with pytest.raises(ValueError):
        compare_station(x, m, (x, ~m))


def test_shifted_station_window_rejected_before_opening(tmp_path):
    from global_weather.observations import utc
    window = dict(coverage={'20261010T06.npz': {'issue': '2026-10-10T05:00:00+00:00'}})
    with pytest.raises(ValueError, match='Date mismatch'):
        surface_history(tmp_path, window, utc('2026-10-10T06:00:00Z'))
