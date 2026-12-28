import numpy as np

from scripts.recount_wind_factors import cells


def test_boundary_exact_wind_speed_is_not_an_event_but_cutoff_is_an_alarm():
    uv = np.array([[3, 4], [4, 3], [0, 6], [6, 0], [7, 7]])
    prob = np.array([0., .5, 0., .5, 1.])
    ok = np.array([1, 1, 1, 1, 0], bool)
    assert cells(uv, ok, np.full(5, 5.), prob, .5).tolist()==[1, 1, 1, 1]
