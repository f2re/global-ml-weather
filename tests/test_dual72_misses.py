import numpy as np
import pytest

from scripts.dual72_misses import describe


def test_low_level_misses_exclude_existing_alerts_and_700hpa_boundary():
    x = dict(pa=np.array([70000., 85000., 95000., 99000.]), u=np.array([28., 28., 30., 20.]),
             v=np.zeros(4), truth=np.array([[32., 0.], [40., 0.], [31., 0.], [16., 0.]]),
             base=np.array([False, False, True, False]), event=np.array([True, True, True, False]),
             issue=np.arange(4), expanded=np.array([.8, .6, .9, .7]))
    out = describe(x, .6)
    assert out['low']['n'] == 3 and out['missed']['n'] == out['missed']['within_2ms_of_alert'] == 1
    assert out['missed']['mean_speed_error_ms'] == -12.
    assert out['events_above_boundary'] == 0 and out['incorrect_additions']['n'] == 1
    assert describe(x, .7)['incorrect_additions'] is None
    with pytest.raises(ValueError):
        describe(dict(x, event=x['base']), .6)
