import numpy as np
import pytest

from scripts.recal72_audit import check_map, check_values, replay


def test_roundoff_cannot_flip_decisions():
    p = np.array([.5, .4])
    assert check_map(p, p.copy(), .5) == 0
    assert check_map(p, p + 1e-15, .5) > 0
    for bad in (p-1e-15, p+1e-5, p[:1], np.array([np.nan, .4])):
        with pytest.raises(ValueError):
            check_map(p, bad, .5)


def test_summary_comparison_rejects_count_and_nan():
    check_values({'hits': '0', 'far': ''}, dict(hits=0, far=None))
    for row in ({'hits': '1', 'far': ''}, {'hits': '0', 'far': 'nan'}):
        with pytest.raises(ValueError):
            check_values(row, dict(hits=0, far=None))


def test_independent_wind_and_calibration():
    a = np.array([30., 0.])
    z = np.zeros(2)
    x = dict(u=a, v=z, stable=np.array([.5, 0.]), seasonal=np.array([1., 0.]),
             stable_u=a, stable_v=z, new_u=a+1, new_v=z, flow_u=a, flow_v=z, lead=np.array([3, 6]))
    values, gates = replay(x, dict(stable=.5, seasonal=.5))
    assert values['stable']['brier'] == .125
    assert values['stable']['hits'] == 1
    assert values['new']['rmse_u'] == 1.
    assert gates['3'] == 'fail'
    assert gates['6'] == 'undefined'
