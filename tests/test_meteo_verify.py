import pytest
import numpy as np

from global_weather.observations import utc
from scripts.meteo_verify import collocate


def test_collocate_requires_one_scalar_per_launch_time_and_pressure():
    t = utc('2026-01-05T00:00:00Z')
    row = dict(profile_id='A', observed_at='2026-01-05T03:30:00Z',
               latitude=10., longitude=20., pressure_pa=50000., variable='u', value=5.)
    rows = [row, row, dict(row, variable='v'), dict(row, profile_id='B')]
    coords, obs, _, unique = collocate(rows, t)
    assert len(unique) == 2
    assert (coords[:, 3] == 3.5).all()
    assert np.isnan(obs[:,2:4]).sum() == 2
    assert not np.isfinite(obs[:,2:4]).all(1).any()
    with pytest.raises(ValueError):
        collocate([dict(row, observed_at=t.isoformat())], t)


def test_level_lead_reports_only_exact_pairs():
    from scripts.meteo_wind_check import add_levels
    x = np.array([[10.,20.,100000.,72.],[10.,20.,99999.,72.],[0.,0.,100000.,70.]])
    y = np.ones((3,5))
    a = y+1
    a[2,0] = np.nan
    table = np.zeros((24,37,5,4))
    add_levels(table,x,y,dict(both=a,tail=y+2))
    assert table[-1,0,0].tolist() == [2,1,1,4]
    assert table[-1,0,1].tolist() == [2,2,2,8]
    assert not table[:-1].any()
