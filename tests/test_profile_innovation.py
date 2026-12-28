from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from global_weather.grid import build_grid
from global_weather.profile_innovation import latest_inputs, readout, transport
from global_weather.vertical import PRESSURE_HPA


def test_transport_and_zero_anomaly_retain_unsupported_values():
    origin = np.array([1., 0., 0.])
    dest = np.array([[0., 1., 0.]])
    np.testing.assert_allclose(transport(dest[0], origin, dest), [-origin])
    grid = build_grid(0)
    p = np.array(PRESSURE_HPA)*100.
    when = datetime(2026, 1, 1, tzinfo=timezone.utc)
    x = np.zeros((grid.n_cells, len(p), 5), dtype=np.float32)
    x[..., 0] = 271.
    x[:, -1] = np.nan
    model = SimpleNamespace(grid=grid, climatology=SimpleNamespace(sample=lambda t: (x, np.isfinite(x))))
    raw = np.zeros((2, *x.shape[:2], 6), dtype=np.float32)
    raw[..., 0] = 260.
    y, counts = readout(model, when, p, [], raw)
    assert counts == [0]*5 and (y[:, :, -1, 0] == 260).all() and (y[:, :, 0, 0] == 271).all()
    obs = dict(observed_at=when.isoformat(), available_at=when.isoformat(), observation_id='a',
               latitude=0., longitude=0., pressure_pa=100000., variable='temperature', value=273., units='K')
    with pytest.raises(ValueError):
        latest_inputs([obs, obs], when)
    with pytest.raises(ValueError):
        latest_inputs([dict(obs, available_at=(when+timedelta(seconds=1)).isoformat())], when)
    from global_weather.grid import latlon
    lat, lon = latlon(grid.xyz)[0]
    obs.update(latitude=float(lat), longitude=float(lon))
    y, counts = readout(model, when, p, [obs], raw)
    assert counts == [1, 0, 0, 0, 0]
    assert y[0, 0, 0, 0] == pytest.approx(272.6)
    assert 271 < y[1, 0, 0, 0] < y[0, 0, 0, 0]
    assert (y[:, 1:, 0, 0] == 271).all()
    winds = [dict(obs, variable='u', value=10., units='m s-1', pressure_pa=level, observation_id=str(level))
             for level in (100000., 97500.)]
    y, counts = readout(model, when, p, winds, raw)
    assert counts == [0, 0, 2, 0, 0]
    assert y[0, 0, 0, 2] == pytest.approx(8.)
    assert np.max(abs(y[..., 3])) < 1e-5


def test_pooled_rmse_is_pair_weighted_without_duplicate_cold():
    from scripts.energy_score import pool
    cases = {i: dict(arm='both' if i else 'cold', matched=dict(u=dict(
        full=dict(n=i+1, rmse=dict(noaa=i if i else 100))))) for i in range(5)}
    result = pool(cases, 'matched')['u']
    assert result['n'] == 14
    assert result['rmse']['noaa'] == pytest.approx(np.sqrt(130/14))


def test_extreme_winds_need_one_component_of_each_kind():
    from scripts.energy_extremes import pairs, skill
    u = dict(profile_id='A', observed_at='2026-02-12T12:00:00Z', variable='u',
             latitude=47., longitude=-1., pressure_pa=20000.)
    v = dict(u, variable='v')
    assert pairs([u, v, v]) == []
    assert pairs([u, dict(v, profile_id='B')]) == []
    assert pairs([v, u]) == [u, v]
    d = skill(dict(observed=np.array([[18.,24.], [1.,2.]]), model=np.array([[12.,16.], [30.,0.]])))
    assert d['observed'] == 1 and d['model']['bias'] == -10.
    assert d['model']['misses'] == d['model']['false'] == 1


def test_noaa_claim_requires_all_channels_and_upper_pairs():
    from scripts.energy_report import TARGETS, beats_noaa
    item = dict(n=1, rmse=dict(energy=1., noaa=2.))
    case = dict(matched=dict.fromkeys(TARGETS, item), upper=dict.fromkeys(('u', 'v'), item))
    assert beats_noaa(case, 'energy')
    assert not beats_noaa(case, "energy", required_issues=4)
    case['upper']['v'] = dict(item, n=0)
    assert not beats_noaa(case, 'energy')
    del case['upper']['v']
    assert not beats_noaa(case, 'energy')
    case['upper']['v'] = dict(n=1, rmse=dict(energy=2., noaa=2.))
    assert not beats_noaa(case, 'energy')


def test_interface_is_hydrostatic_and_independent_of_upper_phi():
    import torch
    from global_weather.profile_physics import RD
    from scripts.energy_interface import balance
    p = torch.tensor([100000., 10000., 1000., 500., 100.], dtype=torch.double)
    x = torch.zeros((2, 5, 6), dtype=torch.double)
    x[..., 0] = 250.
    x[..., 4] = RD*250*torch.log(p[0]/p)
    mask = torch.ones((2, 5), dtype=torch.bool)
    std = torch.ones((5, 5), dtype=torch.double)
    noisy = x.clone()
    noisy[:, 3:, 4] += 1e5
    torch.testing.assert_close(balance(noisy, mask, p, std), x)
    with pytest.raises(ValueError):
        balance(x, mask, p+1, std)
