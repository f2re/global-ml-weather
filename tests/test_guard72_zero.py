"""Synthetic controls for the 22-issue zero-exchange replay."""
import numpy as np
import pytest
import torch

from global_weather.grid import build_grid, latlon
from global_weather.observations import utc
from global_weather.stable_exchange import StableCore, evolve
from scripts.guard72_zero import check_energy, collocate, disable, forecast, scores, summarize
from scripts.recal72_pairs import wind
from test_exchange72_train import fixture


@torch.no_grad()
def test_disable_only_changes_cap_and_preserves_all_wind_masks():
    grid, shared, _, x, _ = fixture()
    stable = StableCore(grid, shared, .04).eval()
    off = disable(stable)
    assert stable.fraction == .04 and off.fraction == 0
    for name, tensor in stable.state_dict().items():
        torch.testing.assert_close(tensor, off.state_dict()[name], rtol=0, atol=0)
    raw, _ = evolve(stable, x)
    uv = raw[..., 2:4].copy()
    uv[6, 1, 2] = np.nan
    actual, _ = forecast(stable, x, uv, closed=False)
    np.testing.assert_array_equal(actual, uv)
    values, energy = forecast(off, x, uv, closed=True)
    assert not values.flags.writeable and energy['checked_steps'] == 24
    assert not np.any(energy['exchange']['dissipation_j'])
    assert np.array_equal(np.isnan(values), np.isnan(uv))
    np.testing.assert_array_equal(values[0], uv[0])
    state, delta, pre = off.advance(x['state'], x['delta'], x)
    assert torch.equal(pre, delta[..., 2:4])
    energy['exchange']['work_j'][22] = 1.e-14
    with pytest.raises(ValueError, match='Nonzero'):
        check_energy(energy, closed=True)
    uv[-1, 2, 1, 0] += 1.
    with pytest.raises(ValueError, match='replay'):
        forecast(stable, x, uv, closed=False)
    uv[0, 2, 1, 0] += 1.
    with pytest.raises(ValueError, match='initial'):
        forecast(off, x, uv, closed=True)


def test_exact_stable_sampling_and_no_model_specific_deletion():
    t = utc('2026-05-22T12:00:00Z')
    grid = build_grid(1)
    centres = latlon(grid.xyz)
    base = np.zeros((25, grid.n_cells, 37, 6), dtype=np.float32)
    base[..., 2:4] = [8., -5.]
    uv = base[..., 2:4].copy()
    uv[..., 1] += np.arange(25)[:, None, None]
    coords = np.array([[*centres[2], 50000., 3.], [*centres[4], 25500., 4.5]])
    stable, _ = wind(grid, t, base, base, coords, np.array([[8., -5.], [8., -5.]]))
    sealed = dict(stable_u=stable[:, 0], stable_v=stable[:, 1], u=stable[:, 0], v=stable[:, 1],
                  pressure=coords[:, 2]/100., lead=np.array([3, 6]), lat=coords[:, 0])
    z = np.array([1000., np.nan])
    args = (grid, t, dict(off=uv, zero=uv.copy()), base, coords, z)
    result = collocate(*args, sealed)
    np.testing.assert_allclose(result['off'], [[8., -4.], [8., -3.5]], atol=2.e-6)
    assert len(result['off']) == 2
    with pytest.raises(ValueError, match='replay'):
        collocate(*args, dict(sealed, stable_v=stable[:, 1]+1.e-6))
    uv[1, 1, 1, 1] = np.nan
    with pytest.raises(ValueError, match='mask'):
        collocate(*args, sealed)


def test_conditions_pooled_errors_measured_heights_and_missing_gfs():
    obs = np.array([[30., 0.], [0., 0.], [0., 35.]])
    forecast_uv = np.array([[30., 0.], [0., 31.], [0., 32.]])
    data = dict(lead=np.array([3, 3, 72]), obs=obs, stable=obs, off=forecast_uv, zero=obs,
                flow=obs, persistence=obs, noaa=obs, season=np.array(['DJF']*3),
                lat=np.zeros(3), pressure=np.array([100., 70., 30.]), z=np.array([25000., np.nan, 25001.]))
    samples = {(c, 'key'): dict(data, gfs=obs) for c in ('exchange', 'high')}
    samples['late', 'key'] = data
    rows = {(r['cohort'], r['slice'], r['lead']): r for r in summarize(samples)}
    all_rows = rows['all', 'all', 'all']
    assert all_rows['n'] == 9 and all_rows['missing_z'] == 3 and all_rows['events'] == 6
    assert 'gfs' not in all_rows and 'gfs' in rows['exchange', 'all', 'all']
    assert all_rows['off']['far'] == pytest.approx(1/3) and all_rows['off']['pod'] == 1.
    assert all_rows['off']['rmse_v'] == pytest.approx(np.sqrt((31**2+9)/3))
    upper = rows['all', 'above_25km', 'all']
    assert upper['n'] == 3 and upper['off']['rmse_v'] == 3.
    empty = rows['all', 'above_25km', 3]
    assert empty['n'] == 0 and all(empty['off'][k] is None for k in ('rmse_u', 'far', 'pod'))
    forecast_uv[1] = np.nan
    with pytest.raises(ValueError, match='support'):
        scores(data, np.ones(3, bool))
