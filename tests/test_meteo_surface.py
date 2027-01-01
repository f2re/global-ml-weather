"""Station validation support, circular errors and held-out checkpoint selection."""
import numpy as np
import pytest
import torch

from global_weather.profile_physics import saturation_pressure_water
from scripts import meteo_surface as surface
from scripts import station_long as station
from test_station_long import fixture


def test_diagnostics_independent_masks_and_calm():
    x = np.array([[273.15, 273.15, -3., -4., 101325., np.nan],
                  [295., 280., 0., .2, np.nan, 99000.],
                  [280., np.nan, np.nan, 2., 99000., 99000.]])
    d = surface.fields(x)
    assert set(d) == set(surface.FIELDS)
    assert d['relative_humidity_water'][0] == pytest.approx(100)
    assert d['wind_speed'][0] == 5
    assert d[surface.DIRECTION][0] == pytest.approx(36.86989765)
    assert np.isnan(d[surface.DIRECTION][1:]).all()
    assert 1.27 < d['air_density'][0] < 1.30
    assert 3.7 < d['specific_humidity'][0] < 3.9
    assert np.isnan(d['air_density'][1:]).all()
    assert np.isfinite(d['relative_humidity_water'][1])
    assert np.isnan(d['relative_humidity_water'][2])
    assert surface.vapour(np.array([280.]))[0] == pytest.approx(saturation_pressure_water(280.))


def test_direction_wrap_and_paired_blocks():
    obs = np.array([[359., 0.], [355., 0.]])
    common = np.array([[True, False], [True, False]])
    result = surface.compare(dict(obs=obs, paired=np.array([[1., 102.], [357., 230.]]), long=obs),
                             common, surface.DIRECTION)
    assert result['paired'] == dict(rmse=2., bias=2., mae=2.)
    assert result['paired_minus_long_rmse_interval'] == [2., 2.]
    assert result['issues'] == result['n'] == 2


def test_persistence_is_a_separate_support():
    x = np.full((2, 6), [270., 264., 1., 2., 90000., 99000.])
    b = {k: surface.fields(x) for k in ('obs', 'long', 'paired', 'climate', 'persistence')}
    b['persistence']['station_temperature'][1] = np.nan
    b['climate']['station_dew_point'][:] = np.nan
    result = surface.score(b)
    assert result['station_temperature']['n'] == 2
    assert result['station_temperature']['persistence_mask']['n'] == 1
    assert result['station_dew_point']['n'] == 0
    assert 'paired' not in result['station_dew_point']


def test_extra_loss_uses_complete_pairs_and_keeps_native_loss():
    net, item = fixture()
    batch = station.batch(net, item)
    assert surface.paired_error(net, batch) > station.error(net, batch)
    item[1]['mask'][..., [0, 3]] = False
    item[1]['y'][..., [0, 3]] = float('nan')
    batch = station.batch(net, item)
    torch.testing.assert_close(surface.paired_error(net, batch), station.error(net, batch))
    surface.paired_error(net, batch).backward()
    assert torch.isfinite(net.surface[-1].weight.grad).all()


def test_paired_loss_never_selects_on_training_objective(tmp_path, monkeypatch):
    net, item = fixture()
    reference = station.validate(net, [station.batch(net, item)])
    monkeypatch.setattr(station, 'EPOCHS', 1)
    digest = station.fit(net, dict(train=[item], validation=[item]), tmp_path,
                         train_error=surface.paired_error)
    record = station.pinned(tmp_path/'selected.json', digest)
    assert record['identity']['train_error'] == 'paired_error'
    history = station.pinned(tmp_path/'history.json', record['history'])
    assert history[0]['validation'] == reference
    assert record['selected'] == min(history, key=lambda x: x['validation'])
    assert record['targets_read_test'] is False
