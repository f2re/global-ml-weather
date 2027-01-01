import json

import numpy as np
import pytest

from global_weather.joint_forecast_physics import G0
from global_weather.profile_physics import EPSILON, RD, saturation_pressure_water
from global_weather.vertical import PRESSURE_HPA
from scripts.meteo_profile_metrics import ProfileMetrics

LEVELS = np.array(PRESSURE_HPA)*100
ROW = np.array([[280., .002, 3., 4., 25000*G0]])
SITE = np.array([[45., 10., 85000., 3.]])


def test_common_support_is_per_variable_and_height_is_only_measured():
    metrics = ProfileMetrics(LEVELS)
    missing = ROW.copy()
    missing[0, [1, 3, 4]] = np.nan
    other = ROW.copy()
    other[0, 2] += 3
    metrics.add(SITE, missing, np.isfinite(missing), {'x': other, 'y': ROW})
    metrics.add(SITE, ROW, np.isfinite(ROW), {'y': missing, 'x': ROW})
    summary = metrics.summary()
    json.dumps(summary, allow_nan=False)
    u = summary['total']['u']
    assert u['observed'] == u['n'] == 2
    assert u['mae'] == u['bias'] == {'x': 1.5, 'y': 0}
    assert u['rmse']['x'] == pytest.approx(3/np.sqrt(2))
    v = summary['total']['v']
    assert v['observed'] == 1 and v['n'] == 0
    assert v['available'] == {'x': 1, 'y': 0}
    assert v['rmse'] == {'x': None, 'y': None}
    assert summary['total']['density']['n'] == summary['total']['wind_speed']['n'] == 0
    assert summary['by_height_m']['unknown']['u']['n'] == 1
    assert summary['by_height_m']['25000']['u']['n'] == 1
    assert summary['by_height_m']['gt25']['u']['n'] == 0
    assert summary['omega']['status'] == 'no_observation'


def test_actual_pressure_not_replaced_by_nearest_layer():
    metrics = ProfileMetrics(LEVELS)
    coords = np.tile(SITE, (5, 1))
    coords[:, 2] = [85000., 85001., 100., 99., 100001.]
    coords[:, 3] = [.1, 3., 3.01, 72., 72.]
    targets = np.tile(ROW, (5, 1))
    targets[2, 4] += G0
    forecasts = targets.copy()
    forecasts[:, 4] = 0.
    metrics.add(coords, targets, np.isfinite(targets), {'x': forecasts})
    s = metrics.summary()
    assert len(s['exact_hpa']) == len(s['nearest_hpa']) == 37
    assert s['outside_pressure_rows'] == 2
    assert s['total']['temperature']['n'] == 3
    assert s['exact_hpa']['850']['u']['n'] == 1
    assert s['nearest_hpa']['850']['u']['n'] == 2
    assert s['exact_hpa']['1']['u']['n'] == 1
    assert len(s['by_lead']) == 24
    assert s['by_lead']['3']['u']['n'] == 2
    assert s['by_lead']['6']['u']['n'] == 1
    assert s['by_height_m']['gt25']['height']['bias']['x'] == pytest.approx(-25001.)


def test_density_and_murphy_koop_are_diagnostics_without_clipping():
    metrics = ProfileMetrics(LEVELS)
    p = SITE[0, 2]
    obs = ROW.copy()
    e = 1.1*saturation_pressure_water(obs[0, 0])
    obs[0, 1] = EPSILON*e/(p-(1-EPSILON)*e)
    dry = obs.copy()
    dry[0, 1] = 0.
    metrics.add(SITE, obs, np.isfinite(obs), {'dry': dry})
    s = metrics.summary()['total']
    assert s['rh_water']['bias']['dry'] == pytest.approx(-110.)
    tv = obs[0, 0]*(1+(1/EPSILON-1)*obs[0, 1])
    assert s['density']['bias']['dry'] == pytest.approx(p/RD*(1/obs[0, 0]-1/tv))


def test_calm_and_shortest_arc_meteorological_direction():
    metrics = ProfileMetrics(LEVELS)
    obs = np.tile(ROW, (2, 1))
    obs[0, 2:4] = [np.sin(np.deg2rad(1)), -np.cos(np.deg2rad(1))]
    obs[1, 2:4] = 0.
    pred = obs.copy()
    pred[:, 2] *= -1
    metrics.add(np.tile(SITE, (2, 1)), obs, np.isfinite(obs), {'x': pred})
    s = metrics.summary()['total']
    assert s['wind_speed']['n'] == 2
    assert s['wind_direction']['n'] == 1
    assert s['wind_direction']['bias']['x'] == pytest.approx(2.)


def test_no_changing_controls_or_bad_units():
    with pytest.raises(ValueError):
        ProfileMetrics(PRESSURE_HPA)
    metrics = ProfileMetrics(LEVELS)
    metrics.add(SITE, ROW, np.isfinite(ROW), {'x': ROW})
    with pytest.raises(ValueError):
        metrics.add(SITE, ROW, np.isfinite(ROW), {'y': ROW})
    with pytest.raises(ValueError):
        metrics.add(SITE, ROW, np.ones_like(ROW), {'x': ROW})
    for lead in (0., 72.01, np.nan):
        bad = SITE.copy()
        bad[0, 3] = lead
        with pytest.raises(ValueError):
            metrics.add(bad, ROW, np.isfinite(ROW), {'x': ROW})
    for col, value in [(0, 0.), (1, 1.), (2, np.inf)]:
        bad = ROW.copy()
        bad[0, col] = value
        with pytest.raises(ValueError):
            metrics.add(SITE, ROW, np.isfinite(ROW), {'x': bad})


def test_wind_events_use_common_support_exact_threshold_and_undefined_rates():
    metrics = ProfileMetrics(LEVELS)
    obs = np.tile(ROW, (4, 1))
    obs[:, 2:4] = [[18., 24.], [30., 0.], [0., 29.], [31., 0.]]
    pred = obs.copy()
    pred[1:, 2:4] = [[0., 10.], [0., 30.], [np.nan, 0.]]
    quiet = obs.copy()
    quiet[:, 2:4] = 0.
    for _ in range(2):
        metrics.add(np.tile(SITE, (4, 1)), obs, np.isfinite(obs), {'z': pred, 'a': quiet})
    s = metrics.summary()
    r = s['by_lead']['3']['wind_speed']
    assert r['n'] == 6 and r['events_30ms']['observed'] == 4
    methods = r['events_30ms']['methods']
    assert methods['z'] == dict(hits=2, false=2, alerts=4, misses=2, pod=.5, far=.5)
    assert methods['a'] == dict(hits=0, false=0, alerts=0, misses=4, pod=0., far=None)
    assert s['by_lead']['72']['wind_speed']['events_30ms']['methods']['z']['pod'] is None
    json.dumps(s, allow_nan=False)
