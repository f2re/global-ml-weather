from copy import deepcopy

import numpy as np
import pytest

from scripts import grid72_fresh as fresh


def test_six_cycles_exclude_earlier_weather_and_qc_context():
    dates, gaps = fresh.schedule(fresh.read_json(fresh.PLAN))
    assert len(dates) == 6 and all(t.hour == 12 for t in dates)
    assert min(min(row.values()) for row in gaps.values()) == 114
    assert all(b-a == 120*fresh.HOUR for a, b in zip(dates, dates[1:]))


@pytest.mark.parametrize('i, date', [
    (0, '2026-11-27T06:00:00Z'),  # exactly 108 hours after HIGH72
    (1, '2026-12-02T00:00:00Z'),  # exactly 108 hours after the first issue
    (5, '2026-12-23T12:00:00Z'),  # substitution on a non-overlapping day
])
def test_no_replacement_or_overlap(i, date):
    cfg = fresh.read_json(fresh.PLAN)
    cfg['issues'][i] = date
    with pytest.raises(ValueError, match='calendar'):
        fresh.schedule(cfg)


def test_reject_changed_grid_plan():
    cfg = fresh.read_json(fresh.PLAN)
    cfg['grid_plan'] = 'f'*64
    with pytest.raises(ValueError, match='Changed input'):
        fresh.schedule(cfg)


def test_annual_refresh_and_qc_are_bound():
    surface = fresh.flow72_surface
    refresh = dict(sources={'a': {'sha256': 'a'*64}}, receipt_sha256={'a': 'b'*64})
    index = dict(sources={'a': 'a'*64}, receipt_sha256=refresh['receipt_sha256'],
                 pressure_qc=surface.pressure.POLICY, station_qc=surface.other.POLICY,
                 qc_warmup_hours=24, assumed_latency_minutes=60, historical_receipts=False,
                 variables=fresh.native.NATIVE_VARIABLES, units=fresh.native.UNITS, parent=surface.MANIFEST)
    fresh.check_surface(index, refresh)
    for field in ('pressure_qc', 'station_qc', 'sources', 'receipt_sha256', 'assumed_latency_minutes'):
        bad = deepcopy(index)
        bad[field] = {}
        with pytest.raises(ValueError, match='GHCNh'):
            fresh.check_surface(bad, refresh)


def test_wind_requires_same_hour_station_pressure_and_norm():
    mask = np.zeros((12, 2, 6), dtype=bool)
    values = np.zeros(mask.shape)
    values[..., 4] = 95000
    mask[0, :, 2:4] = True
    mask[0, 0, 4] = True
    mask[1, 1, 4] = True
    case = dict(updates=dict(stations=1), station_values=6)
    stats = fresh.check_wind(values, mask, case)
    assert stats['eligible'] == stats['excluded']['different_hour'] == 1
    with pytest.raises(ValueError, match='support'):
        fresh.check_wind(values, mask, dict(case, updates=dict(stations=2)))
    with pytest.raises(ValueError, match='Missing station wind'):
        fresh.check_wind(values, mask, dict(case, updates=dict(stations=0)))
    values[0, 0, 4] = 0
    with pytest.raises(ValueError, match='pressure'):
        fresh.check_wind(values, mask, case)
