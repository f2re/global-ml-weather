"""Causal GHCNh history, including October beyond the original replay axis."""
from datetime import timedelta

import numpy as np
import pytest

from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from scripts import flow72_surface as surface


T = surface.utc('2026-10-10T06:00:00Z')
STATION = dict(id='USW00000001', latitude=10., longitude=20.)


def record(age, value=280., variable='t2m', delay=1):
    observed = T-timedelta(hours=age)
    return dict(observation_id=f"GHCNh/{STATION['id']}/{observed.isoformat()}/{variable}",
                variable=variable, value=value, provider='NOAA_GHCNh', valid=True, revision=0,
                latitude=10., longitude=20., units='K' if variable == 't2m' else 'Pa',
                observed_at=observed.isoformat(), available_at=(observed+timedelta(hours=delay)).isoformat(),
                provider_qc={'native': {'Source_Code': '412', 'Quality_Code': ''}})


def test_causal_hours_and_duplicates():
    rows = [record(12), record(11.9, 270.), record(11), record(1), record(1),
            record(1.5, 290.), record(.5), record(-1), record(3, delay=4)]
    x, m, counts, _ = surface.history(STATION, rows, T)
    assert x.shape == m.shape == (12, 6) and m.sum() == 2
    assert x[0, 0] == 275. and x[10, 0] == 285. and not m[-1].any()
    assert not x[~m].any() and counts['duplicate'] == 1
    with pytest.raises(ValueError, match='Conflicting'):
        surface.history(STATION, [record(1), record(1, 290.)], T)


def test_pressure_warmup_and_isolated_quarantine():
    ps = 'surface_pressure'
    spike = record(11, 105000., ps)
    x, m, _, quarantine = surface.history(
        STATION, [record(13, 100000., ps), spike, record(11), record(10, 100000., ps)], T)
    assert quarantine[0]['record'] == spike and 'pressure_jump' in quarantine[0]['reasons']
    assert m.sum() == 2 and m[0, 0] and not m[0, 4] and x[1, 4] == 100000.
    with pytest.raises(ValueError, match='geometry'):
        surface.history(STATION, [dict(record(3), latitude=30.)], T)


def test_real_reader_missing_station_and_hash(tmp_path, monkeypatch):
    raw = tmp_path/'GHCNh_USW00000001_2026.psv'
    raw.write_text('STATION|DATE|LATITUDE|LONGITUDE|ELEVATION|temperature\n'
                   'USW00000001|2026-10-10T05:00:00|10|20|10|5\n'
                   'USW00000001|2026-10-10T05:15:00|10|20|10|9\n')
    atomic_json(raw.with_suffix('.psv.receipt.json'),
                dict(sha256=sha256(raw), acquired_at='2026-11-05T00:00:00Z'))
    manifest = tmp_path/'surface/dataset.json'
    stations = [dict(STATION, id=f'USW{i:08d}') for i in range(241)]
    atomic_json(manifest, dict(stations=stations, variables=surface.native.NATIVE_VARIABLES,
                               units=surface.native.UNITS, pressure_qc=dict(policy=surface.pressure.POLICY),
                               station_qc=dict(policy=surface.other.POLICY),
                               sources=[dict(path=str(raw), sha256=sha256(raw), role='observations')]))
    monkeypatch.setattr(surface, 'MANIFEST', sha256(manifest))
    out = tmp_path/'out'
    surface.build(tmp_path, out, [T])
    key = '20261010T06.npz'
    assert read_json(out/'index.json')['files'][key] == sha256(out/key)
    data = read_arrays(out/key)
    assert data['values'].shape == (12, 241, 6) and data['mask'].sum() == 1
    assert np.isclose(data['values'][10, 1, 0], 278.15)
    with pytest.raises(FileExistsError):
        surface.build(tmp_path, out, [T])
    raw.write_text('changed')
    with pytest.raises(ValueError, match='source'):
        surface.build(tmp_path, tmp_path/'retry', [T])
