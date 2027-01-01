"""Small synthetic GRIB2 tests for paired thermodynamic verification."""
from datetime import datetime, timezone

import numpy as np
import pytest

from global_weather.pipeline.io import atomic_json, sha256
from scripts import season72_thermo as th

ISSUE = datetime(2026, 1, 11, tzinfo=timezone.utc)


def _archive(ec, root, name, *, omit=False, wrong_day=False):
    folder = root/name
    folder.mkdir()
    files = []
    for lead in th.gm.LEADS:
        path = folder/f'f{lead:03d}.grib2'
        url = th.ORIGIN + ISSUE.strftime('/gfs.%Y%m%d/%H/atmos/gfs.t%Hz.pgrb2.1p00') + f'.f{lead:03d}'
        if name == 'gfs':
            fields = [(p, 2, k, 1.) for p in th.gm.LEVELS_PA for k in (2, 3)]
            fields.append((None, 3, 0, 90000. if lead == 3 else 100000.))
        else:
            fields = [(p, 0, 0, 270. + lead) for p in th.gm.LEVELS_PA]
            fields.extend((p, 3, 5, 1000. + lead) for p in th.gm.LEVELS_PA)
            fields.extend((p, 1, 0, .005) for p in th.gm.LEVELS_PA if p >= 30000)
            if omit:
                fields.pop()
        with path.open('xb') as f:
            for pressure, category, number, value in fields:
                h = ec.codes_grib_new_from_samples('regular_ll_pl_grib2')
                try:
                    keys = dict(centre=7, subCentre=0, generatingProcessIdentifier=96,
                                productionStatusOfProcessedData=0, typeOfGeneratingProcess=2,
                                dataDate=20260112 if wrong_day else 20260111, dataTime=0,
                                forecastTime=lead, Ni=4, Nj=3, latitudeOfFirstGridPointInDegrees=90,
                                latitudeOfLastGridPointInDegrees=-90, longitudeOfFirstGridPointInDegrees=0,
                                longitudeOfLastGridPointInDegrees=270, iDirectionIncrementInDegrees=90,
                                jDirectionIncrementInDegrees=90, uvRelativeToGrid=0, discipline=0,
                                parameterCategory=category, parameterNumber=number,
                                typeOfFirstFixedSurface=100 if pressure else 1,
                                scaleFactorOfFirstFixedSurface=0, scaledValueOfFirstFixedSurface=pressure or 0)
                    for key, val in keys.items():
                        ec.codes_set(h, key, val)
                    ec.codes_set_values(h, np.full(12, value, dtype=float))
                    ec.codes_write(h, f)
                finally:
                    ec.codes_release(h)
        files.append(dict(path=path.name, etag='revision', last_modified='date', index_sha256='0'*64,
                          lead_hours=lead, sha256=sha256(path), url=url))
    manifest = folder/'manifest.json'
    atomic_json(manifest, dict(product='GFS', issue=ISSUE.isoformat(), files=files))
    return dict(path=manifest.name, sha256=sha256(manifest))


@pytest.fixture
def ec(monkeypatch):
    codes = pytest.importorskip('eccodes')
    monkeypatch.setattr(th, 'GRID', (4, 3))
    monkeypatch.setattr(th.gm, 'LEADS', (3, 6))
    monkeypatch.setattr(th.gm, 'LEVELS_PA', (25000, 50000, 100000))
    codes.codes_grib_multi_support_on()
    try:
        yield codes
    finally:
        codes.codes_grib_multi_support_off()


def test_pressure_support_time_and_geopotential(ec, tmp_path):
    coords = np.array([[0., 10, 95000, 3], [0., 0, 95000, 4.5], [0., 10, 95000, 6],
                       [0., 10, 25000, 3], [0., 10, 20000, 3], [0., 10, 50000, 2.9]])
    thermo, wind = (_archive(ec, tmp_path, name) for name in ('thermo', 'gfs'))
    out, coverage = th._cycle(ec, tmp_path, thermo, wind, ISSUE, coords)
    assert coverage['below_gfs_surface'] == 1
    assert np.isnan(out[[0, 4, 5]]).all()
    assert np.isnan(out[:, 2:4]).all()
    np.testing.assert_allclose(out[1:4, 0], [274.5, 276., 273.])
    np.testing.assert_allclose(out[1:4, 4]/th.G0, [1004.5, 1006., 1003.])
    assert np.isnan(out[3, 1])
    np.testing.assert_allclose(out[1:3, 1], .005, atol=1e-8)
    (tmp_path/'thermo/f006.grib2').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed archive'):
        th._cycle(ec, tmp_path, thermo, wind, ISSUE, coords)


@pytest.mark.parametrize('flag,reason', [('omit', 'Incomplete'), ('wrong_day', 'metadata')])
def test_require_entire_cohort_including_unused_leads(ec, tmp_path, flag, reason):
    thermo = _archive(ec, tmp_path, 'thermo', **{flag: True})
    wind = _archive(ec, tmp_path, 'gfs')
    with pytest.raises(ValueError, match=reason):
        th._cycle(ec, tmp_path, thermo, wind, ISSUE, np.empty((0, 4)))


def test_slices_from_different_generations_rejected(tmp_path):
    url = th.ORIGIN + '/gfs.20260111/00/atmos/gfs.t00z.pgrb2.1p00.f003'
    thermo = dict(url=url, etag='E1', index_sha256='abc', last_modified='yesterday')
    for changed in [dict(etag='E2'), dict(index_sha256='def'), dict(url='other'), dict(last_modified='today')]:
        with pytest.raises(ValueError, match='generations'):
            th._pair(tmp_path, thermo, tmp_path, {**thermo, **changed}, ISSUE, 3)


def test_exclude_early_rows_and_remap_sparse_observations():
    coords = np.array([[1., 0, 50000, 2.8], [1., 0, 50000, 3], [1., 0, 50000, 3.2],
                       [1., 0, 50000, 4]])
    truth = np.full((4, 5), np.nan)
    pos = (np.array([0, 1, 1, 2, 3, 3]), np.array([1, 2, 4, 2, 0, 1]))
    truth[pos] = [.001, 3., 49000., 4., 250., .002]
    points, obs, axes, rows, early = th._queries(coords, truth, pos, list(range(6)))
    assert early == 1 and rows == [2, 4, 5]
    assert np.isnan(obs[:, 2:4]).all()
    np.testing.assert_array_equal(points, coords[[1, 3]])
    np.testing.assert_array_equal(obs[axes], [49000., 250., .002])
    forecasts = {k: obs.copy() for k in (*th.MODELS, 'gfs')}
    forecasts['gfs'][1, 1] = np.nan
    scores = th.ProfileMetrics(th.PRESSURE)
    scores.add(points, obs, np.isfinite(obs), forecasts)
    result = th._metrics(scores)['total']
    assert result['temperature']['n'] == result['height']['n'] == 1
    assert result['specific_humidity']['n'] == result['density']['n'] == 0
    assert 'u' not in result and 'v' not in result
