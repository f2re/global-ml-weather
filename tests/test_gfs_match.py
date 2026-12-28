"""Synthetic offline fixtures for exact-cycle GFS matching."""
from datetime import datetime, timezone

import numpy as np
import pytest

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import gfs_match as gm

ISSUE = datetime(2026, 1, 5, tzinfo=timezone.utc)


def test_require_complete_unique_leads():
    spec = dict(product='GFS', issue=ISSUE.isoformat(), files=[dict(lead_hours=h) for h in gm.LEADS])
    assert set(gm._inventory(spec, ISSUE)) == set(range(3, 73, 3))
    spec['files'][-1]['lead_hours'] = 3
    with pytest.raises(ValueError, match='duplicate'):
        gm._inventory(spec, ISSUE)
    spec['files'].pop()
    with pytest.raises(ValueError, match='Incomplete'):
        gm._inventory(spec, ISSUE)


def _archive(root, monkeypatch, *, missing_level=False, wrong_surface=False):
    ec = pytest.importorskip('eccodes')
    monkeypatch.setattr(gm, 'LEADS', (3, 6))
    monkeypatch.setattr(gm, 'LEVELS_PA', (25000, 50000, 100000))
    monkeypatch.setattr(gm, 'calendar', lambda: [ISSUE])
    key = gm.stamp(ISSUE, 'both')
    cycle = root/'gfs'/key
    cycle.mkdir(parents=True)
    items = []
    for lead in gm.LEADS:
        path = cycle/f'f{lead:03d}.grib2'
        with path.open('wb') as stream:
            fields = [(p, c) for p in gm.LEVELS_PA if p != 50000 or not missing_level for c in (2, 3)]
            for level, number in [*fields, (None, 0)]:
                handle = ec.codes_grib_new_from_samples('regular_ll_pl_grib2')
                try:
                    values = dict(centre=7, subCentre=0, generatingProcessIdentifier=96,
                                  productionStatusOfProcessedData=0, typeOfGeneratingProcess=2,
                                  dataDate=20260105, dataTime=0, forecastTime=lead, Ni=4, Nj=3,
                                  latitudeOfFirstGridPointInDegrees=90, latitudeOfLastGridPointInDegrees=-90,
                                  longitudeOfFirstGridPointInDegrees=0, longitudeOfLastGridPointInDegrees=270,
                                  iDirectionIncrementInDegrees=90, jDirectionIncrementInDegrees=90,
                                  parameterCategory=2 if level else 3, parameterNumber=number,
                                  scaledValueOfFirstFixedSurface=level or 0, uvRelativeToGrid=0)
                    if not level:
                        values['typeOfFirstFixedSurface'] = 101 if wrong_surface else 1
                    for k, value in values.items():
                        ec.codes_set(handle, k, value)
                    value = lead+number if level else (90000 if lead == 3 else 100000)
                    ec.codes_set_values(handle, np.full(12, float(value)))
                    ec.codes_write(handle, stream)
                finally:
                    ec.codes_release(handle)
        items.append(dict(path=path.name, lead_hours=lead, sha256=sha256(path)))
    manifest = cycle/'manifest.json'
    atomic_json(manifest, dict(issue=ISSUE.isoformat(), product='GFS', files=items))
    index = root/'gfs/index.json'
    atomic_json(index, {key: dict(path=f'{key}/manifest.json', sha256=sha256(manifest))})
    test = root/'previous/test'
    test.mkdir(parents=True)
    coords = np.array([[0, 0, 95000, 3], [0, 0, 95000, 4.5], [0, 0, 95000, 6],
                       [0, 0, 25000, 2], [0, 0, 10000, 6], [0, 0, 25000, 3]], float)
    np.savez(test/'pairs.npz', issue=np.full(len(coords), key), coords=coords, lead=3*np.ceil(coords[:, 3]/3))
    atomic_json(test/'matched.json', dict(pairs=sha256(test/'pairs.npz'),
                                         windows=[dict(path=key+'.npz', pairs=len(coords))]))
    monkeypatch.setattr(gm, 'MATCHED', sha256(test/'matched.json'))
    return root/'previous', root, sha256(index)


def test_pinned_cycle_and_surface_mask(tmp_path, monkeypatch):
    args = _archive(tmp_path, monkeypatch)
    gm.run(*args)
    report = read_json(tmp_path/'gfs-match.json')
    assert report['valid'] == 3 and report['n'] == 6
    assert report['before_first'] == report['underground'] == 1
    assert report['by_lead']['3']['valid'] == 1
    assert report['sha256'] == sha256(tmp_path/'gfs-wind.npz')
    with np.load(tmp_path/'gfs-wind.npz', allow_pickle=False) as data:
        uv = data['uv']
    assert np.isnan(uv[[0, 3, 4]]).all()
    np.testing.assert_allclose(uv[[1, 2, 5]], [[6.5, 7.5], [8., 9.], [5., 6.]])
    with pytest.raises(FileExistsError):
        gm.run(*args)


@pytest.mark.parametrize('bad,reason', [('missing_level', 'inventory'), ('wrong_surface', 'metadata')])
def test_reject_pressure_substitution_or_vertical_gaps(tmp_path, monkeypatch, bad, reason):
    args = _archive(tmp_path, monkeypatch, **{bad: True})
    with pytest.raises(ValueError, match=reason):
        gm.run(*args)
    assert not (tmp_path/'gfs-wind.npz').exists()


def test_reject_modified_queries(tmp_path, monkeypatch):
    args = _archive(tmp_path, monkeypatch)
    (tmp_path/'previous/test/pairs.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed IGRA'):
        gm.run(*args)
