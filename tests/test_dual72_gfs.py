"""Synthetic cycles exercise the actual archive, time and terrain checks without GRIB downloads."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from global_weather.pipeline.io import atomic_json, sha256
from scripts import dual72_gfs as gfs


@pytest.fixture
def archive(tmp_path, monkeypatch):
    switches, calls, index = [], [], {}
    ec = SimpleNamespace(codes_grib_multi_support_on=lambda: switches.append(True),
                         codes_grib_multi_support_off=lambda: switches.append(False))
    monkeypatch.setitem(sys.modules, 'eccodes', ec)
    _, cycles = gfs._cycles()
    for key, (_, t) in cycles.items():
        folder = tmp_path/key
        folder.mkdir()
        rows = []
        for h in gfs.gfs_match.LEADS:
            path = folder/f'f{h:03d}.grib2'
            path.write_text(f'{key}/{h}')
            rows.append(dict(path=path.name, sha256=sha256(path), lead_hours=h))
        manifest = folder/'manifest.json'
        atomic_json(manifest, dict(product='GFS', issue=t.isoformat(), files=rows))
        index[key] = dict(path=f'{key}/manifest.json', sha256=sha256(manifest))
    atomic_json(tmp_path/'index.json', index)
    monkeypatch.setattr(gfs, 'INDEX', sha256(tmp_path/'index.json'))

    def frame(reader, path, issue, lead, coords):
        assert reader is ec and switches[-1]
        calls.append((issue, lead))
        data = np.tile([float(lead), issue.month, 90000.], (len(coords), 1))
        data[coords[:, 2] < 1000, :2] = np.nan
        return data, (360, 181)

    monkeypatch.setattr(gfs.gfs_match, '_frame', frame)
    return SimpleNamespace(folder=tmp_path, switches=switches, calls=calls, cycles=cycles)


def queries(archive):
    a, b, c, d = (i for i, _ in archive.cycles.values())
    return dict(issue=np.array([0, d, b, c, a, a, a, a]), lat=np.zeros(8), lon=np.zeros(8),
                pa=np.array([10000, 90000, 20000, 1000, 70000, 95000, 100, 80000]),
                hours=np.array([6, 72, 3, 4.5, 12, 12, 12, 1]))


def test_all_leads_checked_even_when_observation_bins_empty(archive):
    uv, meta = gfs.verify(archive.folder, queries(archive))
    assert len(set(archive.calls)) == meta['files'] == 96
    assert archive.switches == [True, False]
    assert np.isnan(uv[[0, 5, 6, 7]]).all()
    np.testing.assert_allclose(uv[1:5], [[72, 10], [3, 4], [4.5, 7], [12, 1]])
    assert meta['outside_cycles'] == meta['underground'] == meta['outside_pressure'] == meta['before_first'] == 1
    assert meta['n'] == 7 and meta['valid'] == 4
    assert meta['by_lead']['9']['n'] == 0 and meta['by_lead']['6']['valid'] == 1
    assert meta['by_layer']['p_gt_700']['valid'] == 1
    assert not meta['scientific_acceptance']
    json.dumps(meta, allow_nan=False)


def test_cli_probe_never_reads_labels(archive):
    meta = gfs.preflight(archive.folder)
    assert meta['synthetic_coordinates'] and not meta['observations_read']
    assert meta['files'] == len(archive.calls) == 96
    assert meta['outside_pressure'] == meta['underground'] == 100
    assert meta['valid'] == 300
    assert all(row['valid'] for row in meta['by_lead'].values())


@pytest.mark.parametrize('field,bad', [
    ('lat', np.full(8, 91)), ('lon', np.full(8, np.nan)), ('hours', np.full(8, 73)),
    ('pa', np.full(8, 0)), ('pa', np.ma.array(np.ones(8), mask=True)), ('issue', np.arange(8.)),
    ('issue', np.full(8, 72)), ('month', np.zeros(8)), ('year', np.full(8, 2025)),
    ('lead', np.full(8, 3)), ('hours', np.ones(6)), ('issue', np.zeros(8, int)),
])
def test_foreign_or_invalid_queries_rejected_before_read(archive, field, bad):
    with pytest.raises(ValueError):
        gfs.verify(archive.folder, dict(queries(archive), **{field: bad}))
    assert not archive.calls and not archive.switches


@pytest.mark.parametrize('name', ['index.json', 'manifest.json', 'f072.grib2'])
def test_digest_chain_and_decoder_reset(archive, name):
    path = archive.folder if name == 'index.json' else archive.folder/next(iter(archive.cycles))
    (path/name).write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed'):
        gfs.verify(archive.folder, queries(archive))
    assert archive.switches == ([] if name == 'index.json' else [True, False])


def test_unsupported_cycle_and_grid_cannot_pass(archive, monkeypatch):
    x = queries(archive)
    x['pa'][1] = 100000
    with pytest.raises(ValueError, match='No supported'):
        gfs.verify(archive.folder, x)
    frame = gfs.gfs_match._frame
    monkeypatch.setattr(gfs.gfs_match, '_frame', lambda *args: (frame(*args)[0], (1440, 721)))
    with pytest.raises(ValueError, match='grid'):
        gfs.verify(archive.folder, queries(archive))
    assert archive.switches == [True, False, True, False]
