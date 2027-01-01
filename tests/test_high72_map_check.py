"""Synthetic checks for the separate HIGH72 NetCDF probability experiment."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import netcdf_file
from scipy.spatial import cKDTree
from scipy.special import expit

from global_weather.grid import latlon, unit_xyz
from global_weather.high72_probability import SCHEMA
from global_weather.observations import utc
from global_weather.pipeline.io import sha256
from scripts.energy_issuance import stamp
from scripts.high72_map_check import _interpolate, _paired, _read_map, _summary, run
from scripts.high72_risk import evaluate
from scripts.issue_real_fields import LEADS, PRESSURE, _write
from scripts.season72_export import RISK, _high72_map


def _grid():
    xyz = unit_xyz(np.zeros(2), np.array([-5., 5.]))
    return SimpleNamespace(n_cells=2, xyz=xyz, tree=cKDTree(xyz), fingerprint='grid')


def test_scalar_support_time_log_pressure_and_horizontal_donors():
    field = np.full((25, 2, 37), np.nan)
    field[1, 0, :2] = [.2, .4]
    field[1, 1, :2] = [.4, .6]
    field[2, 0, :2] = [.6, 1.]
    field[2, 1, 0] = .3
    pa = np.sqrt(float(PRESSURE[0])*PRESSURE[1])
    coords = np.array([[0., 0., pa, 3.], [0., 0., pa, 4.5], [0., 5., pa, 4.5],
                       [0., 0., pa, 2.9], [0., 0., pa, 6.1], [0., 0., 100001., 3.],
                       [0., 5., PRESSURE[0], 6.]])
    result = _interpolate(_grid(), field, coords)
    np.testing.assert_allclose(result, [.4, .6, np.nan, np.nan, np.nan, np.nan, .3], equal_nan=True)


def test_paired_order_differs_for_reversed_wind_and_keeps_one_support():
    grid = _grid()
    t = utc('2026-08-31T18:00:00Z')
    model = dict(schema=SCHEMA, coefficients=[0., 1.]+[0.]*23,
                 calibration=dict(offset=0., slope=1.), threshold=.5)
    raw = np.zeros((25, 2, 37, 6))
    raw[1, ..., 2], raw[2, ..., 2] = 60., -60.
    raw[24, ..., 2] = 30.
    field = _high72_map(raw, latlon(grid.xyz), t, model)
    field[3] = np.nan
    # The middle of a 180-degree reversal has calm interpolated wind.
    coords = np.array([[0., -5., 1000., h] for h in [2., 4.5, 9., 72.]])
    obs = np.array([[40., 0.], [15., 0.], [40., 0.], [30., 0.]])
    data = dict(coords=coords, z=np.array([0., 25000., 26000., 25001.]), cycle=np.zeros(4),
                underground=np.zeros(4, dtype=bool), obs=obs, base=obs, gfs=obs,
                new=np.array([[60., 0.], [0., 0.], [36., 0.], [30., 0.]]))
    keep = np.array([False, True, True, True])
    frozen = evaluate(data, [t], keep, model)
    with pytest.raises(ValueError, match='primary'):
        _paired(data, [t], keep, model, dict(frozen, threshold=.4), grid, field)
    paired = _paired(data, [t], keep, model, frozen, grid, field)
    summary = _summary({t.isoformat(): paired}, model['threshold'])
    json.dumps(summary, allow_nan=False)
    row = summary['total']
    assert (row['wind_n'], row['map_lost'], row['events_lost'], row['n'], row['events']) == (3, 1, 1, 2, 1)
    assert row['vector']['brier'] == pytest.approx((expit(-2.)**2+.25)/2)
    assert row['map']['brier'] == pytest.approx((expit(2.)**2+.25)/2)
    assert row['alert_disagreements'] == 1
    assert row['map']['far'] == .5 and row['vector']['far'] == 0.
    assert row['map']['pod'] == row['vector']['pod'] == 1.
    assert summary['upper']['n'] == 1 and summary['upper']['map_lost'] == 1
    assert list(summary['by_lead']) == list(map(str, LEADS[1:]))
    assert summary['by_lead']['6']['map']['false'] == 1
    assert summary['by_lead']['9']['vector']['brier'] is None
    assert summary['by_lead']['9']['map']['gate']['status'] == 'undefined'
    assert summary['seasons']['JJA']['total'] == row
    assert summary['seasons']['SON']['total']['n'] == 0


def test_read_actual_map_rejects_changed_file_mask_or_threshold(tmp_path):
    grid = _grid()
    issue = utc('2026-11-10T06:00:00Z')
    key = stamp(issue, 'both')
    seal = dict(risk_model='model', probability='file', threshold=.5, choice='choice',
                cases={key: dict(files=dict(new='physical'))})
    path = tmp_path/'forecast.nc'
    field = np.full((25, 2, 37), .625)
    field[0] = np.nan

    def write(mask):
        with netcdf_file(path, 'w', version=2) as f:
            f.risk_model_sha256, f.probability_sha256 = 'model', 'file'
            f.dynamics_sha256, f.source_sha256, f.grid_sha256 = 'choice', 'physical', 'grid'
            f.analysis_variant, f.issue_time = 'new', issue.isoformat()
            f.alert_probability_threshold = np.float64(.5)
            dims = ('time', 'cell', 'pressure')
            for k, n in zip(dims, field.shape, strict=True):
                f.createDimension(k, n)
            _write(f, 'lead_hours', ('time',), LEADS, 'i', units='h')
            _write(f, 'pressure', ('pressure',), PRESSURE, 'i', units='Pa')
            _write(f, 'latitude', ('cell',), latlon(grid.xyz)[:, 0], 'd')
            _write(f, 'longitude', ('cell',), latlon(grid.xyz)[:, 1], 'd')
            _write(f, RISK, dims, field, 'd', units='1', alert_probability_threshold=np.float64(.5))
            _write(f, RISK+'_mask', dims, mask, 'b')

    write(np.isfinite(field))
    checksum = sha256(path)
    np.testing.assert_array_equal(_read_map(path, checksum, grid, issue, seal), field)
    with pytest.raises(ValueError, match='threshold'):
        _read_map(path, checksum, grid, issue, dict(seal, threshold=.6))
    write(np.ones_like(field))
    with pytest.raises(ValueError, match='archive'):
        _read_map(path, checksum, grid, issue, seal)
    with pytest.raises(ValueError, match='mask'):
        _read_map(path, sha256(path), grid, issue, seal)


def test_map_diagnostic_never_replaces_an_existing_file(tmp_path):
    out = tmp_path/'map_check.json'
    out.write_text('sealed')
    with pytest.raises(FileExistsError):
        run(tmp_path, tmp_path, '', '')
    assert out.read_text() == 'sealed'


def test_independent_support_requires_identical_terrain_coordinates_and_complete_gfs():
    from copy import deepcopy

    from scripts.high72_issue import METHODS
    from scripts.high72_map_check import support_proof

    keys = {'coords', 'obs', 'underground', 'z', 'gfs', *METHODS}
    original = dict(sources={'t': dict(manifest_sha256='f', grid=[360, 181],
                                        arrays_sha256={name: 'a' for name in keys})},
                    excluded_observations=dict(gfs_missing=0),
                    by_issue={'t': dict(n=100, gfs=dict(rmse_v=3.9))})
    replay = deepcopy(original)
    replay['sources']['t']['arrays_sha256']['gfs'] = 'b'
    assert not support_proof(original, replay, 't')['exact_vector_replay']
    for k in keys-{'gfs'}:
        changed = deepcopy(replay)
        changed['sources']['t']['arrays_sha256'][k] = 'other'
        with pytest.raises(ValueError):
            support_proof(original, changed, 't')
    replay['excluded_observations']['gfs_missing'] = 1
    with pytest.raises(ValueError):
        support_proof(original, replay, 't')
