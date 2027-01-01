"""Synthetic tests of seasonal masks, issue pooling and archive boundaries."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from global_weather.pipeline.io import read_json, sha256
from scripts import season72_verify as sv

ISSUE = datetime(2026, 1, 11, tzinfo=timezone.utc)


def test_sealed_dates_holdout_and_forecast_inputs():
    plan = read_json(sv.PLAN)
    dates = sv.calendar(plan)
    scenarios = {sv.stamp(t, 'both'): dict(input_sites=['outside'], files=dict.fromkeys(sv.METHODS))
                 for t in dates}
    seal = dict(test_read=False, plan=sha256(sv.PLAN), grid='mesh', cases=scenarios)
    manifest = dict(plan=seal['plan'], format=dict(sha256=sv.FORMAT),
                    absent={}, sources=dict.fromkeys(plan['holdout']))
    args = plan, seal, SimpleNamespace(fingerprint='mesh'), manifest, scenarios.copy(), dates
    sv._validate(*args)
    seal['test_read'] = True
    with pytest.raises(ValueError, match='issuance'):
        sv._validate(*args)
    seal['test_read'] = False
    first = next(iter(scenarios.values()))
    first['input_sites'] = plan['holdout'][:1]
    with pytest.raises(ValueError, match='Holdout station'):
        sv._validate(*args)
    first['input_sites'] = []
    first['files'].pop('base')
    with pytest.raises(ValueError, match='Incomplete'):
        sv._validate(*args)


def _batch(n, error):
    coords = np.tile([55, 14, 50000, 72], (n, 1))
    obs = np.tile([30., 0.], (n, 1))
    pred = {k: obs.copy() for k in (*sv.METHODS, 'gfs')}
    pred['new'][:, 0] -= error
    return dict(coords=coords, obs=obs, cycle=np.zeros(n, int), z=np.full(n, 25001.),
                underground=np.zeros(n, bool), **pred)


def test_cycle_merge_matches_pooled_scores(tmp_path):
    dates = [ISSUE, ISSUE + timedelta(days=90)]
    blocks = {}
    batches = [_batch(3, 0), _batch(1, 4)]
    names = [*sv.METHODS, 'gfs']
    for t, data in zip(dates, batches, strict=True):
        scores = sv.wind._compare(data, [t], names)
        scores.update(sources={t.isoformat(): {}}, mask='', units='', seasons_by='', upper_basis='',
                      arctic_basis='', lead_basis='', events_basis='', interval='', scientific_acceptance=False)
        blocks[t] = scores
    sv._join(tmp_path, blocks)
    pooled = read_json(tmp_path/'wind.json')
    batches[1]['cycle'][:] = 1
    direct = sv.wind._compare({k: np.concatenate([x[k] for x in batches]) for k in batches[0]}, dates, names)
    assert pooled['total']['new']['rmse_u'] == 2
    assert pooled['upper']['new']['pod'] == .75
    for k in ('total', 'by_lead', 'exact_hpa', 'by_height_m', 'seasons', 'bootstrap_95'):
        assert pooled[k] == direct[k]
    assert pooled['csv_sha256'] == sha256(tmp_path/'wind.csv')


def test_prevent_unverified_fields(tmp_path):
    path = tmp_path/'base.npy'
    np.save(path, np.zeros(1))
    with pytest.raises(ValueError, match='Changed archive'):
        sv._fields(tmp_path, dict(files={'base': '0'*64}), SimpleNamespace(n_cells=1))
    with pytest.raises(ValueError, match='field shape'):
        sv._fields(tmp_path, dict(files={'base': sha256(path)}), SimpleNamespace(n_cells=1))


def test_empty_cycle_no_fake_data(tmp_path):
    coords, truth, _, unique, counts = sv._read(tmp_path, ISSUE, {'sources': {}}, None)
    assert not unique and not counts['raw']
    assert coords.shape == (0, 4) and truth.shape == (0, 5)
    scores = sv.ProfileMetrics(sv.PRESSURE)
    scores.add(coords, truth, np.isfinite(truth), dict.fromkeys(sv.METHODS, truth))
    assert scores.summary()['total']['temperature']['rmse']['new'] is None
