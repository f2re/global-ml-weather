"""GUARD72 issuance ordering, common support and retrospective pairing."""
from types import SimpleNamespace

import numpy as np
import pytest

from global_weather.grid import build_grid, latlon
from global_weather.high72_probability import SCHEMA
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import guard72_issue as g


def models():
    return {k: dict(schema=SCHEMA, threshold=.5, coefficients=[float(i)]+[0.]*24,
                    calibration=dict(offset=0., slope=1.)) for i, k in enumerate(g.ARMS)}


def test_archived_calendars_and_source_checks():
    base = g.PLAN.parent
    prior = read_json(base/'recal72/issued/issued.json')
    mesh = SimpleNamespace(fingerprint=prior['grid'])
    sources = {k: base/v for k, v in g.SEALS.items()}
    cases = g.calendar(mesh, sources, read_json(g.PLAN), prior)
    assert [c['issue'] for c in cases.values()] == list(range(22))
    assert {c['pairs'] for c in cases.values()} == set(read_json(base/'recal72/pairs/index.json')['files'])
    prior['cases'][next(iter(cases))]['reference'] = 'a'*64
    with pytest.raises(ValueError, match='wind reference'):
        g.calendar(mesh, sources, read_json(g.PLAN), prior)


def test_real_map_operator_and_sha_on_small_synthetic_grid(tmp_path):
    mesh = build_grid(0)
    t = utc('2026-06-01T12:00:00Z')
    field = np.zeros((25, mesh.n_cells, 37, 6), dtype=np.float32)
    field[1, 0, 0, 3] = np.nan
    np.save(tmp_path/'new.npy', field)
    case = dict(arm='new', wind=sha256(tmp_path/'new.npy'))
    heads = models()
    maps, hashes, _ = g.issue(mesh, tmp_path, case, t, heads)
    assert np.isnan(maps['old_bce'][0]).all() and np.isnan(maps['old_bce'][1, 0, 0])
    assert maps['old_bce'][24, 0, 0] == .5
    assert len(set(hashes.values())) == 4
    assert hashes == g.issue(mesh, tmp_path, case, t, heads)[1]
    heads['old_bce']['coefficients'][0] += .1
    changed = g.issue(mesh, tmp_path, case, t, heads)[1]
    assert [name for name in hashes if hashes[name] != changed[name]] == ['old_bce']


def test_pair_order_inclusive_wind_event_lead_and_missing_coverage():
    mesh = build_grid(0)
    t = utc('2026-06-01T12:00:00Z')
    lat, lon = latlon(mesh.xyz)[0]
    coords = np.array([[lat, lon, 100000., 3.01], [lat, lon, 10000., 72.]])
    batch = dict(coords=coords, obs=np.array([[18., 24.], [0., 29.]]),
                 stable=np.zeros((2, 2)), base=np.array([[0., 29.], [0., -30.]]))
    pairs = dict(lat=coords[:, 0], pressure=coords[:, 2]/100., lead=np.array([6., 72.]),
                 stable=np.array([.12, .13]))
    for k, prefix in [('obs', ''), ('stable', 'stable_'), ('base', 'flow_')]:
        pairs[prefix+'u'], pairs[prefix+'v'] = batch[k].T.copy()
    maps = {k: np.full((25, mesh.n_cells, 37), .25) for k in g.ARMS}
    args = mesh, dict(cohort='exchange', issue=5), t, maps, batch, pairs
    row = g.collocate(*args)
    assert set(row) == {'lead', 'issue', 'season', 'cohort', 'event', 'tie_event', 'base', 'stable', *g.ARMS}
    np.testing.assert_array_equal(row['tie_event'], [True, False])
    assert row['event'].tolist() == [True, False]
    assert row['base'].tolist() == [False, True]
    assert row['lead'].tolist() == [6, 72] and row['lead'].dtype.kind == 'i'
    assert row['issue'].tolist() == [5, 5] and row['season'].tolist() == ['JJA', 'JJA']
    np.testing.assert_array_equal(row['stable'], [.12, .13])
    for k in g.ARMS:
        np.testing.assert_allclose(row[k], .25)
    batch['base'] = batch['base'][::-1]
    with pytest.raises(ValueError, match='controls'):
        g.collocate(*args)
    batch['base'] = batch['base'][::-1]
    maps['expanded_guard'][2] = np.nan
    with pytest.raises(ValueError, match='support'):
        g.collocate(*args)


@pytest.mark.parametrize('change', ['primary', 'model', 'threshold', 'test'])
def test_reject_unfrozen_policy(tmp_path, change):
    heads = dict(plan=sha256(g.PLAN), models=models(), primary='expanded_guard', test_read=False)
    if change == 'primary':
        heads['primary'] = 'old_guard'
    elif change == 'model':
        del heads['models']['old_bce']
    elif change == 'threshold':
        heads['models']['old_bce']['threshold'] = -.1
    else:
        heads['test_read'] = True
    p = tmp_path/'heads.json'
    atomic_json(p, heads)
    with pytest.raises(ValueError, match='Unfrozen'):
        g.frozen(tmp_path, sha256(p))


def test_all_maps_sealed_before_verification_and_replay_checked(tmp_path, monkeypatch):
    """No forecast read from disk. Exercise the barrier with registered receipts."""
    base = g.PLAN.parent
    p = tmp_path/'heads.json'
    atomic_json(p, dict(plan=sha256(g.PLAN), models=models(), primary='expanded_guard', test_read=False))
    grid = read_json(base/'recal72/issued/issued.json')['grid']
    monkeypatch.setattr(g, 'build_grid', lambda level: SimpleNamespace(fingerprint=grid))
    monkeypatch.setattr(g, 'revision', lambda: 'fixture')
    pinned = g.pinned
    calls = []

    def checked(path, digest):
        if path == tmp_path/'cache/manifest.json':
            return dict(grid=grid, test_read=False)
        if path == base/'recal72/pairs/index.json':
            assert len(calls) == 22
            seal = read_json(tmp_path/'issued.json')
            assert seal['test_read'] is False
            assert all(set(c['maps']) == set(g.ARMS) for c in seal['cases'].values())
        return pinned(path, digest)

    def forecast(mesh, folder, case, t, heads):
        calls.append(t)
        return {}, dict.fromkeys(g.ARMS, str(len(calls))), None

    monkeypatch.setattr(g, 'pinned', checked)
    monkeypatch.setattr(g, 'issue', forecast)
    monkeypatch.setattr(g, 'controls', lambda *args: {})
    monkeypatch.setattr(g, 'read_pairs', lambda *args: pytest.fail('Read targets for a changed map'))
    args = (tmp_path, base/'recal72', base/'stable72', tmp_path, base/'grid72', tmp_path, sha256(p))
    with pytest.raises(ValueError, match='replay mismatch'):
        g.run(*args)
    assert len(calls) == 23 and calls[0] == calls[-1]
    assert not (tmp_path/'retrospective.npz').exists()
    with pytest.raises(FileExistsError):
        g.run(*args)
