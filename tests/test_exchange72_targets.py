"""Synthetic tests for windowing, pressure, roster and immutable targets."""
import gzip
import json

import pytest

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, sha256
from scripts import exchange72_targets as ex

SITE = 'USM00072501'
T = utc('2019-04-15T06:00:00Z')


def station(i, **kw):
    return dict(dict(id=f'XXM{i:08d}', first_year=2005, last_year=2024,
                     latitude=35 if i < 24 else -35, longitude=-179+(i % 24)*15), **kw)


def test_selection_is_disjoint_and_deterministic():
    data = [station(i) for i in range(48)]
    bad = [station(0, id='AAM00000000', first_year=2006), station(1, id='ABM00000000', last_year=2023),
           station(2, id='ACX00000001'), station(3, id='ADM00000001', latitude=22)]
    blocked = {data[10]['id']}
    selected = ex.select(data+bad, blocked)
    assert selected == ex.select(reversed(data), blocked)
    assert len(set(selected)) == 32 and not set(selected) & blocked
    assert all(int(s[3:]) < 24 for s in selected[::2])
    assert all(int(s[3:]) >= 24 for s in selected[1::2])


def row(var, h=3, p=10000):
    return dict(station_id=SITE, provider='NOAA_IGRA2', profile_id='a',
                provider_message_id=f'IGRA2/{SITE}/20190415/09/0900', pressure_pa=p,
                value={'u': 18., 'v': 24., 'geopotential': 26000*ex.G0}[var],
                units='m s-1' if var != 'geopotential' else 'm2 s-2', valid=True,
                latitude=42., longitude=34., sequence=1, observation_id=var, variable=var,
                observed_at=(T+h*ex.HOUR).isoformat(), available_at=(T+(h+2)*ex.HOUR).isoformat(),
                time_basis='launch_plus_elapsed_seconds')


def test_exact_time_altitude_and_ambiguous_components():
    u, v, z = map(row, ex.VARIABLES)
    assert ex.counts(ex.vectors([z, v, u], T)) == dict(vectors=1, events=1, above_25km=1)
    assert ex.vectors([u, v, z, z], T) == [[u, v]]
    assert not ex.vectors([u, u, v], T)
    assert not ex.vectors([u, row('v', 4)], T)
    for hour in (2.999, 72.001):
        assert not ex.vectors([row('u', hour), row('v', hour)], T)
    assert ex.vectors([row('u', 72), row('v', 72)], T)
    assert not ex.vectors([row('u', p=12345), row('v', p=12345)], T)


def test_sampling_does_not_favour_large_values():
    data = [[row('u'), row('v')] for _ in range(500)]
    original = list(map(id, ex.sample(data)))
    for group in data[::2]:
        group[0]['value'] = 50
    assert len(original) == 360 and list(map(id, ex.sample(data))) == original


def test_read_extra_rechecks_pressure_split_and_hashes(tmp_path, monkeypatch):
    folder = tmp_path/'extra'
    monkeypatch.setattr(ex, 'NET', tmp_path/'net.json')
    atomic_json(ex.NET, dict(windows=dict(train=1)))
    cfg = ex.read_json(ex.PLAN)
    p = folder/'roster.json'
    atomic_json(p, dict(ids=[SITE], excluded=[], plan=sha256(ex.PLAN), strata=cfg['strata_roster']))
    labels = [row('u'), row('v')]
    n = ex.counts([labels])
    payload = [[r[k] for k in ex.COLUMNS]+[10000] for r in labels]
    file = folder/'targets'/T.strftime('%Y%m%dT%H.gz')
    file.parent.mkdir()
    index = folder/'index.json'

    def write(issue=T):
        file.write_bytes(gzip.compress(json.dumps(payload).encode()))
        atomic_json(index, dict(plan=sha256(ex.PLAN), roster=sha256(p), sources={SITE: {}}, absent={},
                                cache=cfg['cache'], format=ex.FORMAT, columns=ex.COLUMNS, charged=1,
                                test_read=False, use='train_targets_only', totals=n,
                                policy=ex.read_json(ex.POLICY)['config_sha256'],
                                windows={issue.isoformat(): dict(sha256=sha256(file), coverage=n)}))
        return sha256(index)

    digest = write()
    assert ex.read_extra(tmp_path, digest)[T] == (labels, [10000, 10000])
    file.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed'):
        ex.read_extra(tmp_path, digest)
    payload[0][-1] -= 1
    with pytest.raises(ValueError, match='training labels'):
        ex.read_extra(tmp_path, write())
    with pytest.raises(ValueError, match='Split'):
        ex.read_extra(tmp_path, write(T.replace(year=2025)))


def test_network_is_explicit():
    with pytest.raises(ValueError, match='network'):
        ex.run(None, None, None, None, None, network=False)
