from datetime import timedelta

import numpy as np
import pytest

from global_weather.pipeline.io import atomic_json, sha256, write_arrays

from scripts import high72_stations as stations


def test_only_reserved_m_stations_and_training_years():
    row = dict(id='AAM00012345', latitude=20., longitude=-179., first_year=1996, last_year=2026)
    sites = [row, dict(row, id='AAM00012346'), dict(row, id='AAM00012347', latitude=-52.),
             dict(row, id='AAM00012348', latitude=-23., first_year=2006),
             dict(row, id='AAW00012349', latitude=66.), dict(row, id='AAM00012350', latitude=31., last_year=2025)]
    assert stations.select(sites, {row['id']}) == ['AAM00012346', 'AAM00012347']
    assert stations.select(sites[::-1], set()) == [row['id'], 'AAM00012347']
    jobs = stations.requests([row['id']])
    assert [x[0] for x in jobs] == [f'GHCNh_AAM00012345_{y}.psv' for y in (2023, 2024, 2026)]
    with pytest.raises(ValueError):
        stations.select([dict(row, latitude=float('nan'))], set())


def test_hard_limit_and_no_implicit_network(tmp_path, monkeypatch):
    row = dict(pending=True, charged=stations.PER_FILE+stations.BLOCK)
    book = dict(records={'a': row})
    assert stations.charges(book, {'a'}) == row['charged']
    with pytest.raises(ValueError):
        stations.charges(book, {'x'})
    monkeypatch.setattr(stations, 'LIMIT', row['charged']-1)
    with pytest.raises(ValueError):
        stations.charges(book, {'a'})
    with pytest.raises(ValueError):
        stations.fetch(None, None, None, None, network=False)
    path = tmp_path/'bad'
    path.symlink_to(tmp_path)
    with pytest.raises(ValueError):
        stations.checked(path/'file')


SITE = 'AAM00012345'


def wind(t, value=1.):
    return [dict(observation_id=f'GHCNh/{SITE}/{t.isoformat()}/{variable}',
                 variable=variable, value=value*sign, provider='NOAA_GHCNh', valid=True, revision=0,
                 latitude=20., longitude=-179., units='m s-1', observed_at=t.isoformat(),
                 available_at=(t+stations.HOUR).isoformat(), provider_qc={'native': {'Quality_Code': ''}})
            for variable, sign in (('u10', 1), ('v10', -1))]


def test_monthly_training_only_hour_weighted_and_geometry():
    t = stations.utc('2024-02-01T00:00:00Z')
    rows = wind(t, 2.)+wind(t-timedelta(minutes=10), 4.)+wind(t+stations.HOUR, 9.)
    coords, normal, counts, rejected = stations.monthly(SITE, rows)
    assert coords == (20., -179.) and counts.sum() == counts[1] == 2
    assert np.array_equal(normal[1], [6., -6.]) and not rejected
    with pytest.raises(ValueError, match='geometry'):
        stations.monthly(SITE, [*rows, dict(rows[0], longitude=22.)])
    with pytest.raises(ValueError, match='outside'):
        stations.monthly(SITE, wind(t.replace(year=2025)))
    with pytest.raises(ValueError, match='Conflicting'):
        stations.monthly(SITE, rows+rows)
    assert not stations.monthly(SITE, [])[2].any()


def test_new_station_observations_require_pressure_and_timely_arrival(monkeypatch):
    t = stations.utc('2026-02-10T00:00:00Z')
    train = [r for i in range(31) for r in wind(t.replace(year=2024)+i*stations.HOUR)]
    observed = t-2*stations.HOUR
    row = wind(observed, 3.)
    ps = dict(row[0], variable='surface_pressure', value=100000., units='Pa',
              observation_id=f'GHCNh/{SITE}/{observed.isoformat()}/surface_pressure')
    rows = [*row, *wind(t), *wind(observed-stations.HOUR)]
    mock = {2024: train, 2026: rows}
    monkeypatch.setattr(stations.native, '_records', lambda k, a, b: iter(mock[k]))
    job = SITE, {2024: 2024, 2026: 2026}, [t]
    (_, _, counts, _, m), _ = stations._one(job)
    assert not stations._eligible(m[0, :, None], counts[:, None], t).any()
    rows.append(ps)
    (_, _, counts, raw, m), _ = stations._one(job)
    assert stations._eligible(m[0, :, None], counts[:, None], t).all()
    assert np.array_equal(raw[0, 9, 2:5], [3., -3., 100000.]) and not m[0, -1].any()


def test_load_only_sealed_inputs_and_mask_sparse_month(tmp_path):
    path = tmp_path/'stations'
    dates, _ = stations.schedule(stations.read_json(stations.PLAN))
    issue = dates[0]
    raw = np.zeros((len(dates), 12, 1, 6), dtype=np.float32)
    mask = np.zeros_like(raw, dtype=bool)
    raw[0, 4, 0, 2:5] = [3., -3., 100000.]
    mask[0, 4, 0, 2:5] = True
    x = path/'inputs.npz'
    write_arrays(x, means=np.ones((12, 1, 2)), counts=np.full((12, 1), 29), raw=raw, mask=mask)
    manifest = path/'index.json'
    atomic_json(manifest, dict(stations=[dict(id=SITE, latitude=20., longitude=-179.)],
                               original=stations.MANIFEST, monthly_years=list(stations.TRAIN),
                               monthly_min_hours=30, input_sha256=sha256(x), test_targets_read=False,
                               plan=sha256(stations.PLAN), pressure=stations.pressure.POLICY,
                               variable_qc=stations.scalars.POLICY,
                               coverage={issue.isoformat(): dict(sites=[])}))
    digest = sha256(manifest)
    coords, values, m, normal, support = stations.extra_wind(tmp_path, digest, issue)
    assert coords.shape == (1, 2) and values.shape == normal.shape == (12, 1, 6)
    assert m.sum() == 3 and not support.any()
    x.write_bytes(b'changed')
    with pytest.raises(ValueError):
        stations.extra_wind(tmp_path, digest, issue)


def test_retry_only_potentially_usable_transient_failures():
    missing = dict(error='HTTP Error 404: Not Found', charged=0)
    ok = dict(receipt={'bytes': 10}, charged=10)
    error = dict(error='<urlopen error [Errno 101] Network is unreachable>', charged=100)
    names = [stations.filename(SITE, y) for y in stations.YEARS]

    def retry_names(*results):
        records = dict(zip(names, results, strict=True))
        return [x[0] for x in stations.retry_jobs([SITE], records)]

    assert retry_names(error, ok, missing) == []
    assert retry_names(missing, missing, error) == []
    assert retry_names(error, missing, ok) == [names[0]]
    assert retry_names(ok, missing, error) == [names[2]]
    assert retry_names(ok, error, error) == names[1:]
    assert retry_names(ok, ok, dict(error='Insufficient remaining budget')) == []
    with pytest.raises(ValueError, match='Network permission'):
        stations.retry(None, None, None, None, None, network=False)


def test_retry_combines_charges_and_retains_separate_receipts(tmp_path):
    job = stations.requests([SITE])[-1]
    info = dict(parent='a'*64, requested=[job[0]], limit=80)
    ledger = dict(**info, records={job[0]: dict(error='timed out', charged=81)})
    with pytest.raises(ValueError, match='Combined'):
        stations._reconcile(tmp_path, info, [job], ledger, {SITE: {}})
    ledger['records'][job[0]]['charged'] = 80
    path = tmp_path/'retry/ledger.json'
    atomic_json(path, ledger)
    result = stations._reconcile(tmp_path, info, [job], ledger, {SITE: {}})
    assert result['charged'] == stations.LIMIT and result['retry_charged'] == 80
    assert result['ledger'] == sha256(path) and result['parent'] == info['parent']
    with pytest.raises(ValueError, match='ledger'):
        stations._reconcile(tmp_path, dict(info, parent='b'*64), [job], ledger, {SITE: {}})
