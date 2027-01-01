"""Synthetic IGRA blocks exercise the target-only observed pressure boundary."""
import zipfile

import pytest

from global_weather.observations import utc
from global_weather.pipeline.io import sha256
from scripts.net72_pressure import _days, extract, filter_targets, target_allowed


SITE = 'USM00072501'
KEY = f'IGRA2/{SITE}/20210102/12/1130'
ISSUE = utc('2021-01-02T06:00:00Z')


def block(*rows, year=2021, hour=12, release=1130):
    header = (f'#{SITE} {year:04d} 01 02 {hour:02d} {release:04d} {len(rows):4d} '
              'ncdc-gts ncdc-gts  400000  -750000')
    return '\n'.join((header, *rows, '')).encode('ascii')


def level(pressure, kind='1', flag='A'):
    return f'2{kind} {0:5d} {pressure:6d}{flag}-9999 -9999 -9999 -9999 -9999 -9999'


def job(tmp_path, content):
    path = tmp_path / (SITE + '.zip')
    with zipfile.ZipFile(path, mode='x') as archive:
        archive.writestr(SITE + '-data.txt', content)
    return SITE, path, sha256(path), _days([ISSUE])


def test_surface_is_pressure_coordinate_only_without_substitution(tmp_path):
    payload = block(level(95127), level(95127), level(100000, '0'), level(98000, '2'),
                    level(-8888), level(-9999), level(98765, flag='X'))
    payload += block(level(99000), hour=0, release=20)
    payload += block(level(100000, '0'), hour=6, release=530)
    # This deliberately malformed pressure row must never reach the decoder.
    payload += block(level(95127).replace('95127', 'xxxxx'), year=2026)
    site, result, counts = extract(job(tmp_path, payload))
    assert site == SITE
    assert result == {KEY: 95127, f'IGRA2/{SITE}/20210102/00/0020': 99000}
    assert counts == dict(in_window=3, no_pressure=1, known=2, conflict=0)


def test_pressure_conflict_survives_duplicate_headers(tmp_path):
    payload = block(level(95444)) + block(level(95443)) + block(level(95444))
    _, result, counts = extract(job(tmp_path, payload))
    assert result == {KEY: None}
    assert counts['conflict'] == 1 and counts['repeated'] == 2


def test_excludes_heldout_year_and_changed_source(tmp_path):
    with pytest.raises(ValueError, match='development'):
        _days([utc('2026-01-01T00:00:00Z')])
    site, path, _, days = job(tmp_path, block(level(100000)))
    with pytest.raises(ValueError, match='Changed'):
        extract((site, path, 'a'*64, days))


def test_strict_mask_is_local_to_the_message_and_preserves_row_identity():
    other = f'IGRA2/{SITE}/20210102/00/0020'
    ps = {KEY: 97000, other: None}
    rows = [dict(station_id=SITE, provider_message_id=key, pressure_pa=p)
            for key, p in [(KEY, 97000), (KEY, 97001), (KEY, 100), (other, 92000), ('unknown', 100)]]
    retained, counts = filter_targets(rows, ps)
    assert [target_allowed(r, ps) for r in rows] == [True, False, True, False, False]
    assert retained == [rows[0], rows[2]] and retained[0] is rows[0]
    assert counts == dict(missing=1, conflict=1, below=1, kept=2)
    with pytest.raises(ValueError, match='different stations'):
        target_allowed(dict(rows[0], station_id='USM00072502'), ps)


def test_forecast_targets_have_observed_surface_and_humidity_cutoff(tmp_path):
    from scripts.net72_verify import measured
    (tmp_path/(SITE+'.txt')).write_bytes(block(level(90000)))
    rows = [dict(provider_message_id=KEY, station_id=SITE, pressure_pa=p, variable=v)
            for p, v in [(95000, 'u'), (90000, 'v'), (30000, 'specific_humidity'),
                         (25000, 'specific_humidity'), (10000, 'temperature')]]
    kept, info = measured(tmp_path, {'sources': [SITE]}, rows)
    assert kept == [rows[1], rows[2], rows[-1]]
    assert info['measured_ps']['below'] == 1 and info['humidity_excluded'] == 1


def test_timed_sensitivity_never_uses_nominal_as_observed_level_time(tmp_path):
    from scripts.net72_verify import timed_targets
    (tmp_path/(SITE+'.txt')).write_bytes(block(level(90000)))
    rows = [dict(provider_message_id=KEY, station_id=SITE, pressure_pa=10000, variable='u', time_basis=b)
            for b in ('launch_time_fallback', 'nominal_time_fallback', 'launch_plus_elapsed_seconds')]
    kept, info = timed_targets(tmp_path, {'sources': [SITE]}, rows)
    assert kept == rows[2:] and info['unknown_level_time'] == 2
