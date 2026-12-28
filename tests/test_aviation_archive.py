"""AV20 local synthetic shards. No network access in these tests."""
import gzip
from hashlib import sha256 as checksum
import io
from pathlib import Path
from urllib.error import HTTPError

import pytest

from global_weather.pipeline.dataset import utc
from global_weather.pipeline.io import atomic_json, sha256
from global_weather.providers.ghcnh import station_url
from scripts import aviation_archive as archive
from scripts import aviation_archive_fetch as fetch
from scripts.aviation_archive_decode import annual_sources

STATION = "USM00072501"
PSV = b"STATION|DATE|LATITUDE|LONGITUDE|temperature\nUSM00072501|2005-01-02T00:00:00|40|-75|7\n"


def test_issue_boundary_and_guard():
    edge = utc("2025-01-01T00:00:00Z")
    assert archive.issue_split(edge - 115 * archive.HOUR) == "train"
    assert archive.issue_split(edge - 114 * archive.HOUR) is None
    assert archive.issue_split(edge + 53 * archive.HOUR) is None
    assert archive.issue_split(edge + 54 * archive.HOUR) == "validation"
    assert archive.issue_split(utc("2026-01-10T15:00:00Z")) == "test"
    assert archive.issue_split(utc("2026-09-30T00:00:00Z")) is None
    with pytest.raises(ValueError):
        archive.split_for(edge, edge - archive.HOUR)


def sounding(year):
    return (f"#{STATION} {year} 01 02 12 1130    1 usaf-ds3 usaf-ds3  400000  -750000\n"
            "10 -9999  85000 -9999 -9999 -9999 -9999   330    61 \n").encode("ascii")


def test_original_soundings_kept_whole_across_blocks():
    class Short(io.BytesIO):
        def read(self, size):
            return super().read(7)

    data = Short(sounding(2004) + sounding(2005) + sounding(2026))
    assert list(archive._blocks(data, STATION)) == [(2005, sounding(2005)), (2026, sounding(2026))]
    with pytest.raises(ValueError):
        list(archive._blocks(io.BytesIO(sounding(2005).splitlines()[0]), STATION))
    with pytest.raises(ValueError):
        list(archive._blocks(io.BytesIO(sounding(2005)), "USM00000000"))


def test_lower_windows_keep_elapsed_latency_and_mask(tmp_path):
    path = tmp_path / "data.txt.gz"
    path.write_bytes(gzip.compress(sounding(2005)))
    file = dict(path=path.name, year=2005, sha256=sha256(path))
    src = dict(station=STATION, shards=[file], source=dict(acquired_at="2026-01-01T00:00:00Z", sha256="a" * 64))
    index = tmp_path / "manifest.json"
    atomic_json(index, dict(station_axis_sha256=archive.AXIS, igra_format=dict(sha256=archive.FORMAT), igra=[src]))
    t = utc("2005-01-02T11:30:00Z")
    issues = [t + i * archive.HOUR for i in (1, 2, 12)]
    rows = archive.lower_windows(tmp_path, sha256(index), 2005, issues)
    assert not rows[issues[0]] and not rows[issues[2]]
    assert {r["variable"] for r in rows[issues[1]]} == {"u", "v"}
    assert all(r["actual_available_at"] is None for r in rows[issues[1]])
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        archive.lower_windows(tmp_path, sha256(index), 2005, issues)


class NOAA(io.BytesIO):
    headers = {"Content-Length": str(len(PSV))}
    status = 200


def test_stream_budget_truncation_and_identity(tmp_path):
    path = tmp_path / "year.gz"
    with pytest.raises(ValueError):
        fetch.stream_year(NOAA(PSV), path, len(PSV) - 1)
    with pytest.raises(ValueError):
        fetch.stream_year(NOAA(PSV[:-1]), tmp_path / "short.gz", len(PSV))
    receipt = fetch.stream_year(NOAA(PSV), path, len(PSV))
    assert gzip.decompress(path.read_bytes()) == PSV
    assert receipt["sha256"] == checksum(PSV).hexdigest()
    assert receipt["gzip_sha256"] == sha256(path)


def test_fetch_explicit_network_budget_resume(monkeypatch, tmp_path):
    calls = []

    class Opener:
        def open(self, req, timeout):
            calls.append(req.full_url)
            if len(calls) == 2:
                raise HTTPError(req.full_url, 404, "Missing", {}, io.BytesIO())
            return NOAA(PSV)

    monkeypatch.setattr(fetch, "build_opener", lambda *_: Opener())
    index = tmp_path / "manifest.json"
    cache = tmp_path / "extra"
    stations = [STATION, *(f"USM{i:08}" for i in range(240))]
    atomic_json(index, dict(stations=stations, station_axis_sha256=archive.AXIS, surface={}, igra=[]))
    args = tmp_path, sha256(index), cache
    with pytest.raises(ValueError):
        fetch.fetch(*args, max_bytes=fetch.MAX_BYTES + 1)
    assert fetch.fetch(*args)["missing_train_years"] == list(range(2005, 2025))
    assert fetch.fetch(*args, network=True, max_bytes=10)["requests_this_run"] == 0
    assert not calls
    result = fetch.fetch(*args, network=True, max_files=2)
    assert calls == [station_url(STATION, year) for year in (2005, 2006)]
    assert result["charged_payload_bytes"] == len(PSV) and len(result["unavailable"]) == 1
    assert fetch.fetch(*args)["surface"] == result["surface"]
    assert len(calls) == 2
    group = annual_sources(STATION, result["surface"], 2006)
    assert len(group) == 1 and group[0][0] == 2005
    Path(group[0][1]["path"]).write_bytes(b"modified")
    with pytest.raises(ValueError):
        fetch.fetch(*args)


def test_interrupted_reservation_still_counts(tmp_path):
    with (tmp_path / "requests.jsonl").open("a+") as log:
        fetch.account(log, dict(object="example", charge=fetch.MAX_SOURCE, status="reserved"))
        assert fetch.balance(log) == (fetch.MAX_SOURCE, set())
