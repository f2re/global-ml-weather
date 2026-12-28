"""Synthetic station-year checks. No files downloaded, no weather skill implied."""
import gzip
import hashlib

import numpy as np
import pytest

from global_weather.pipeline.io import atomic_json, sha256
from global_weather.providers.ghcnh import station_url
from scripts.aviation_archive_station import CHANNELS, decode_year

STATION = dict(id="USM00072501", latitude=40., longitude=-75.)
FIELDS = ("temperature", "dew_point_temperature", "wind_speed", "wind_direction",
          "station_level_pressure", "sea_level_pressure", "visibility", "precipitation_3_hour")


def fixture(tmp, year, reports, compressed):
    name = f"GHCNh_{STATION['id']}_{year}.psv"
    path = tmp / (name + ".gz" if compressed else name)
    suffixes = ("", "_Measurement_Code", "_Quality_Code", "_Report_Type", "_Source_Code", "_Source_Station_ID")
    header = ["STATION", "DATE", "LATITUDE", "LONGITUDE", "ELEVATION"] + [k+s for k in FIELDS for s in suffixes]
    lines = ["|".join(header)]
    for stamp, obs in reports:
        row = [STATION["id"], f"{year}-{stamp}", str(obs.get("lat", 40)), "-75", "0"]
        for k in FIELDS:
            row.extend([str(obs.get(k, "")), "", obs.get(k+"_qc", "1"), "FM15", "223", "ICAO-ZZZZ"])
        lines.append("|".join(row))
    raw = ("\n".join(lines) + "\n").encode()
    path.write_bytes(gzip.compress(raw) if compressed else raw)
    ref = dict(path=str(path), url=station_url(STATION["id"], year), year=year, station=STATION["id"],
               sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), acquired_at="2026-12-01T00:00:00Z")
    if compressed:
        ref["gzip_sha256"] = sha256(path)
    atomic_json(str(path)+".receipt.json", ref)
    return {name: ref}


@pytest.mark.parametrize("year,compressed", [(2005, True), (2024, False), (2025, False), (2026, False)])
def test_joint_annual_qc_is_independent_of_storage(tmp_path, year, compressed):
    reports = [
        ("01-01T00:10:00", dict(temperature=5, visibility="0.5", precipitation_3_hour=8)),
        ("01-01T00:30:00", dict(temperature=9, dew_point_temperature=15, visibility=1,
                               wind_speed=10, wind_direction=90, station_level_pressure=1000, sea_level_pressure=1000)),
        ("01-01T01:10:00", dict(temperature=20, temperature_qc="3", wind_speed=0, station_level_pressure=880)),
        ("01-01T02:00:00", dict(temperature=4, lat=42)),
        ("01-01T03:00:00", dict(precipitation_3_hour=0)),
    ]
    sources = fixture(tmp_path, year, reports, compressed)
    stations = [STATION, dict(STATION, id="USM00072502")]
    x, mask, ready, qc = decode_year(stations, sources, year, workers=1)
    hours = {2005:8760, 2024:8784, 2025:8760, 2026:6552}[year]
    assert x.shape == (hours, 2, 22) and x.dtype == np.float32 and ready.dtype == np.int32
    assert np.array_equal(mask, ready > 0) and not mask[:, 1].any()
    assert x[1, 0, 0] == pytest.approx(280.15) and ready[1, 0, 0] == 5400
    assert not mask[1, 0, 1] and not mask[2, 0, 0]
    assert x[1, 0, 2] == -10 and abs(x[1, 0, 3]) < 1e-6
    assert mask[2, 0, 2:4].all() and not x[2, 0, 2:4].any()
    assert x[1, 0, 4] == 100000 and not mask[2, 0, 4]
    assert x[1, 0, CHANNELS.index("visibility_m")] == 1000
    p = CHANNELS.index("precipitation_3h_mm")
    assert not mask[1, 0, p] and mask[3, 0, p] and x[3, 0, p] == 0
    assert qc["missing_station_year"] == qc["invalid_time_or_geometry"] == 1
    assert qc["pressure_jump"] == qc["dew_point_above_air"] == 1


def test_conflict_masks_both_wind_components_and_wrong_digest_fails(tmp_path):
    reports = [("01-02T05:10:00", dict(wind_speed=10, wind_direction=d, visibility=d/100)) for d in (90, 180)]
    sources = fixture(tmp_path, 2006, reports, True)
    _, mask, _, qc = decode_year([STATION], sources, 2006)
    assert not mask.any() and qc["native_conflict"] == qc["duplicate_conflict"] == 1
    next(iter(sources.values()))["gzip_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        decode_year([STATION], sources, 2006)


def test_missing_year_cannot_borrow_another_year(tmp_path):
    sources = fixture(tmp_path, 2005, [("01-01T00:30:00", dict(temperature=9))], True)
    _, mask, _, counts = decode_year([STATION], sources, 2006)
    assert not mask.any() and counts["missing_station_year"] == 1
    with pytest.raises(ValueError):
        decode_year([STATION], sources, 2027)
