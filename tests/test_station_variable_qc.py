"""Synthetic station scalar QC and quarantine contracts."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import sqlite3

import pytest

from global_weather.pipeline.io import digest
from global_weather.station_variable_qc import POLICY, export_quarantine, screen_database, screen_station


def row(var, value, *, station="USW00000001", minute=0, delay=60, lat=50):
    stamp = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minute)
    units = {"t2m": "K", "td2m": "K", "u10": "m s-1", "v10": "m s-1", "mslp": "Pa"}
    return dict(observation_id=f"GHCNh/{station}/{stamp.isoformat()}/{var}", variable=var, value=value,
                observed_at=stamp.isoformat(), available_at=(stamp + timedelta(minutes=delay)).isoformat(),
                latitude=lat, longitude=20, units=units[var], provider="NOAA_GHCNh", revision=0,
                valid=True, provider_qc={"native": {"Quality_Code": "", "Source_Code": "412"}})


def test_saturation_tolerance_boundaries_and_extremes():
    cases = [row("t2m", 173.15), row("td2m", 175.15), row("u10", 90), row("v10", -120),
             row("t2m", 338.15, minute=1), row("td2m", 338.15, minute=1),
             row("u10", -150, minute=1), row("v10", 0, minute=1)]
    counts = Counter()
    assert not list(screen_station(cases, counts))
    assert counts["paired_td2m"] == counts["paired_u10"] == counts["paired_v10"] == 2


def test_no_late_reference_location_mismatch_or_hourly_pairing():
    cases = [row("td2m", 300), row("t2m", 290, delay=61),
             row("td2m", 300, minute=1), row("t2m", 290, minute=1, lat=51),
             row("td2m", 300, minute=2), row("t2m", 290, minute=3),
             row("u10", 140), row("v10", 100, lat=51), row("u10", 140, minute=4)]
    counts = Counter()
    assert not list(screen_station(cases, counts))
    assert counts["paired_td2m"] == counts["paired_u10"] == counts["paired_v10"] == 0


def test_bad_scalar_does_not_contaminate_independent_channel():
    cases = [row("t2m", 150), row("td2m", 260), row("u10", 151), row("v10", 50),
             row("v10", -160, minute=1), row("td2m", 339, minute=1)]
    entries = list(screen_station(cases, Counter()))
    assert [entry["record"] for entry in entries] == [cases[i] for i in (0, 2, 5, 4)]
    assert {e["reasons"][0] for e in entries} == {"temperature_range", "wind_component_range"}


@pytest.mark.parametrize("u_delay,v_delay,expected", [(0, 0, {"u10", "v10"}), (10, 0, {"u10"}), (0, 10, {"v10"})])
def test_joint_wind_speed_respects_ready_times(u_delay, v_delay, expected):
    reports = [row("v10", -120, delay=v_delay), row("u10", 91, delay=u_delay)]
    bad = list(screen_station(reports, Counter()))
    assert {entry["record"]["variable"] for entry in bad} == expected
    assert all(entry["reasons"] == ["wind_speed_range"] and entry["details"]["speed_m_s"] > 150
               for entry in bad)
    assert list(screen_station(reversed(reports), Counter())) == bad


def test_quarantine_retains_record_hash_and_independent_inputs(tmp_path):
    dew = row("td2m", 282.01)
    air = row("t2m", 280)
    valid = [air, row("t2m", 260, station="USW00000002"), row("mslp", 100000), row("u10", 5)]
    journal = tmp_path / "qc.ndjson"
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE observations (id TEXT PRIMARY KEY, record TEXT)")
        db.executemany("INSERT INTO observations VALUES (?, ?)",
                       [(r["observation_id"], json.dumps(r)) for r in [dew, *valid]])
        report = screen_database(db)
        assert report["policy"] == POLICY
        assert report["counts"]["quarantined_td2m"] == report["counts"]["dew_point_above_air"] == 1
        assert {k for k, in db.execute("SELECT id FROM observations")} == {r["observation_id"] for r in valid}
        export_quarantine(db, journal)
    entry = json.loads(journal.read_text())
    assert entry["record"] == dew and entry["record_sha256"] == digest(dew)
    assert entry["details"]["reference_id"] == air["observation_id"]
    assert entry["details"]["max_dew_point_k"] == 282


@pytest.mark.parametrize("reports", [
    [row("t2m", 280), row("td2m", 290, station="USW00000002")],
    [row("t2m", 280), row("t2m", 281)],
    [row("t2m", 280, delay=-1)],
    [dict(row("t2m", 280), units="degC")],
    [dict(row("t2m", 280), observation_id="test/synthetic")],
    [row("u10", float("nan"))],
])
def test_invalid_inputs_fail_closed(reports):
    with pytest.raises(ValueError):
        list(screen_station(reports, Counter()))
