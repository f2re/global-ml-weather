"""Synthetic pressure cases, including causal masks and preservation of rejected scalars."""
from collections import Counter
from datetime import timedelta
import json
import sqlite3
from types import SimpleNamespace

import pytest

from global_weather.joint_observation_inference import ReplaySurfaceHistory
from global_weather.observation_data import START, UNITS, VARIABLES, ObservationDataset, _unique, admit, prepare
from global_weather.pipeline.io import digest, sha256
from global_weather.station_pressure_qc import MSLP, POLICY, PS, screen_station


def row(hour, value, var=PS, *, delay=1, **kwargs):
    stamp = START + timedelta(hours=hour)
    return dict(observation_id=f"GHCNh/USW00000001/{stamp.isoformat()}/{var}", variable=var,
                provider="NOAA_GHCNh", valid=True, revision=0, latitude=10, longitude=20,
                value=value, units=UNITS[VARIABLES.index(var)], observed_at=stamp.isoformat(),
                available_at=(stamp + timedelta(hours=delay)).isoformat(),
                provider_qc={"native": {"Source_Code": "412", "Quality_Code": ""}}, **kwargs)


def test_jump_no_reanchoring_and_no_future_data():
    good = row(0, 81490, elevation_m=2181)
    spike = row(3, 100650, elevation_m=2181)
    reports = [row(4, 81510), spike, good, row(3, 100040, MSLP)]
    rejected, = screen_station(reports, Counter())
    assert rejected["record"] == spike and rejected["record_sha256"] == digest(spike)
    assert rejected["reasons"] == ["pressure_jump", "mslp_inconsistent"]
    assert rejected["details"]["previous_id"] == good["observation_id"]
    assert list(screen_station(reports[1:], Counter())) == [rejected]
    assert not list(screen_station([row(0, 90000, delay=8), row(1, 100000)], Counter()))
    assert not list(screen_station([row(0, 90000), row(1, 100000)], Counter(), (START + timedelta(hours=1),)))


@pytest.mark.parametrize("hour,delta,reject", [(3, 3000, False), (3, -3001, True), (4, 5000, False),
                                                (12, 5001, True), (13, 6000, False)])
def test_jump_limits(hour, delta, reject):
    assert bool(list(screen_station([row(0, 100000), row(hour, 100000 + delta)], Counter()))) == reject


def test_absolute_height_proxy_and_negative_land():
    cases = [row(0, 104800, elevation_m=-400), row(0, 100000, MSLP),
             row(20, 79500, elevation_m=0, instrument_height_verified=True, pressure_reference_elevation_m=2000),
             row(20, 100000, MSLP), row(40, 89100, elevation_m=0), row(40, 89100, MSLP),
             row(60, 88200, elevation_m=164.5), row(80, 80000, instrument_height_m=2),
             row(100, 95000, elevation_m=9999)]
    counts = Counter()
    assert [q["reasons"] for q in screen_station(cases, counts)] == [["height_envelope"], ["invalid_height"]]
    assert counts["paired"] == 3 and counts["height_missing"] == 1


def test_unavailable_or_suspect_mslp_cannot_condemn_station_pressure():
    cases = [row(0, 100000, elevation_m=0), row(0, 96000, MSLP, delay=3),
             row(20, 100000, MSLP), row(21, 100000, elevation_m=0), row(21, 94000, MSLP),
             row(40, 120001, MSLP), row(40, 100000, elevation_m=0)]
    counts = Counter()
    assert [q["reasons"] for q in screen_station(cases, counts)] == [["pressure_jump"], ["pressure_range"]]
    assert counts["height_only"] == 3 and counts["paired"] == 0


def test_quarantine_precedes_admission_bins_and_train_fit(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    rows = [row(h, base + h, var, elevation_m=0)
            for h in (14, 15, 16, 27)
            for base, var in zip((280, 270, 1, 2, 100000, 100000), VARIABLES)]
    bad = [r for r in rows if r["variable"] == PS and r["value"] in (100015, 100027)]
    for r in bad:
        r["value"] = 87000
    raw = cache / "records.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows + bad)))
    original = sha256(raw)
    path = tmp_path / "admission.json"
    report = admit(cache, path, minimum_coverage=.0001)
    assert report["stations"][0]["train_coverage"][4] == pytest.approx(2 / 8760)
    qc = report["pressure_qc"]
    journal = tmp_path / qc["journal"]
    assert sha256(journal) == qc["journal_sha256"]
    assert [json.loads(line)["record"] for line in journal.read_text().splitlines()] == bad
    output = tmp_path / "dataset"
    manifest = prepare(cache, path, output)
    assert manifest["pressure_qc"]["counts"]["quarantined_surface_pressure"] == 2
    assert sha256(raw) == original
    ds = ObservationDataset(output)
    ds.require_pressure_qc()
    ds.manifest.pop("pressure_qc")
    with pytest.raises(ValueError, match="matching pressure QC"):
        ds.require_pressure_qc()
    journal.write_text("changed")
    for destination in (output, tmp_path / "fresh"):
        with pytest.raises(ValueError, match="quarantine journal"):
            prepare(cache, path, destination)
    assert ds.mean[4] == 100015 and ds.std[4] == 1
    sample = ds.sample(ds.subset("train")[0])
    for mask, index in (("input_mask", 2), ("target_mask", 0)):
        assert sample[mask][index, 0].tolist() == [True, True, True, True, False, True]
    with sqlite3.connect(output / "observations.sqlite") as db:
        assert db.execute("SELECT count(*) FROM observations").fetchone()[0] == len(rows) - 2
        assert db.execute("SELECT count(*) FROM seen_versions").fetchone()[0] == len(rows)
        assert [json.loads(r[0])["record"] for r in db.execute(
            "SELECT entry FROM pressure_quarantine ORDER BY id")] == bad
        db.execute("DELETE FROM pressure_quarantine")
    with pytest.raises(ValueError, match="artifact changed"):
        ObservationDataset(output)


def test_provider_outlier_retained_in_staging(tmp_path):
    raw = tmp_path / "GHCNh_USW00000001_2021.psv"
    raw.write_text("STATION|LATITUDE|LONGITUDE|ELEVATION|DATE|temperature|station_level_pressure\n"
                   "USW00000001|10|20|50|2021-01-01T00:00:00|20|9\n")
    raw.with_suffix(".psv.receipt.json").write_text(json.dumps(
        {"acquired_at": "2026-01-01T00:00:00Z", "sha256": sha256(raw)}))
    database = tmp_path / "observations.sqlite"
    _unique(tmp_path, database)
    with sqlite3.connect(database) as db:
        entry = json.loads(db.execute("SELECT entry FROM pressure_quarantine").fetchone()[0])
        assert entry["record"]["value"] == 900 and "pressure_range" in entry["reasons"]
        assert json.loads(db.execute("SELECT record FROM observations").fetchone()[0])["variable"] == "t2m"


def test_replay_refuses_mixed_policies():
    with pytest.raises(ValueError, match="pressure QC"):
        ReplaySurfaceHistory(SimpleNamespace(manifest={}),
                             SimpleNamespace(manifest={"pressure_qc": {"policy": POLICY}}), START)


def test_never_pair_across_stations():
    sea = row(0, 100000, MSLP)
    sea["observation_id"] = sea["observation_id"].replace("USW00000001", "USW00000002")
    with pytest.raises(ValueError, match="one station"):
        list(screen_station([sea, row(0, 93000, elevation_m=10)], Counter()))
