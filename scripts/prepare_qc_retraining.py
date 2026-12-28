"""Rebuild frozen WIND station axis from receipt-checked GHCNh, one station per worker."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import json
import math
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from global_weather import observation_data as native
from global_weather import station_pressure_qc as pressure
from global_weather import station_variable_qc as other
from global_weather.pipeline.dataset import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256

FROZEN = "45424b65c9d5f6eaaf8e7a98c23dde96a5f55a26e37674babbfaa22cd353aedf"
ARCHIVE = "55c029c8255fcb856a66274a4db9e57b3e1410feabb7f78a0b048d18fd799253"
CAMPAIGN = "extended_2023_2026"
START, TRAIN_END, VALID_END, END, HOURS = native.campaign_bounds(CAMPAIGN)
HOUR = timedelta(hours=1)
ISSUES = tuple(utc(f"2026-{date}T00:00:00Z") for date in ("02-12", "05-14", "08-13"))
STOP = (TRAIN_END - START) // HOUR


def pinned(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Changed input {path}")
    return read_json(path)


def process_station(task):
    station, paths, replay, folder, *options = task
    full_replay = bool(options and options[0])
    rows, indices = [], []
    excluded = Counter()
    for path, expected in paths:
        if sha256(path) != expected:
            raise ValueError(f"Unexpected station file {path}")
        year = int(path.stem[-4:])
        periods = [(issue - 12 * HOUR, issue + 72 * HOUR) for issue in ISSUES] if replay else [
            (START, VALID_END - timedelta(microseconds=1))]
        if replay and full_replay:
            periods = [(VALID_END, END - timedelta(microseconds=1))]
        for lower, upper in periods:
            for row in native._records(path, lower, upper):
                if (row["observation_id"].split("/")[1] != station["id"]
                        or utc(row["observed_at"]).year != year
                        or any(row[key] != station[key] for key in ("latitude", "longitude"))):
                    raise ValueError(f"Station metadata changed {path}")
                checked = native._checked(row, START, HOURS)
                if checked is None:
                    excluded["native_rejected_" + row["variable"]] += 1
                    continue
                _, hour, v, available, _ = checked
                rows.append(row)
                indices.append((hour, v, math.ceil((available - START).total_seconds())))
        if sha256(path) != expected:
            raise ValueError("Station source changed during ingestion.")
    totals = np.zeros((HOURS, 6), dtype=np.float64)
    counts = np.zeros_like(totals, dtype=np.int32)
    ready = np.zeros_like(totals, dtype=np.int64)
    rejected = set()
    stats = []
    journal = Path(folder) / (station["id"] + ".ndjson")
    with journal.open("x", encoding="utf-8") as stream:
        for module in (pressure, other):
            counters = Counter()
            for entry in module.screen_station(rows, counters, (TRAIN_END, VALID_END)):
                rejected.add(entry["record"]["observation_id"])
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
            stats.append(counters)
    stats[1].update(excluded)
    for row, (hour, v, available) in zip(rows, indices, strict=True):
        if row["observation_id"] in rejected:
            continue
        if hour == 0 or (not replay and hour >= (VALID_END - START) // HOUR):
            continue
        totals[hour, v] += row["value"]
        counts[hour, v] += 1
        ready[hour, v] = max(ready[hour, v], available)
    mask = counts > 0
    np.divide(totals, counts, out=totals, where=mask)
    return totals.astype(np.float32), mask, ready, stats, journal


def prepare(parent, output, replay_root=None, train=None, workers=16, *, full_replay=False):
    frozen = pinned(parent / "dataset.json", FROZEN)
    replay = replay_root is not None
    if full_replay and not replay:
        raise ValueError("Full replay requires an archived test source.")
    base = pinned(replay_root / "dataset.json", ARCHIVE) if replay else frozen
    if frozen["campaign"] != CAMPAIGN or len(frozen["stations"]) != 241:
        raise ValueError("Unrecognized train inventory.")
    sources = {Path(s["path"]).name: s for s in base["sources"]}
    if len(sources) != len(base["sources"]):
        raise ValueError("Ambiguous station source.")
    selected = []
    stations = frozen["stations"]
    shape = (HOURS, len(stations), 6)
    values, mask, ready = (np.zeros(shape, dtype=dtype) for dtype in (np.float32, bool, np.int64))
    totals = [Counter(), Counter()]
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        tasks = []
        for station in stations:
            files = []
            for year in ((2026,) if replay else (2023, 2024, 2025)):
                source = sources.get(f"GHCNh_{station['id']}_{year}.psv")
                if source:
                    selected.append(source)
                    files.append((Path(source["path"]), source["sha256"]))
                elif year < 2025:
                    raise ValueError("Missing train station source.")
            tasks.append((station, files, replay, tmp, full_replay))
        with sqlite3.connect(stage / "observations.sqlite") as db, ProcessPoolExecutor(workers) as pool:
            pressure.PressureQuarantine(db)
            other.StationQuarantine(db)
            for i, (x, valid, times, counts, journal) in enumerate(pool.map(process_station, tasks)):
                values[:, i], mask[:, i], ready[:, i] = x, valid, times
                for total, counter in zip(totals, counts, strict=True):
                    total.update(counter)
                with journal.open(encoding="utf-8") as stream:
                    for line in stream:
                        entry = json.loads(line)
                        table = "pressure_quarantine" if entry["policy"] == pressure.POLICY["version"] else "station_quarantine"
                        db.execute(f"INSERT INTO {table} VALUES (?,?)", (entry["record"]["observation_id"], line))
                if i % 20 == 0:
                    print(i, stations[i]["id"], totals, flush=True)
            db.commit()
        if replay:
            training = read_json(train / "dataset.json")
            if training["frozen_station_axis_sha256"] != FROZEN or training["storage_role"] != "development_hourly":
                raise ValueError("Unexpected training parent.")
            norm = pinned(train / "norm.json", training["norm_sha256"])
            stations = training["stations"]
        else:
            norm = pinned(parent / "norm.json", frozen["norm_sha256"])
            for i, station in enumerate(stations):
                station["train_coverage"] = mask[1:STOP, i].mean(axis=0).tolist()
            for v in range(6):
                data = values[1:STOP, :, v][mask[1:STOP, :, v]].astype(float)
                if len(data) < 2 or not np.isfinite(data).all() or data.std() <= 0:
                    raise ValueError("Insufficient native training support.")
                norm["mean"][v], norm["std"][v] = float(data.mean()), float(data.std())
            norm["native_rows"] = [1, STOP]
        atomic_json(stage / "norm.json", norm)
        np.savez_compressed(stage / "hourly.npz", values=values, mask=mask, available_seconds=ready)
        # Raw scalars remain in pinned PSV. The SQL journal cannot be used as a native target database.
        manifest = dict(frozen, stations=stations, sources=selected, frozen_station_axis_sha256=FROZEN,
                        storage_role="replay_hourly" if replay else "development_hourly",
                        native_record_storage="immutable_psv_with_quarantine_only_sqlite",
                        pressure_qc=dict(policy=pressure.POLICY, counts=dict(totals[0])),
                        station_qc=dict(policy=other.POLICY, counts=dict(totals[1])),
                        norm_sha256=sha256(stage / "norm.json"), hourly_sha256=sha256(stage / "hourly.npz"),
                        records_sha256=sha256(stage / "observations.sqlite"))
        if full_replay:
            manifest["replay_period"] = [VALID_END.isoformat(), END.isoformat()]
        atomic_json(stage / "dataset.json", manifest)
        stage.rename(output)
        print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay-root", type=Path)
    parser.add_argument("--train", type=Path)
    prepare(**vars(parser.parse_args()))
