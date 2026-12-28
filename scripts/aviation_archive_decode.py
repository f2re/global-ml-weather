"""AV20. Iterate measured annual aviation station shards with explicit missing values."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from global_weather.aviation_observations import CHANNELS, DURATIONS, UNITS
from global_weather.pipeline.dataset import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.providers.ghcnh import station_url
from scripts.aviation_archive import AXIS, HOUR, YEARS, checked, issue_split
from scripts.prepare_aviation_observations import END, station_hourly


def annual_sources(station, sources, year):
    # Include preceding December for the midnight bin, never cross a split.
    years = (year,) if year in (2005, 2025, 2026) else (year - 1, year)
    group = []
    for y in years:
        name = f"GHCNh_{station}_{y}.psv"
        if name not in sources:
            continue
        src = sources[name]
        path = Path(src["path"])
        receipt = read_json(Path(str(path) + ".receipt.json"))
        if (path.name not in (name, name + ".gz") or src["year"] != y or src["station"] != station
                or src["url"] != station_url(station, y)
                or any(receipt[k] != src[k] for k in ("url", "sha256", "acquired_at", "bytes"))):
            raise ValueError("Station receipt changed")
        if path.suffix == ".gz":
            checked(path, src["gzip_sha256"])
        group.append((y, src))
    return group


def decode(axis, inventory, inventory_sha, year, workers=4):
    if year not in YEARS or not 1 <= workers <= 16:
        raise ValueError("Unexpected year or worker count")
    stations = read_json(checked(axis / "dataset.json", AXIS))["stations"]
    sources = read_json(checked(inventory, inventory_sha))
    if sources["station_axis_sha256"] != AXIS or len(stations) != 241:
        raise ValueError("Different source axis")
    start = utc(f"{year}-01-01T00:00:00Z")
    end = min(END, utc(f"{year+1}-01-01T00:00:00Z"))
    offset = 0 if year in (2005, 2025, 2026) else 12
    groups = [annual_sources(s["id"], sources["surface"], year) for s in stations]
    if not any(y == year for group in groups for y, _ in group):
        raise ValueError(f"No annual station objects in {year}")
    hours = (end - start) // HOUR
    shape = (hours, len(stations), len(CHANNELS))
    values, ready = np.zeros(shape, np.float32), np.zeros(shape, np.int32)
    qc = Counter()
    jobs = [(s, group, start - offset * HOUR, end) for s, group in zip(stations, groups, strict=True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, (x, r, counts) in enumerate(pool.map(station_hourly, jobs)):
            values[:, j] = x[offset:]
            ready[:, j] = np.where(r[offset:] > 0, r[offset:] - offset * 3600, 0)
            qc.update(counts)
    mask = ready > 0
    if not mask.any():
        raise ValueError("No admissible aviation measurements")
    # Each output can be used alone. Concatenation must rebase the ready seconds.
    issue = np.array([i >= 12 and i + 72 < hours and issue_split(start + i * HOUR) is not None
                      for i in range(hours)], dtype=bool)
    arrays = dict(values=values, mask=mask, available_seconds=ready, issue_allowed=issue)
    meta = dict(schema="aviation-annual-v1", station_axis_sha256=AXIS, inventory_sha256=inventory_sha,
                channels=CHANNELS, units=UNITS, duration_hours=DURATIONS, start=start.isoformat(),
                year=year, hours=hours, time_basis="seconds since start UTC", historical_latency_known=False,
                assumed_latency_minutes=60, stations=[s["id"] for s in stations], guard_hours_each_side=42,
                qc_including_context=dict(qc), coverage=mask.sum(axis=0).tolist(),
                positive=((values > 0) & mask).sum(axis=0).tolist(), scientific_acceptance=False)
    return arrays, meta


def save(axis, inventory, inventory_sha, year, output, workers):
    arrays, meta = decode(axis, inventory, inventory_sha, year, workers)
    output.mkdir(exist_ok=False)
    np.savez_compressed(output / "hourly.npz", **arrays)
    meta["hourly_sha256"] = sha256(output / "hourly.npz")
    atomic_json(output / "dataset.json", meta)
    print("year", year, "valid", arrays["mask"].sum((0, 1)), sha256(output / "dataset.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("axis", type=Path)
    cli.add_argument("inventory", type=Path)
    cli.add_argument("inventory_sha")
    cli.add_argument("year", type=int)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    save(**vars(cli.parse_args()))
