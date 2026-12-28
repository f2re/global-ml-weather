"""AV20: prepare local, bounded NOAA source shards. Never fetch while training."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import timedelta
import gzip
from pathlib import Path

from global_weather.pipeline.dataset import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.providers import ghcnh, igra
from global_weather.providers.http import download

AXIS = "45424b65c9d5f6eaaf8e7a98c23dde96a5f55a26e37674babbfaa22cd353aedf"
REPLAY = "55c029c8255fcb856a66274a4db9e57b3e1410feabb7f78a0b048d18fd799253"
FORMAT = "dfd7b4d2dd18a255477455a7caefd12cb21c30549a1e70cbc3a51db9f41c1dfe"
YEARS = range(2005, 2027)
HOUR = timedelta(hours=1)
SPLITS = {
    "train": ("2005-01-01", "2025-01-01"),
    "validation": ("2025-01-01", "2026-01-01"),
    "test": ("2026-01-01", "2026-10-01"),
}
MAX_STATIONS = 128
# Raw ZIP + per-year gzip recompression ratio is measured, never presumed.
MAX_SHARD_BYTES = 2 * 1024**3


def split_for(start, stop):
    """Return the split containing the entire interval, with a 42 h guard per side."""
    if start.utcoffset() is None or stop.utcoffset() is None or stop < start:
        raise ValueError("Expected an ordered, timezone-aware interval")
    for name, (first, last) in SPLITS.items():
        left = utc(first + "T00:00:00Z") + (42 * HOUR if name != "train" else 0 * HOUR)
        right = utc(last + "T00:00:00Z") - (42 * HOUR if name != "test" else 0 * HOUR)
        if left <= start and stop < right:
            return name
    return None


def issue_split(t):
    return split_for(t - 12 * HOUR, t + 72 * HOUR)


def checked(path, expected):
    if path.is_symlink() or not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Changed archive object {path}")
    return path


def surface_sources(axis, replay):
    """Use the same 241 stations and immutable source versions as QC and WP."""
    frozen = read_json(checked(axis / "dataset.json", AXIS))
    archive = read_json(checked(replay / "dataset.json", REPLAY))
    ids = [s["id"] for s in frozen["stations"]]
    if len(set(ids)) != 241 or len(ids) != 241:
        raise ValueError("Unexpected station axis")
    files = {}
    for manifest, years in ((frozen, (2023, 2024, 2025)), (archive, (2026,))):
        sources = {Path(s["path"]).name: s for s in manifest["sources"]}
        if len(sources) != len(manifest["sources"]):
            raise ValueError("Ambiguous annual objects")
        for year in years:
            for station in ids:
                name = f"GHCNh_{station}_{year}.psv"
                if name not in sources:
                    continue
                ref = sources[name]
                path = Path(ref["path"])
                receipt = download(ghcnh.station_url(station, year), path, network=False)
                if receipt["sha256"] != ref["sha256"]:
                    raise ValueError(f"Changed parent receipt for {name}")
                utc(receipt["acquired_at"])
                files[name] = dict(receipt, path=str(path), station=station, year=year)
    return ids, files


def _blocks(stream, station):
    """Yield complete original soundings. Never extract provider-controlled paths."""
    partial = b""
    total = 0
    while True:
        chunk = stream.read(1024**2)
        total += len(chunk)
        if total > igra.MAX_EXPANDED:
            raise ValueError("Oversized IGRA member")
        pieces = (partial + chunk).split(b"\n#")
        for i, block in enumerate(pieces):
            if i:
                block = b"#" + block
            if i == len(pieces) - 1 and chunk:
                partial = block
                if len(partial) > 1_300_000:
                    raise ValueError("Oversized sounding")
                break
            if not block:
                continue
            block = block.rstrip(b"\r\n") + b"\n"
            if block[:12] != b"#" + station.encode("ascii"):
                raise ValueError("IGRA archive/header station mismatch")
            count = int(block[32:36])
            if not 0 <= count <= 10000 or block.count(b"\n") != count + 1:
                raise ValueError("Truncated or malformed IGRA sounding")
            year = int(block[13:17])
            if year in YEARS:
                yield year, block
        if not chunk:
            return


def _shard(task):
    path, out, limit = task
    station = path.name[:11]
    if path.name != station + "-data.txt.zip":
        raise ValueError("Unexpected IGRA filename")
    source = download(igra.station_url(station), path, network=False, max_bytes=igra.MAX_SOURCE)
    utc(source["acquired_at"])
    counts = Counter()
    streams = {}
    with ExitStack() as stack, igra._stream(path) as stream:
        for year, block in _blocks(stream, station):
            if year not in streams:
                raw = stack.enter_context((out / f"{station}-{year}.txt.gz").open("xb"))
                gz = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                                                      compresslevel=3, mtime=0))
                streams[year] = (raw, gz)
            streams[year][1].write(block)
            counts[year] += 1
            if counts[year] % 100 == 0 and sum(f.tell() for f, _ in streams.values()) > limit:
                raise ValueError("IGRA disk budget exhausted")
    checked(path, source["sha256"])
    shards = []
    for year, n in sorted(counts.items()):
        file = out / f"{station}-{year}.txt.gz"
        shards.append(dict(year=year, path=file.name, sha256=sha256(file),
                           bytes=file.stat().st_size, raw_profiles=n))
    if sum(s["bytes"] for s in shards) > limit:
        raise ValueError("IGRA disk budget exhausted")
    return dict(station=station, source=dict(source, path=str(path)), shards=shards)


def coverage(files, soundings):
    rows = {}
    for year in YEARS:
        upper = [s for p in soundings for s in p["shards"] if s["year"] == year]
        rows[year] = dict(
            surface_files=sum(s["year"] == year for s in files.values()),
            igra_stations=len(upper),
            igra_raw_profiles=sum(s["raw_profiles"] for s in upper),
        )
    return rows


def prepare(axis, replay, igra_cache, output, workers=4):
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1–8 workers")
    ids, files = surface_sources(axis, replay)
    fmt = download(igra.FORMAT_URL, igra_cache / "igra2-data-format.txt", network=False)
    if fmt["sha256"] != FORMAT:
        raise ValueError("Changed IGRA format")
    paths = sorted(igra_cache.glob("*-data.txt.zip"))
    if not 1 <= len(paths) <= MAX_STATIONS:
        raise ValueError("No bounded period-of-record IGRA cache")
    output.mkdir(exist_ok=False)
    # Proportional station limits prevent concurrent jobs each spending the full budget.
    size = sum(p.stat().st_size for p in paths)
    if not size:
        raise ValueError("Empty IGRA input")
    tasks = [(p, output, MAX_SHARD_BYTES * p.stat().st_size // size) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        soundings = list(pool.map(_shard, tasks))
    inventory = coverage(files, soundings)
    manifest = dict(schema="aviation-archive-v1", station_axis_sha256=AXIS, replay_sha256=REPLAY,
                    igra_format=fmt, stations=ids, surface=files, igra=soundings,
                    coverage=inventory, splits=SPLITS, history_hours=12, horizon_hours=72,
                    guard_hours_each_side=42, retrospective_only=True, scientific_acceptance=False,
                    receipt_times_historical=False, coverage_before_qc=True,
                    missing_train_years=[y for y in range(2005, 2025)
                                         if not inventory[y]["surface_files"] or not inventory[y]["igra_raw_profiles"]])
    atomic_json(output / "manifest.json", manifest)
    print(inventory, flush=True)
    print("manifest", sha256(output / "manifest.json"), flush=True)
    return manifest


def lower_windows(root, manifest_sha, year, issues):
    """Causal lower-air input for wind_factor_profiles.features, one issue batch per year."""
    manifest = read_json(checked(root / "manifest.json", manifest_sha))
    if manifest["igra_format"]["sha256"] != FORMAT or manifest["station_axis_sha256"] != AXIS:
        raise ValueError("Changed format or station axis")
    times = sorted(issues)
    if (not times or len(set(times)) != len(times) or year not in YEARS
            or any(t.year != year or issue_split(t) is None for t in times)):
        raise ValueError("Empty, repeated or unguarded issue")
    split = issue_split(times[0])
    result = {t: [] for t in times}
    for src in manifest["igra"]:
        seen = set()
        for file in src["shards"]:
            # Nominal and measured dates may straddle a year boundary.
            if (file["year"] < (times[0] - 48 * HOUR).year
                    or file["year"] > (times[-1] + 24 * HOUR).year):
                continue
            path = checked(local_path(root, file["path"]), file["sha256"])
            for p in igra.iter_profiles(path, years=(file["year"],), expected_station=src["station"]):
                launch = utc(p["launch_time"] or p["nominal_time"])
                if launch > times[-1] or launch + 36 * HOUR <= times[0]:
                    continue
                rows = igra.normalized_records(p, acquired_at=src["source"]["acquired_at"],
                                               archive_sha256=src["source"]["sha256"], format_sha256=FORMAT)
                if not rows:
                    continue
                start, stop = min(r["observed_at"] for r in rows), max(r["observed_at"] for r in rows)
                if split_for(utc(start), utc(stop)) != split:
                    continue
                pid = rows[0]["profile_id"]
                if pid in seen:
                    raise ValueError("Duplicate IGRA message")
                seen.add(pid)
                for row in rows:
                    if row["variable"] not in ("temperature", "u", "v") or not 65000 <= row["pressure_pa"] <= 105000:
                        continue
                    observed, ready = utc(row["observed_at"]), utc(row["available_at"])
                    for i in range(bisect_left(times, ready), bisect_left(times, observed + 12 * HOUR)):
                        result[times[i]].append(row)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("axis", "replay", "igra_cache", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--workers", type=int, default=4)
    prepare(**vars(cli.parse_args()))


if __name__ == "__main__":
    main()
