"""Prepare a local GHCNh/IGRA development archive for the +72 h pilot."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys


CAMPAIGN = "extended_2023_2026"
TRAIN_YEARS = (2023, 2024)
VALIDATION_YEAR = 2025


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def local_directory(path: Path) -> Path:
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Expected a non-symlink directory: {path}")
    return path.resolve()


def regular_file(path: Path) -> None:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected a regular file, without symlinks: {path}")


def cache_pairs(cache, filename, years, selected=None):
    pairs = {}
    for year in years:
        for data in sorted(cache.rglob(f"GHCNh_*_{year}.psv")):
            match = filename.fullmatch(data.name)
            if match is None:
                raise ValueError(f"Invalid GHCNh cache filename: {data}")
            station_id = match[1]
            if selected is not None and station_id not in selected:
                continue
            if data.resolve() != data:
                raise ValueError(f"Symlink in GHCNh cache path: {data}")
            regular_file(data)
            receipt = data.with_suffix(".psv.receipt.json")
            if not receipt.exists() and not receipt.is_symlink():
                continue
            regular_file(receipt)
            key = (station_id, year)
            if key in pairs:
                raise ValueError(f"Ambiguous GHCNh station/year pair: {station_id}/{year}")
            pairs[key] = (data, receipt)
    return pairs


def copy_source(source: Path, destination: Path) -> None:
    def source_stat(metadata):
        return metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns

    def nofollow_open(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW)

    with open(source, "rb", opener=nofollow_open) as origin:
        before = os.fstat(origin.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Source is no longer a regular file: {source}")
        with destination.open("xb") as target:
            shutil.copyfileobj(origin, target, length=1024 * 1024)
        if (source_stat(os.fstat(origin.fileno())) != source_stat(before)
                or source_stat(source.lstat()) != source_stat(before)):
            raise ValueError(f"Source changed during staging: {source}")


def verify_psv_year(path: Path, year: int) -> int:
    """Check only time columns, using the same UTC conventions as GHCNh ingest."""
    time_fields = ("Year", "Month", "Day", "Hour", "Minute")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="|")
        fields = rows.fieldnames or ()
        if "DATE" not in fields and not all(name in fields for name in time_fields):
            raise ValueError(f"No supported date fields in GHCNh PSV: {path}")
        count = 0
        for row in rows:
            try:
                if row.get("DATE"):
                    instant = datetime.fromisoformat(row["DATE"].replace("Z", "+00:00"))
                    if instant.tzinfo is None:
                        instant = instant.replace(tzinfo=timezone.utc)
                    else:
                        instant = instant.astimezone(timezone.utc)
                else:
                    instant = datetime(*(int(row[name]) for name in time_fields), tzinfo=timezone.utc)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid GHCNh observation time: {path}:{rows.line_num}") from exc
            if instant.year != year:
                raise ValueError(f"Observation UTC year differs from GHCNh filename: {path}:{rows.line_num}")
            count += 1
        return count


def stage_pair(pair, directory, year, *, link_from=None):
    for source in pair:
        target = directory / source.name
        if link_from is None:
            copy_source(source, target)
        else:
            os.link(link_from / source.name, target, follow_symlinks=False)
    if link_from is None:
        return verify_psv_year(directory / pair[0].name, year)
    return None


def prepare(args, run, sources):
    from global_weather import observation_data
    from global_weather.joint_observation_data import prepare_joint
    from global_weather.pipeline.io import read_json
    from global_weather.providers.ghcnh import STATION_PATTERN

    run["stage"] = "profile_metadata"
    profile_manifest = read_json(args.profile / "dataset.json")
    begin, train_end, _, _, _ = observation_data.campaign_bounds(CAMPAIGN)
    if (profile_manifest.get("campaign") != CAMPAIGN
            or profile_manifest.get("norm_period") != [begin.isoformat(), train_end.isoformat()]):
        raise ValueError("Profile campaign and normalization period must match development train 2023–2024.")

    run["stage"] = "select_train_pool"
    filename = re.compile(rf"GHCNh_({STATION_PATTERN})_202[345]\.psv")
    train_pairs = cache_pairs(args.cache, filename, TRAIN_YEARS)
    candidates = {station for station, year in train_pairs if year == TRAIN_YEARS[0]
                  and all((station, required) in train_pairs for required in TRAIN_YEARS)}
    if len(candidates) < args.station_limit:
        raise ValueError(f"Require {args.station_limit} complete train candidates, found {len(candidates)}.")
    stations = sorted(candidates, key=lambda station: (sha256(station.encode("ascii")).digest(), station))
    stations = stations[:args.station_limit]
    run.update(train_candidate_count=len(candidates), train_pool_count=len(stations))

    run["stage"] = "stage_train"
    train_cache = args.output / "train-cache"
    development_cache = args.output / "development-cache"
    train_cache.mkdir()
    development_cache.mkdir()
    for station in stations:
        for year in TRAIN_YEARS:
            pair = train_pairs[station, year]
            entry = {"stage": "train", "source": str(pair[0]), "receipt": str(pair[1])}
            sources.append(entry)
            entry["rows_with_expected_utc_year"] = stage_pair(pair, train_cache, year)

    run["stage"] = "admit_train"
    admission_path = args.output / "station-admission.json"
    admission = observation_data.admit(train_cache, admission_path, station_limit=args.station_limit,
                                       campaign=CAMPAIGN)
    admitted = {station["id"] for station in admission["stations"]}
    if not admitted or not admitted.issubset(stations):
        raise ValueError("Train admission must be a nonempty subset of the named source stations.")

    run["stage"] = "stage_development"
    validation_pairs = cache_pairs(args.cache, filename, (VALIDATION_YEAR,), selected=admitted)
    if not validation_pairs:
        raise ValueError("No admitted station has a local validation-year pair.")
    for station in sorted(admitted):
        for year in TRAIN_YEARS:
            pair = train_pairs[station, year]
            sources.append({"stage": "development", "source": str(pair[0]), "receipt": str(pair[1])})
            stage_pair(pair, development_cache, year, link_from=train_cache)
        pair = validation_pairs.get((station, VALIDATION_YEAR))
        if pair is not None:
            entry = {"stage": "development", "source": str(pair[0]), "receipt": str(pair[1])}
            sources.append(entry)
            entry["rows_with_expected_utc_year"] = stage_pair(pair, development_cache, VALIDATION_YEAR)
    run.update(admitted_station_count=len(admitted), validation_pair_count=len(validation_pairs))

    run["stage"] = "prepare_surface"
    surface_root = args.output / "surface-dataset"
    observation_data.prepare(development_cache, admission_path, surface_root, campaign=CAMPAIGN)
    run["stage"] = "prepare_joint"
    joint_root = args.output / "joint-dataset"
    prepare_joint(surface_root, args.profile, joint_root, horizon_hours=72, issue_stride_hours=6)
    run.update(stage="complete", admission=str(admission_path), surface=str(surface_root), joint=str(joint_root))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--station-limit", type=int, default=48)
    args = parser.parse_args(argv)
    if not 1 <= args.station_limit <= 1024:
        parser.error("--station-limit must be between 1 and 1024")

    from global_weather.pipeline.io import atomic_json

    output_created = False
    run = {"status": "failed", "stage": "paths", "started_utc": now(),
           "cache": str(args.cache), "profile": str(args.profile), "output": str(args.output)}
    sources = []
    exit_code = 1
    try:
        args.cache, args.profile = local_directory(args.cache), local_directory(args.profile)
        args.output = args.output.absolute()
        if any(args.output.resolve().is_relative_to(source) for source in (args.cache, args.profile)):
            raise ValueError("Output must be outside the cache and profile source directories.")
        args.output.mkdir()
        output_created = True
        with redirect_stdout(sys.stderr):
            prepare(args, run, sources)
        run["status"] = "prepared"
        exit_code = 0
    except (Exception, KeyboardInterrupt) as exc:
        run["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, KeyboardInterrupt):
            exit_code = 130
    run["ended_utc"] = now()
    if output_created:
        report = args.output / "prepare-result.json"
        try:
            atomic_json(report, {**run, "sources": sources})
            run["report"] = str(report)
        except OSError as exc:
            run.update(status="failed", report_error=str(exc))
            if exit_code == 0:
                exit_code = 1
    print(json.dumps(run, ensure_ascii=False, separators=(",", ":")))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
