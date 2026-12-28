"""Read-only pressure QC pilot on the already examined WIND-500 GHCNh windows."""
import argparse
from collections import Counter
from datetime import timedelta
import json
from pathlib import Path

from global_weather.observation_data import _records
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.station_pressure_qc import MSLP, POLICY, PS, screen_station
from scripts.audit_wind_station_pressure import COMPARISON, file_index
from scripts.score_wind_campaign_fields import ISSUES, checked


def verify(root, project, output):
    base = root.parent.parent / "development-256"
    extended = project / "data" / "extended_sample_2023_2026"
    comp = read_json(checked(root / "epoch500-paired", "comparison.json", COMPARISON))
    joint = read_json(checked(base / "joint-dataset", "dataset.json", comp["dataset_sha256"]))
    frozen = read_json(checked(base / "surface-dataset", "dataset.json", joint["fingerprint"]["surface_dataset_sha256"]))
    replay = comp["scope"][ISSUES[0].isoformat()]["replay_surface"]
    if any(comp["scope"][issue.isoformat()]["replay_surface"] != replay for issue in ISSUES):
        raise ValueError("Expected one pinned replay archive.")
    archive = read_json(checked(extended / "surface_dataset", "dataset.json", replay["dataset_sha256"]))
    index = file_index(archive)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    by_station, files = {}, {}
    journal = output / "quarantine.jsonl"
    with journal.open("x", encoding="utf-8") as stream:
        for i, station in enumerate(frozen["stations"]):
            sid = station["id"]
            name = f"GHCNh_{sid}_2026.psv"
            if name not in index:
                continue
            path = checked(extended / "ghcnh_cache", name, index[name])
            files[name] = index[name]
            local = Counter()
            for issue in ISSUES:
                start, end = issue - timedelta(hours=12), issue + timedelta(hours=72)
                rows = [r for r in _records(path, start, end) if r["variable"] in (PS, MSLP)]
                if any(r["observation_id"].split("/")[1] != sid for r in rows):
                    raise ValueError("Mismatched station.")
                for entry in screen_station(rows, local):
                    entry.update(issue=issue.isoformat(), source_sha256=index[name])
                    stream.write(json.dumps(entry, allow_nan=False) + "\n")
            counts.update(local)
            by_station[sid] = dict(local)
            if sha256(path) != index[name]:
                raise ValueError("Changed raw file.")
            if i % 25 == 0:
                print(i, sid, dict(counts), flush=True)
    summary = dict(scientific_acceptance=False, retrospective=True, comparison_sha256=COMPARISON,
                   policy=POLICY, issues=[issue.isoformat() for issue in ISSUES], inclusive_hours=[-12, 72],
                   frozen_stations=len(frozen["stations"]), counts=dict(counts), stations=by_station,
                   files=files, journal_sha256=sha256(journal))
    atomic_json(output / "summary.json", summary)
    print(len(files), dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "project", "output"):
        parser.add_argument(arg, type=Path)
    verify(**vars(parser.parse_args()))
