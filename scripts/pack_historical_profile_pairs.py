"""Reconstruct pairs for one previously scored Mesh-4 diagnostic release."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
import gzip
import itertools
import json
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import torch

from global_weather.analysis.observation_operator import _prediction
from global_weather.grid import build_grid
from global_weather.joint_monthly_verification import _frames
from global_weather.observations import utc
from global_weather.pipeline.io import artifact, atomic_json, local_path, read_arrays, read_json, sha256
from global_weather.profile_layer_verification import MAX_PROFILE_ROWS
from global_weather.profile_physics import parse_policy, screen_humidity
from global_weather.vertical import PRESSURE_HPA, PROFILE_VARIABLES

ISSUE = utc("2026-03-16T12:00:00Z")
FORECAST_MANIFEST_SHA256 = "bd2243cf9295526309d76abf567d52ad2b9b1b2aea1ba43c011e90ea972454b9"
ARCHITECTURE = "joint-measured-coupled-trend-v1"
FORECAST_BYTES = 128 * 1024**2


def _target_groups(path):
    start, stop = ISSUE.isoformat(), (ISSUE + timedelta(hours=72)).isoformat()
    query = ("SELECT record FROM records WHERE observed>? AND observed<=? AND split='test' "
             "ORDER BY observed,json_extract(record,'$.profile_id'),id")
    def key(row):
        return row["observed_at"], row["profile_id"]

    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as database:
        records = (json.loads(raw) for (raw,) in database.execute(query, (start, stop)))
        for _, group in itertools.groupby(records, key):
            rows = list(itertools.islice(group, MAX_PROFILE_ROWS + 1))
            if len(rows) > MAX_PROFILE_ROWS:
                raise ValueError("Historical sounding exceeds bound for a simultaneous slice.")
            yield rows


def pack(forecasts, profile_dataset, output):
    manifest_path = artifact(forecasts, {"path": "manifest.json", "sha256": FORECAST_MANIFEST_SHA256})
    manifest = read_json(manifest_path)
    if (manifest["architecture"] != ARCHITECTURE or manifest["horizon_hours"] != 72
            or manifest["future_targets_read"] is not False):
        raise ValueError("Unexpected historical forecast manifest.")
    releases = [row for row in manifest["windows"] if utc(row["issue"]) == ISSUE]
    if len(releases) != 1 or releases[0]["filename"] != ISSUE.strftime("%Y%m%dT%H%M%SZ") + ".npz":
        raise ValueError("The single authorized, previously scored diagnostic release is missing.")
    release = releases[0]
    forecast = artifact(forecasts, {"path": release["filename"], "sha256": release["forecast_sha256"]},
                        limit=FORECAST_BYTES)
    fingerprint = manifest["joint_fingerprint"]
    profile_manifest = artifact(profile_dataset, {"path": "dataset.json",
                                                   "sha256": fingerprint["profile_dataset_sha256"]})
    profile_metadata = read_json(profile_manifest)
    if profile_metadata["database_sha256"] != fingerprint["profile_database_sha256"]:
        raise ValueError("Observation database identity differs from the frozen forecast.")
    database = artifact(profile_dataset, {"path": "observations.sqlite",
                                          "sha256": fingerprint["profile_database_sha256"]})

    grid = build_grid(4)
    if grid.fingerprint != manifest["grid_fingerprint"]:
        raise ValueError("Frozen forecast grid cannot be reproduced.")
    arrays = read_arrays(forecast, limit=FORECAST_BYTES)
    forecast_shape = (25, grid.n_cells, len(PRESSURE_HPA), len(PROFILE_VARIABLES))
    if (arrays["profiles"].shape != forecast_shape or arrays["profile_norm_mask"].shape != forecast_shape
            or arrays["profile_norm_mask"].dtype != np.bool_):
        raise ValueError("Frozen forecast arrays do not match the reviewed historical Mesh-4 format.")
    frames = _frames(arrays, ISSUE)
    pressure_pa = np.asarray(PRESSURE_HPA) * 100
    # Match the archive-era humidity acceptance, using no replacement values.
    policy = parse_policy({"architecture": "hydrostatic_flow", "humidity_min_pressure_pa": 30000.})

    if output.exists() or output.is_symlink() or any(parent.is_symlink() for parent in output.parents):
        raise FileExistsError("Choose a new diagnostic output directory without symlink parents.")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with tempfile.TemporaryDirectory(prefix=".profile-pairs-", dir=output.parent) as temporary:
        stage = Path(temporary) / "verified-inputs"
        stage.mkdir()
        pairs = local_path(stage, ISSUE.strftime("%Y%m%dT%H%M%SZ") + ".pairs.jsonl.gz")
        with gzip.open(pairs, "wt", encoding="utf-8") as stream, torch.inference_mode():
            for group in _target_groups(database):
                targets, qc = screen_humidity(group, policy)
                counts["excluded_humidity_qc"] += qc["excluded_records"]
                for row in targets:
                    if row.get("group_split") != "test" or not ISSUE < utc(row["observed_at"]) <= ISSUE + timedelta(hours=72):
                        raise ValueError("Target falls outside the declared previously seen window.")
                    match = _prediction(frames, grid, row, pressure_pa, 3)
                    if match is None:
                        counts["outside_forecast_support"] += 1
                        continue
                    keys = ("observation_id", "profile_id", "provider", "observed_at", "latitude",
                            "longitude", "pressure_pa", "variable", "units")
                    item = {key: row[key] for key in keys}
                    item.update(kind="profile", issue_time=ISSUE.isoformat(), predicted=float(match[0]),
                                observed=float(row["value"]), persistence=None, climatology=None)
                    stream.write(json.dumps(item, allow_nan=False) + "\n")
                    counts["scored"] += 1
        if not counts["scored"]:
            raise ValueError("No historical profile scalars have common forecast support.")
        if (sha256(database) != fingerprint["profile_database_sha256"]
                or sha256(forecast) != release["forecast_sha256"] or sha256(manifest_path) != FORECAST_MANIFEST_SHA256
                or sha256(profile_manifest) != fingerprint["profile_dataset_sha256"]):
            raise ValueError("A historical source changed during pairing.")
        report = {
            "schema": "previously-seen-profile-pairs-1",
            "issue_time": ISSUE.isoformat(), "architecture": ARCHITECTURE,
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "forecast_manifest_sha256": FORECAST_MANIFEST_SHA256,
            "forecast_sha256": release["forecast_sha256"],
            "profile_dataset_sha256": fingerprint["profile_dataset_sha256"],
            "profile_database_sha256": fingerprint["profile_database_sha256"],
            "pairs": pairs.name, "pairs_sha256": sha256(pairs), "counts": dict(counts),
            "target_split": "test_previously_seen", "diagnostic_only": True, "scientific_acceptance": False,
            "limitations": [
                "Previously scored historical issue, no exposure of prospective targets.",
                "Profile pressure and time come from each measured scalar.",
                "All supported pairs within this issue, including pairs outside the older sampled comparison.",
                "No reconstruction of causal controls or issue mask from archive metadata.",
            ],
        }
        atomic_json(stage / "pairs.json", report)
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output appeared during historical pairing.")
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--profile-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(pack(args.forecasts, args.profile_dataset, args.output), indent=2))


if __name__ == "__main__":
    main()
