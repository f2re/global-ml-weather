"""Inspect the default joint +72 h development issues without reading target values."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import timedelta
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np

from global_weather.joint_observation_data import (
    HOUR,
    SCHEMA,
    JointObservationDataset,
    _archive_boundaries,
    _validate_issue,
    common_windows,
)
from global_weather.joint_observation_training import _config, supported_issues
from global_weather.observation_data import NATIVE_VARIABLES, campaign_bounds
from global_weather.observations import utc
from global_weather.pipeline.io import read_json, sha256
from global_weather.profile_normalization import load_normalization
from global_weather.profile_training import VARIABLES, bounded_records

CAMPAIGN = "extended_2023_2026"
DEVELOPMENT_SPLITS = ("train", "validation")
PROFILE_METADATA = """
    SELECT id, observed, variable, json_extract(record, '$.pressure_pa')
    FROM records WHERE split = ? AND observed > ? AND observed <= ?
"""


class FrozenIssueIndex:
    """Expose the exact issue accessor needed by the production selector."""

    issues = JointObservationDataset.issues

    def __init__(self, joint, profile_root):
        start, train_end, validation_end, archive_end, _ = campaign_bounds(CAMPAIGN)
        self.surface_start = start
        self.boundaries = _archive_boundaries(joint["boundaries"], start, archive_end)
        if (self.boundaries["train"] != (start, train_end)
                or self.boundaries["validation"] != (train_end, validation_end)):
            raise ValueError("Pilot precheck only admits the frozen development train and validation intervals.")
        self.samples = common_windows(72, joint["issue_stride_hours"], boundaries=self.boundaries,
                                      archive_start=start)
        if self.samples != joint["samples"]:
            raise ValueError("Frozen joint issue index differs from the production calendar.")
        self.profile = SimpleNamespace(root=profile_root)


def profile_support(database, split, issue, config, norms):
    limit = config["max_records_per_window"]
    policy = config["physical_policy"]

    def retained_metadata(start, end, *, causal=False, segmented=False, record_limit=limit):
        query = PROFILE_METADATA
        args = [split, start.isoformat(), end.isoformat()]
        if causal:
            query += " AND available <= ?"
            args.append(issue.isoformat())
        query += " ORDER BY observed, id"
        rows = [
            {"observation_id": identity, "observed_at": observed,
             "variable": VARIABLES[variable], "pressure_pa": pressure}
            for identity, observed, variable, pressure in database.execute(query, args)
        ]
        # Production bounds the sample before humidity screening.
        sampled = bounded_records(
            rows,
            record_limit,
            segment_origin=issue if segmented else None,
            segment_hours=6 if segmented else None,
        )
        return rows, sampled

    _, inputs = retained_metadata(issue - timedelta(hours=12), issue, causal=True)
    raw_targets, targets = retained_metadata(
        issue, issue + timedelta(hours=72), segmented=True,
        record_limit=config.get("max_profile_targets_per_window", limit),
    )
    admitted_inputs = np.zeros(len(VARIABLES), dtype=int)
    possible_targets = np.zeros((12, len(VARIABLES)), dtype=int)
    sampled_targets = np.zeros(12, dtype=int)
    raw_per_segment = np.zeros(12, dtype=int)

    for row in inputs:
        variable = VARIABLES.index(row["variable"])
        pressure = row["pressure_pa"]
        if (policy["humidity_qc"] and variable == 1 and pressure < policy["humidity_min_pressure_pa"]):
            continue
        if bool(norms.at(variable, pressure)[2]):
            admitted_inputs[variable] += 1

    for row in raw_targets:
        elapsed = utc(row["observed_at"]) - issue
        segment = (elapsed - timedelta(microseconds=1)) // timedelta(hours=6)
        raw_per_segment[segment] += 1

    for row in targets:
        variable = VARIABLES.index(row["variable"])
        pressure = row["pressure_pa"]
        elapsed = utc(row["observed_at"]) - issue
        segment = (elapsed - timedelta(microseconds=1)) // timedelta(hours=6)
        sampled_targets[segment] += 1
        if (policy["humidity_qc"] and variable == 1 and pressure < policy["humidity_min_pressure_pa"]):
            continue
        if bool(norms.at(variable, pressure)[2]):
            possible_targets[segment, variable] += 1

    return admitted_inputs, possible_targets, sampled_targets, raw_per_segment


def inspect(dataset_path, norm_path, config_path):
    files = {"joint": dataset_path / "dataset.json", "norm": norm_path, "config": config_path}
    joint = read_json(files["joint"])
    config = _config(read_json(files["config"]))
    if (joint.get("schema") != SCHEMA or joint.get("data_kind") != "real"
            or joint.get("input_hours") != 12 or config["rollout_hours"] != 72
            or joint.get("horizon_hours") != 72 or joint.get("lead_hours") != list(range(3, 73, 3))):
        raise ValueError("Precheck requires the frozen 12 h input and +72 h pilot calendar.")

    surface_root = Path(joint["surface_root"])
    profile_root = Path(joint["profile_root"])
    files["surface"] = surface_root / "dataset.json"
    files["profile"] = profile_root / "dataset.json"
    surface = read_json(files["surface"])
    profile = read_json(files["profile"])
    norms = load_normalization(read_json(files["norm"]))
    hashes = {key: sha256(path) for key, path in files.items()}
    if (surface.get("campaign") != CAMPAIGN or profile.get("campaign") != CAMPAIGN
            or surface.get("variables") != list(NATIVE_VARIABLES)):
        raise ValueError("Precheck requires the staged extended development campaign.")
    expected_norm = {"dataset_manifest_sha256": hashes["profile"],
                     **{key: profile[key] for key in ("database_sha256", "source_sha256", "admission_sha256")}}
    if norms.payload["source_identity"] != expected_norm:
        raise ValueError("GraphCast source identity differs from staged profile metadata.")

    index = FrozenIssueIndex(joint, profile_root)
    _, _, validation_end, _, hours = campaign_bounds(CAMPAIGN)
    archive_file = surface_root / "hourly.npz"
    profile_db = profile_root / "observations.sqlite"
    if any(path.is_symlink() or not path.is_file() for path in (archive_file, profile_db)):
        raise ValueError("Staged support artifacts must be local regular files.")
    with np.load(archive_file, allow_pickle=False) as archive:
        mask = archive["mask"]
        available = archive["available_seconds"]
    shape = (hours, len(surface["stations"]), len(NATIVE_VARIABLES))
    if (mask.shape != shape or available.shape != shape or mask.dtype != np.bool_
            or available.dtype.kind not in "iu"):
        raise ValueError("Staged surface mask or availability shapes differ.")
    validation_end_hour = (validation_end - index.surface_start) // HOUR
    # The bin ending at the boundary can contain sub-hour data from the last
    # development day. The guarded issue windows never reach that bin.
    if mask[validation_end_hour + 1:].any():
        raise ValueError("Prepared pilot surface mask extends beyond development.")

    selected = {split: supported_issues(index, split, config[f"max_{split}_issues"], 72)
                for split in DEVELOPMENT_SPLITS}
    output = {split: [] for split in DEVELOPMENT_SPLITS}
    risks = []
    with closing(sqlite3.connect(profile_db.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        for split in DEVELOPMENT_SPLITS:
            if not selected[split]:
                risks.append({"split": split, "reason": "no_selected_issues"})
            for issue in selected[split]:
                _, frozen_split, hour = _validate_issue(issue, 72, boundaries=index.boundaries,
                                                        archive_start=index.surface_start)
                if frozen_split != split:
                    raise ValueError("Selected pilot issue is outside its frozen development split.")
                issue_utc = issue.isoformat().replace("+00:00", "Z")
                history = slice(hour - 11, hour + 1)
                causal_surface = (mask[history] & (available[history] <= hour * 3600)).sum(axis=(0, 1))
                target_hours = hour + np.asarray(joint["lead_hours"])
                surface_targets = mask[target_hours].reshape(12, 2, shape[1], shape[2]).sum(axis=(1, 2))
                profile_inputs, profile_targets, profile_sampled, profile_raw_targets = profile_support(
                    database, split, issue, config, norms
                )

                output[split].append({
                    "utc": issue_utc,
                    "surface_inputs_by_channel": causal_surface.tolist(),
                    "profile_possible_inputs_by_channel": profile_inputs.tolist(),
                    "surface_targets_per_6h_segment": surface_targets.tolist(),
                    "profile_raw_targets_per_6h_segment": profile_raw_targets.tolist(),
                    "profile_metadata_targets_per_6h_segment": profile_sampled.tolist(),
                    "profile_possible_targets_per_6h_segment": profile_targets.tolist(),
                })

                def risk(reason, **details):
                    risks.append({"split": split, "utc": issue_utc, "reason": reason, **details})

                if not causal_surface.any():
                    risk("no_causal_surface_history")
                if not profile_inputs.any():
                    risk("no_potential_profile_history")
                if split == "train":
                    empty_segments = np.flatnonzero(~surface_targets.any(axis=1))
                    if empty_segments.size:
                        risk("empty_surface_training_segment", end_leads_hours=((empty_segments + 1) * 6).tolist())
                elif not surface_targets.any() or not profile_targets.any():
                    risk("validation_missing_branch_support")
                starved_profile = np.flatnonzero((profile_raw_targets > 0) & (profile_sampled == 0))
                if starved_profile.size:
                    risk("profile_segment_starved_by_limit",
                         end_leads_hours=((starved_profile + 1) * 6).tolist())
                no_possible_profile = np.flatnonzero((profile_sampled > 0) & ~profile_targets.any(axis=1))
                if no_possible_profile.size:
                    risk("profile_segments_without_potential_target",
                         end_leads_hours=((no_possible_profile + 1) * 6).tolist())

    for key, names in (("surface_targets_per_6h_segment", NATIVE_VARIABLES),
                       ("profile_possible_targets_per_6h_segment", VARIABLES)):
        included = np.zeros(len(names), dtype=bool)
        for issue_report in output["train"]:
            included |= np.asarray(issue_report[key]).any(axis=0)
        missing = [name for name, present in zip(names, included) if not present]
        if missing:
            risks.append({"split": "train", "reason": "training_channels_without_target_support", "channels": missing})
    return {
        "schema": "joint-pilot-mask-precheck-1",
        "status": "structural_risk" if risks else "structural_pass",
        "selection": "default_joint_supported_issues",
        "manifest_sha256": hashes,
        "declared_payload_sha256": {"surface_hourly": surface["hourly_sha256"],
                                    "profile_database": profile["database_sha256"]},
        "surface_channels": list(NATIVE_VARIABLES),
        "profile_channels": list(VARIABLES),
        "segment_end_leads_hours": list(range(6, 73, 6)),
        "selected": output,
        "risks": risks,
        "scope": "development masks and profile metadata only; profile counts are upper bounds before "
                 "value-dependent QC and observation operators; gradients and payload digests require runtime checks",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "norm", "config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    report = inspect(args.dataset, args.norm, args.config)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return 2 if report["risks"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
