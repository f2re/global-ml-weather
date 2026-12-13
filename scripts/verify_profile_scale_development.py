"""Compare the two scale-pilot forecasts on common observed profiles."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import timedelta
import gzip
from itertools import groupby, islice
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.grid import build_grid
from global_weather.joint_monthly_verification import _climate_frame, persistence_profiles
from global_weather.joint_observation_data import _validate_issue
from global_weather.joint_observation_training import _config
from global_weather.observations import utc
from global_weather.pipeline.io import artifact, atomic_json, local_path, read_arrays, read_json, sha256
from global_weather.profile_layer_verification import MAX_PROFILE_ROWS, verify_pairs
from global_weather.profile_physics import parse_policy, screen_humidity
from global_weather.seasonal_climatology import SeasonalClimatology
from global_weather.vertical import PRESSURE_HPA, PROFILE_UNITS, PROFILE_VARIABLES

ISSUES = tuple(map(utc, ("2025-08-10T00:00:00Z", "2025-11-21T00:00:00Z")))
TRAINING_REVISION = "6d993be0ad168dacf174d87530c4f8b55374d4a8"
LEADS = list(range(0, 73, 3))
PRESSURE_PA = np.asarray(PRESSURE_HPA) * 100
VARIANTS = ("control", "layer")
CONFIG_ROOT = Path(__file__).resolve().parents[1] / "experiments" / "measured-profile-scale"


def _checkpoint_config(variant):
    config = read_json(CONFIG_ROOT / f"{variant}.json")
    config["experiment_id"] += "-batched"
    config["physical_policy"]["batched_profile_operator"] = True
    return json.loads(json.dumps(_config(config)))


def _issue_forecast(root, issue, grid, fingerprint, config, norm_sha,
                    training_revision=TRAINING_REVISION, forecast_revision=None):
    directory = local_path(root, issue.strftime("%Y%m%dT%H%M%SZ"))
    receipt = read_json(local_path(directory, "completion.json"))
    identity = receipt["identity"]
    if (receipt["schema"] != "joint-observation-research-forecast-1"
            or utc(receipt["issue_time"]) != issue or receipt["lead_hours"] != LEADS
            or receipt["profile_variables"] != list(PROFILE_VARIABLES)
            or receipt["profile_units"] != list(PROFILE_UNITS)
            or receipt["pressure_pa"] != PRESSURE_PA.tolist()
            or receipt["source_revision"] != (forecast_revision or training_revision)
            or identity["commit"] != training_revision
            or identity["joint_fingerprint"] != fingerprint
            or identity["norm_sha256"] != norm_sha
            or receipt["checkpoint_config"] != config or identity["config"] != config
            or receipt["grid_fingerprint"] != grid.fingerprint
            or receipt["future_targets_read"] is not False
            or identity["experiment_id"] != config["experiment_id"]
            or receipt["mesh_level"] != 4):
        raise ValueError("Development forecast metadata differs from the fixed protocol.")
    forecast = artifact(directory, {"path": "forecast.npz", "sha256": receipt["forecast_npz_sha256"]},
                        limit=256 * 1024**2)
    arrays = read_arrays(forecast, limit=256 * 1024**2)
    fields, mask = arrays["profiles"], arrays["profile_variable_mask"]
    if (fields.shape != (25, grid.n_cells, 37, 6) or mask.shape != fields.shape or mask.dtype != np.bool_
            or not np.array_equal(arrays["xyz"], grid.xyz) or not np.array_equal(arrays["pressure_pa"], PRESSURE_PA)
            or not np.array_equal(arrays["lead_hours"], LEADS)):
        raise ValueError("Development forecast geometry differs.")
    frames = [SimpleNamespace(valid_time=issue + timedelta(hours=lead), profiles=torch.from_numpy(field),
                              profile_mask=torch.from_numpy(mask[i, ..., :5].any(-1)),
                              profile_variable_mask=torch.from_numpy(mask[i]), wind_basis="local_enu_vector")
              for i, (lead, field) in enumerate(zip(LEADS, fields))]
    return frames, receipt


def _verification_issues(issues, split, fingerprint, selection):
    if split not in ("validation", "test") or (split == "test" and not issues):
        raise ValueError("An archive test requires an explicit list of test issues.")
    selected = tuple(sorted(map(utc, issues))) if issues else ISSUES
    boundaries = {name: tuple(map(utc, bounds)) for name, bounds in fingerprint["boundaries_utc"].items()}
    minimum_spacing = timedelta(hours=84)
    for issue in selected:
        if _validate_issue(issue, 72, boundaries=boundaries)[1] != split:
            raise ValueError("The forecast issue is outside the declared verification split.")
        if any(abs(issue - prior) < minimum_spacing for prior in selection):
            raise ValueError("An audit window overlaps the validation used to choose epochs.")
    if any(right - left < minimum_spacing for left, right in zip(selected, selected[1:])):
        raise ValueError("Verification windows must not overlap.")
    return selected


def _reference_rows(database, issue, split):
    query = ("SELECT record FROM records WHERE split=? AND observed>? AND observed<=? "
             "ORDER BY observed,json_extract(record,'$.profile_id'),id")
    window = (split, issue.isoformat(), (issue + timedelta(hours=72)).isoformat())
    groups = ("validation", "val") if split == "validation" else ("test",)
    policy = parse_policy({"architecture": "hydrostatic_flow", "humidity_min_pressure_pa": 30000.})
    for _, group in groupby(
        (json.loads(raw) for (raw,) in database.execute(query, window)),
        key=lambda row: (row["observed_at"], row["profile_id"]),
    ):
        part = list(islice(group, MAX_PROFILE_ROWS + 1))
        if len(part) > MAX_PROFILE_ROWS:
            raise ValueError("A verification observation group exceeds its declared bound.")
        rows, _ = screen_humidity(part, policy)
        if rows:
            if any(row.get("group_split") not in groups for row in rows):
                raise ValueError("Target record has inconsistent split provenance.")
            yield rows


def score(control, layer, dataset, preflight, climatology, output, *,
          control_config=None, layer_config=None, training_revision=None, layer_forecast_revision=None,
          forecast_revision=None, issues=None, split="validation"):
    explicit = (control_config, layer_config, training_revision)
    if any(value is not None for value in explicit):
        if any(value is None for value in explicit):
            raise ValueError("Explicit verification requires both configs and the exact training revision.")
        config_paths = dict(zip(VARIANTS, explicit[:2], strict=True))
        configs = {name: json.loads(json.dumps(_config(read_json(path))))
                   for name, path in config_paths.items()}
    else:
        training_revision = TRAINING_REVISION
        config_paths = {name: CONFIG_ROOT / f"{name}.json" for name in VARIANTS}
        configs = {name: _checkpoint_config(name) for name in VARIANTS}
    if output.exists() or output.is_symlink():
        raise FileExistsError("A new paired forecast output is required.")
    manifest = read_json(local_path(dataset, "dataset.json"))
    evidence = read_json(preflight)
    if (evidence["status"] != "structural_pass"
            or evidence["manifest_sha256"]["joint"] != sha256(dataset / "dataset.json")
            or evidence["manifest_sha256"]["config"] != sha256(config_paths["control"])):
        raise ValueError("The fixed development selection failed its structural check.")
    selection = [utc(row["utc"]) for row in evidence["selected"]["validation"]]
    fingerprint = manifest["fingerprint"]
    issues = _verification_issues(issues, split, fingerprint, selection)
    database = artifact(Path(manifest["profile_root"]), {
        "path": "observations.sqlite", "sha256": fingerprint["profile_database_sha256"],
    })
    grid = build_grid(4)
    climate = SeasonalClimatology(climatology, grid=grid)
    climate_model = SimpleNamespace(climatology=climate)
    roots = dict(zip(VARIANTS, (control, layer)))
    forecast_revisions = {"control": forecast_revision or training_revision,
                          "layer": layer_forecast_revision or forecast_revision or training_revision}
    scope = {}
    checkpoints = {}
    norm_sha = evidence["manifest_sha256"]["norm"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".matched-profiles-", dir=output.parent) as temporary:
        stage = Path(temporary) / "profile-check"
        stage.mkdir()
        with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection, torch.inference_mode():
            for issue in issues:
                forecasts = {
                    name: _issue_forecast(root, issue, grid, fingerprint, configs[name], norm_sha,
                                          training_revision, forecast_revisions[name])
                    for name, root in roots.items()
                }
                controls = {}
                surface_inputs = {}
                replay = {}
                for name, (_, receipt) in forecasts.items():
                    ref = (receipt["checkpoint_sha256"], receipt["checkpoint_epoch"])
                    if checkpoints.setdefault(name, ref) != ref:
                        raise ValueError("A variant must use the same frozen checkpoint for both issues.")
                    if receipt["identity"]["climatology_sha256"] != climate.fingerprint:
                        raise ValueError("Seasonal control differs from the frozen NOAA climatology.")
                    issue_dir = local_path(roots[name], issue.strftime("%Y%m%dT%H%M%SZ"))
                    controls[name] = artifact(issue_dir, {
                        "path": "profile_inputs.json", "sha256": receipt["input_provenance"]["profile_input_sha256"],
                    }, limit=16 * 1024**2)
                    surface_inputs[name] = receipt["input_provenance"]["surface_input_sha256"]
                    replay[name] = receipt["input_provenance"].get("replay_surface")
                    artifact(issue_dir, {"path": "inputs.npz", "sha256": surface_inputs[name]}, limit=16 * 1024**2)
                if sha256(controls["control"]) != sha256(controls["layer"]):
                    raise ValueError("Both variants must receive identical causal profile inputs.")
                if surface_inputs["control"] != surface_inputs["layer"] or replay["control"] != replay["layer"]:
                    raise ValueError("Both variants must receive identical causal surface inputs.")
                history = read_json(controls["control"])
                if any(not (issue - timedelta(hours=12) < utc(row["observed_at"]) <= issue
                            and utc(row["available_at"]) <= issue) for row in history):
                    raise ValueError("Persistence input falls outside causal initialization history.")
                persistence = persistence_profiles(history)
                last_time = None
                n_measured = n_shared = 0
                with ExitStack() as stack:
                    writers = {name: stack.enter_context(gzip.open(
                        stage / f"{name}-{issue:%Y%m%dT%H%M%SZ}.pairs.jsonl.gz", "wt", encoding="utf-8",
                    )) for name in VARIANTS}
                    for rows in _reference_rows(connection, issue, split):
                        predictions = {name: predict_profiles_batched(frames, grid, PRESSURE_PA, rows)
                                       for name, (frames, _) in forecasts.items()}
                        common = predictions["control"][1] & predictions["layer"][1]
                        n_measured += len(rows)
                        n_shared += int(common.sum())
                        if not common.any():
                            continue
                        when = utc(rows[0]["observed_at"])
                        if when != last_time:
                            climate_frame = _climate_frame(climate_model, when)
                            last_time = when
                        ltm, ltm_mask = predict_profiles_batched([climate_frame], grid, PRESSURE_PA, rows)
                        for index in np.flatnonzero(common.numpy()):
                            row = rows[index]
                            keys = ("observation_id", "profile_id", "provider", "observed_at",
                                    "latitude", "longitude", "pressure_pa", "variable", "units")
                            pair = {key: row[key] for key in keys}
                            pair.update(kind="profile", issue_time=issue.isoformat(), observed=row["value"])
                            key = tuple(row[k] for k in ("variable", "latitude", "longitude", "pressure_pa"))
                            if key in persistence:
                                pair["persistence"] = persistence[key]
                            if ltm_mask[index]:
                                pair["climatology"] = float(ltm[index])
                            for name in VARIANTS:
                                writers[name].write(json.dumps(
                                    dict(pair, predicted=float(predictions[name][0][index])), allow_nan=False,
                                ) + "\n")
                if not n_shared:
                    raise ValueError("No forecast-observation pairs shared by both experiments.")
                scope[issue.isoformat()] = {
                    "qc_admitted_measurements": n_measured, "common_pairs": n_shared,
                    "forecast_sha256": {name: receipt["forecast_npz_sha256"] for name, (_, receipt) in forecasts.items()},
                    "checkpoint_sha256": {name: receipt["checkpoint_sha256"] for name, (_, receipt) in forecasts.items()},
                    "profile_input_sha256": sha256(controls["control"]), "surface_input_sha256": surface_inputs["control"],
                    "replay_surface": replay["control"],
                }
        climate.verify_sources()
        if sha256(database) != fingerprint["profile_database_sha256"]:
            raise ValueError("Profile database changed during matching.")
        for name in VARIANTS:
            artifacts = list(sorted(stage.glob(f"{name}-*.pairs.jsonl.gz")))
            summary = verify_pairs(artifacts)
            for item in summary["inputs"]:
                item["path"] = Path(item["path"]).name
            atomic_json(stage / f"{name}-metrics.json", summary)
        atomic_json(stage / "comparison.json", {
            "scope": scope, "dataset_sha256": sha256(dataset / "dataset.json"),
            "preflight_sha256": sha256(preflight), "training_revision": training_revision,
            "protocol_config_sha256": {name: sha256(path) for name, path in config_paths.items()},
            "forecast_revisions": forecast_revisions, "target_split": split,
            "forecast_mask": "common geometric research issuance support",
            "controls": {"persistence": "last causal initial measurement at identical position and pressure",
                         "climatology": "NOAA interpolated 1991–2020 monthly climate with its own support"},
            "climatology_sha256": climate.fingerprint,
            "diagnostic_only": True, "scientific_acceptance": False,
        })
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output appeared during paired profile verification.")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "layer", "dataset", "preflight", "climatology", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--control-config", type=Path)
    parser.add_argument("--layer-config", type=Path)
    parser.add_argument("--training-revision")
    parser.add_argument("--layer-forecast-revision")
    parser.add_argument("--forecast-revision")
    parser.add_argument("--issue", dest="issues", action="append")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    score(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
