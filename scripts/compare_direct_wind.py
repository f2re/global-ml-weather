"""Execute and score the frozen Mesh-4 direct-momentum pilot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
from itertools import groupby
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.direct_wind_momentum import rollout_direct_wind
from global_weather.joint_forecast_physics import G0
from global_weather.joint_observation_inference import validate_history
from global_weather.joint_observation_training import load_frozen, normalized_history
from global_weather.pipeline.io import artifact, atomic_json, read_arrays, read_json, sha256
from global_weather.profile_layer_verification import MAX_PROFILE_ROWS, SCALAR_UNITS, _Errors, _rows
from scripts.verify_profile_scale_development import ISSUES, LEADS, PRESSURE_PA, _checkpoint_config, _issue_forecast

HEIGHT_BANDS = ("0–2", "2–5", "5–10", "10–16", "16–25", ">25")


def _height_band(phi):
    z = phi / G0 / 1000.
    if z < 0:
        return None
    return HEIGHT_BANDS[np.searchsorted((2, 5, 10, 16, 25), z, side="right") if z != 25 else 4]


def _new_forecast(model, baseline, issue, receipt, output):
    directory = baseline / issue.strftime("%Y%m%dT%H%M%SZ")
    saved = {}
    for name, field in (("inputs.npz", "surface_input_sha256"), ("profile_inputs.json", "profile_input_sha256")):
        saved[name] = artifact(directory, {"path": name, "sha256": receipt["input_provenance"][field]},
                               limit=16 * 1024**2)
    inputs = read_arrays(saved["inputs.npz"], limit=16 * 1024**2)
    records = read_json(saved["profile_inputs.json"])
    validate_history(inputs["surface"], inputs["surface_mask"], records, issue)
    surface, mask = normalized_history(model, inputs["surface"], inputs["surface_mask"], issue)
    frames, coverage = rollout_direct_wind(model, records, issue, surface, mask)
    if [frame.lead_hours for frame in frames] != LEADS:
        raise ValueError("Unexpected direct-momentum output leads.")
    values = torch.stack([frame.profiles for frame in frames])
    valid = torch.stack([frame.profile_variable_mask for frame in frames])
    valid &= (values[..., 4] >= G0 * model.terrain_elevation_m[None, :, None])[..., None]
    values, valid = values.cpu().numpy(), valid.cpu().numpy()
    np.savez_compressed(output, profiles=values, profile_variable_mask=valid, pressure_pa=PRESSURE_PA,
                        xyz=model.grid.xyz, lead_hours=LEADS)
    output_frames = [
        SimpleNamespace(valid_time=issue + timedelta(hours=lead), profiles=torch.from_numpy(value),
                        profile_variable_mask=torch.from_numpy(support),
                        profile_mask=torch.from_numpy(support[..., :5].any(-1)), wind_basis="local_enu_vector")
        for lead, value, support in zip(LEADS, values, valid, strict=True)
    ]
    return output_frames, coverage


def _wind_records(group):
    columns = defaultdict(dict)
    for index, row in enumerate(group):
        if index >= MAX_PROFILE_ROWS:
            raise ValueError("Oversized profile group in stored pairs.")
        column = columns[row.provider, row.latitude, row.longitude, row.pressure]
        if row.variable in column:
            raise ValueError("Ambiguous observed profile quantity.")
        column[row.variable] = row

    for column in columns.values():
        measured_phi = column.get("geopotential")
        band = _height_band(measured_phi.observed) if measured_phi is not None else None
        for variable in ("u", "v"):
            row = column.get(variable)
            if row is not None and "climatology" in dict(row.controls):
                yield row, band


def _score(frames, grid, path, digest, issue, accumulator):
    count_seen, count_common = 0, 0
    seen = set()
    for _, group in groupby(_rows(path, seen, Counter()), key=lambda row: row.group):
        rows = list(_wind_records(group))
        if not rows:
            continue
        count_seen += len(rows)
        observations = [{"observed_at": row.when.isoformat(), "latitude": row.latitude,
                         "longitude": row.longitude, "pressure_pa": row.pressure,
                         "variable": row.variable, "units": SCALAR_UNITS[row.variable]}
                        for row, _ in rows]
        predicted, support = predict_profiles_batched(frames, grid, PRESSURE_PA, observations)
        for (row, band), v, keep in zip(rows, predicted.tolist(), support.tolist(), strict=True):
            if not keep:
                continue
            count_common += 1
            if band is None:
                continue
            period = ("all", row.lead)
            for date in ("both", issue.isoformat()):
                for lead in period:
                    key = date, lead, band, row.variable
                    for name, value in (("current", row.predicted), ("direct", v),
                                        ("noaa", dict(row.controls)["climatology"])):
                        accumulator[key, name].add(value, row.observed)
    if seen != {issue} or sha256(path) != digest or not count_common:
        raise ValueError("Archived pairs fail issue, support or checksum validation.")
    return {"wind_pairs_baseline_noaa": count_seen, "wind_pairs_all_three": count_common}


def compare(dataset, training, baseline, pairs, output, device):
    if output.exists():
        raise FileExistsError("Choose a new experiment directory.")
    model, _ = load_frozen(dataset, training, device=device)
    config = _checkpoint_config("layer")
    identity = model.frozen_metadata["identity"]
    if model.grid.level != 4 or json.loads(json.dumps(model.frozen_metadata["config"])) != config:
        raise ValueError("This experiment requires the fixed Mesh-4 thickness-loss checkpoint.")

    provenance = {}
    candidate_frames = {}
    output.mkdir(parents=True)
    for issue in ISSUES:
        archived, receipt = _issue_forecast(baseline, issue, model.grid, identity["joint_fingerprint"],
                                            config, identity["norm_sha256"])
        if receipt["checkpoint_sha256"] != model.frozen_checkpoint_sha256:
            raise ValueError("Archive uses a different frozen checkpoint.")
        path = output / (issue.strftime("%Y%m%dT%H%M%SZ") + ".npz")
        frames, coverage = _new_forecast(model, baseline, issue, receipt, path)
        initial = archived[0]
        mask = initial.profile_variable_mask[..., 2:4]
        if not torch.equal(mask, frames[0].profile_variable_mask[..., 2:4]):
            raise ValueError("The two forecasts have different initial wind support.")
        error = (initial.profiles[..., 2:4][mask] - frames[0].profiles[..., 2:4][mask]).abs()
        if not error.numel() or error.max() > 5e-5:
            raise ValueError("Initial wind differs from the frozen baseline.")
        candidate_frames[issue] = frames
        provenance[issue.isoformat()] = {"baseline_forecast_sha256": receipt["forecast_npz_sha256"],
                                         "candidate_sha256": sha256(path),
                                         "maximum_initial_wind_difference_m_s": float(error.max()),
                                         "force_support": coverage}
    atomic_json(output / "forecast-receipt.json", {"issues": provenance, "future_targets_read": False,
                                                   "checkpoint_sha256": model.frozen_checkpoint_sha256})

    # Freeze the trajectories before using observations to calculate any score.
    manifest = read_json(pairs / "layer-metrics.json")
    inputs = {item["path"]: item for item in manifest["inputs"]}
    archived_scope = read_json(pairs / "comparison.json")["scope"]
    stats = defaultdict(_Errors)
    for issue in ISSUES:
        info = provenance[issue.isoformat()]
        source = archived_scope[issue.isoformat()]
        if source["forecast_sha256"]["layer"] != info["baseline_forecast_sha256"]:
            raise ValueError("Pair audit uses a different baseline forecast.")
        item = inputs[f"layer-{issue:%Y%m%dT%H%M%SZ}.pairs.jsonl.gz"]
        path = artifact(pairs, item, limit=64 * 1024**2)
        info["pairs_sha256"] = item["sha256"]
        info.update(_score(candidate_frames[issue], model.grid, path, item["sha256"], issue, stats))
    rows = []
    for date in ("both", *(i.isoformat() for i in ISSUES)):
        for lead in ("all", *LEADS[1:]):
            for band in HEIGHT_BANDS:
                for variable in ("u", "v"):
                    key = date, lead, band, variable
                    result = {name: stats[key, name].result()
                              for name in ("current", "direct", "noaa")}
                    rows.append({"dates": date, "lead_upper_h": lead, "height_km": band,
                                 "variable": variable, **result})
    atomic_json(output / "height-rmse.json", {
        "issues": provenance, "rows": rows, "device": str(model.xyz.device),
        "variable_unit": "m s-1", "height": "IGRA geopotential / 9.80665; 25 km included in 16–25",
        "pressure_coordinates": "scored at native measured pressure, with NOAA on common support",
        "scientific_acceptance": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "training", "baseline", "pairs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda:0", "cuda:1"), default="auto")
    compare(**vars(parser.parse_args()))
