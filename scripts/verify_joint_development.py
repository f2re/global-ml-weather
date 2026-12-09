"""Forecast first, then check a fixed station-temperature candidate on development."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.joint_monthly_verification import persistence_surface
from global_weather.joint_observation_inference import validate_history
from global_weather.joint_observation_training import load_frozen, normalized_history
from global_weather.observations import utc
from global_weather.pipeline.io import artifact, atomic_json, local_path, read_arrays, read_json, sha256
from global_weather.profile_physics import screen_humidity


PILOT_SOURCE = "fc27a65acae11867349a5d0cbc15328659556023"
PILOT_WEIGHT = "f25bfc7d12fc165bd9833d522380a08961d4703b5aac8198e87bf7d20d2e0beb"
DEVELOPMENT_ISSUES = tuple(utc(f"2025-{month}-15T00:00:00Z") for month in ("01", "04", "07", "10"))
LEADS = np.arange(3, 73, 3)
CHECK_LEADS = (24, 48, 72)
FORECAST_BYTE_LIMIT = 16 * 1024**2


def _asof_model(dataset_path, training, device):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if revision != PILOT_SOURCE or subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True,
    ).strip():
        raise ValueError("Run from the exact joint-physical pilot source checkout.")
    if read_json(local_path(training, "best.json"))["sha256"] != PILOT_WEIGHT:
        raise ValueError("The preregistered checkpoint is required.")
    model, dataset = load_frozen(dataset_path, training, device=device)
    if (model.frozen_checkpoint_sha256 != PILOT_WEIGHT or model.grid.level != 8
            or model.frozen_metadata["config"]["rollout_hours"] != 72):
        raise ValueError("The preregistered Mesh-8 pilot weight and 72-hour lineage are required.")
    if not set(DEVELOPMENT_ISSUES) <= set(dataset.issues("validation")):
        raise ValueError("The prescribed releases must all belong to the development validation archive.")
    return model, dataset


def _rollout(model, history, mask, profiles, issue):
    x, m = normalized_history(model, history, mask, issue)
    x, m = x.to(model.xyz.device), m.to(model.xyz.device)
    predictions = []
    state = None
    for start in range(0, 72, 6):
        if state is None:
            frames = model(profiles, issue, surface_inputs=x, surface_mask=m, horizon_hours=6)
        else:
            frames = model([], issue, start_lead=start, horizon_hours=start + 6, initial_state=state)
        if [frame.lead_hours for frame in frames] != [start, start + 3, start + 6]:
            raise ValueError("Incomplete 6-hour segment.")
        for frame in frames[1:]:
            if frame.profiles.shape != (model.grid.n_cells, 37, 6):
                raise ValueError("The forecast pressure grid or vertical axes changed.")
            if not torch.isfinite(frame.profiles[..., :5]).all():
                raise ValueError("Nonfinite physical pressure-level forecast.")
            predictions.append(frame.native_physical.cpu().numpy())
        state = model._final_state
        del frame, frames
    predictions = np.stack(predictions)
    if (predictions.shape != (len(LEADS), history.shape[1], 6)
            or not np.isfinite(predictions).all() or np.any(predictions[..., :2] <= 0)
            or np.any(predictions[..., 1] > predictions[..., 0])
            or np.any(predictions[..., 4:] <= 0)):
        raise ValueError("The station-native forecast left its physical domain.")
    return predictions


@torch.inference_mode()
def forecast(dataset_path, training, output, device):
    model, dataset = _asof_model(dataset_path, training, device)
    output.mkdir(parents=True, exist_ok=False)
    issue_names = [issue.isoformat() for issue in DEVELOPMENT_ISSUES]
    limit = model.frozen_metadata["config"]["max_records_per_window"]
    first, stop = model.frozen_metadata["identity"]["station_climatology_provenance"]["native_rows"]
    train_months = np.array([(dataset.surface_start + timedelta(hours=hour)).month - 1
                             for hour in range(first, stop)])
    train_mask = dataset.surface.mask[first:stop, :, 0]
    climate_support = np.stack([train_mask[train_months == month].any(axis=0)
                                for month in range(12)])
    temperature_climate = model.surface_monthly[..., 0].cpu().numpy()
    forecasts, persistence, climatology, support = [], [], [], []
    for issue in DEVELOPMENT_ISSUES:
        history, mask, profiles = dataset.forecast_history(issue, limit)
        validate_history(history, mask, profiles, issue)
        profiles, _ = screen_humidity(profiles, model.physical_policy)
        if not profiles:
            raise ValueError("Development issue lacks admitted profile input after QC.")
        print(f"Forecasting {issue.isoformat()} with {int(mask.sum())} surface and {len(profiles)} profile scalars.",
              flush=True)
        forecasts.append(_rollout(model, history, mask, profiles, issue))
        persistence.append(persistence_surface(history, mask))
        months = [(issue + timedelta(hours=int(lead))).month - 1 for lead in LEADS]
        climatology.append(np.where(climate_support[months], temperature_climate[months], np.nan))
        support.append({"surface_inputs": int(mask.sum()), "profile_inputs": len(profiles)})
    dataset.verify()
    result = output / "forecast.npz"
    np.savez_compressed(result, forecast=forecasts, persistence=persistence, climatology=climatology, leads=LEADS)
    atomic_json(output / "forecast.json", {
        "schema": "joint-development-temperature-forecast-1",
        "source_revision": PILOT_SOURCE, "checkpoint_sha256": PILOT_WEIGHT,
        "protocol_sha256": sha256(Path(__file__)), "dataset": dataset.fingerprint,
        "issue_times_utc": issue_names, "input_support": support,
        "forecast_sha256": sha256(result), "forecast_device": str(model.xyz.device),
        "torch_peak_reserved_bytes": (torch.cuda.max_memory_reserved(model.xyz.device)
                                      if model.xyz.device.type == "cuda" else None),
        "target_windows_queried": False, "scientific_acceptance": False,
    })


def _metrics(prediction, target):
    error = prediction.astype(np.float64) - target
    return {"count": int(error.size), "rmse_k": float(np.sqrt(np.mean(error**2))),
            "mae_k": float(np.mean(np.abs(error))), "bias_k": float(np.mean(error))}


def score_temperature(forecast_values, persistence, climatology, target, target_mask):
    """A fixed causal blend selected on two releases, then scored on two other releases."""
    shape = target.shape
    if (len(shape) != 3 or shape[:2] != (4, 3) or forecast_values.shape != (*shape, 2)
            or persistence.shape != (4, shape[2]) or climatology.shape != shape
            or target_mask.shape != shape or target_mask.dtype != np.bool_):
        raise ValueError("Development series require 4 issues, 3 leads and consistent station counts.")
    neural = forecast_values[..., 0]
    latest = np.broadcast_to(persistence[:, None, :], shape)
    # Hold the neural dewpoint fixed and preserve the temperature/dewpoint order.
    blend = np.maximum((neural + latest) / 2.0, forecast_values[..., 1])
    candidates = {"neural": neural, "half_persistence": blend,
                  "persistence": latest, "train_climatology": climatology}
    common = target_mask & np.isfinite(target)
    for values in candidates.values():
        common &= np.isfinite(values)
    if not common.any(axis=2).all():
        raise ValueError("Common score support is missing for an issue and lead.")

    def measures(issue_slice, lead):
        selected = common[issue_slice, lead]
        observed = target[issue_slice, lead][selected]
        return {key: _metrics(values[issue_slice, lead][selected], observed)
                for key, values in candidates.items()}

    selection = measures(slice(0, 2), slice(None))
    chosen = min(("neural", "half_persistence"), key=lambda key: selection[key]["rmse_k"])
    check = measures(slice(2, 4), slice(None))
    return {
        "selection": selection, "selected_variant": chosen,
        "check": check,
        "by_lead": {str(lead): measures(slice(2, 4), index) for index, lead in enumerate(CHECK_LEADS)},
        "check_by_issue": {DEVELOPMENT_ISSUES[index].isoformat(): measures(slice(index, index + 1), slice(None))
                           for index in (2, 3)},
        "common_counts_by_issue_lead": common.sum(axis=-1).tolist(),
        "observed_counts_by_issue_lead": target_mask.sum(axis=-1).tolist(),
    }


def score(dataset_path, training, output, forecast_protocol_sha256=None):
    protocol = sha256(Path(__file__))
    receipt = read_json(local_path(output, "forecast.json"))
    result = output / "scores.json"
    if result.exists():
        raise FileExistsError("Development comparison already exists.")
    if (receipt.get("schema") != "joint-development-temperature-forecast-1"
            or receipt.get("checkpoint_sha256") != PILOT_WEIGHT
            or receipt.get("source_revision") != PILOT_SOURCE
            or receipt.get("protocol_sha256") != (forecast_protocol_sha256 or protocol)
            or receipt.get("issue_times_utc") != [issue.isoformat() for issue in DEVELOPMENT_ISSUES]
            or receipt.get("target_windows_queried", receipt.get("future_targets_read")) is not False):
        raise ValueError("Frozen development forecasts or their protocol changed.")
    source = artifact(output, {"path": "forecast.npz", "sha256": receipt["forecast_sha256"]},
                      limit=FORECAST_BYTE_LIMIT)
    arrays = read_arrays(source, limit=FORECAST_BYTE_LIMIT)
    if not np.array_equal(arrays["leads"], LEADS):
        raise ValueError("Station forecast leads differ.")
    _, dataset = _asof_model(dataset_path, training, "cpu")
    if receipt.get("dataset") != dataset.fingerprint:
        raise ValueError("Forecast and score datasets differ.")
    indices = np.array(CHECK_LEADS) // 3 - 1
    target, masks = [], []
    for issue in DEVELOPMENT_ISSUES:
        # Reuse the guarded archive operator, after forecast closure and only for
        # the declared validation releases. Profiles are not scored by this script.
        _, _, native, native_mask, _, _ = dataset.sample(issue, limit=1)
        target.append(native[indices, :, 0])
        masks.append(native_mask[indices, :, 0])
    metrics = score_temperature(arrays["forecast"][:, indices, :, :2],
                                arrays["persistence"][..., 0],
                                arrays["climatology"][:, indices],
                                np.asarray(target), np.asarray(masks))
    dataset.verify()
    if receipt["forecast_sha256"] != sha256(source):
        raise ValueError("Forecast arrays changed during scoring.")
    atomic_json(result, {"forecast_sha256": receipt["forecast_sha256"], "lead_hours": list(CHECK_LEADS),
                         "forecast_protocol_sha256": receipt["protocol_sha256"], "score_protocol_sha256": protocol,
                         "scientific_acceptance": False, **metrics})
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("forecast", "score"))
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--training", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda:0"))
    parser.add_argument("--forecast-protocol-sha256", help="Expected hash of a separately frozen forecast script.")
    args = parser.parse_args()
    if args.mode == "forecast" and args.forecast_protocol_sha256 is not None:
        parser.error("--forecast-protocol-sha256 is for scoring a prior forecast")
    torch.set_num_threads(8)
    if args.mode == "forecast":
        forecast(args.dataset, args.training, args.output, args.device)
    else:
        score(args.dataset, args.training, args.output, args.forecast_protocol_sha256)


if __name__ == "__main__":
    main()
