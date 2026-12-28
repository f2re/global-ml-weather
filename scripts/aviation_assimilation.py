"""AV20: four-way input withdrawal on the sealed WP direct-10 research issue."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.joint_forecast_physics import apply_forecast_physics
from global_weather.joint_monthly_verification import _climate_frame, persistence_profiles, persistence_surface
from global_weather.joint_observation_data import admitted_profiles
from global_weather.joint_observation_inference import timed_forecast, validate_history
from global_weather.joint_static import load_static
from global_weather.observation_data import NATIVE_VARIABLES, UNITS, ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256, write_arrays
from global_weather.station_climatology import StationClimatology
from global_weather.vertical import PROFILE_UNITS, PROFILE_VARIABLES
from global_weather.wind_readout import frames_for_scoring
from scripts.check_real_fields import read
from scripts.issue_real_fields import ISSUE, LEADS, PRESSURE
from scripts.prepare_qc_retraining import HOUR, START, pinned
from scripts.prepare_wind_extremes import load
from scripts.prepare_wind_reliability import device
from scripts.score_wind_extremes import verified


WP = "f264c032def5a80bb9fad455a3ef8f0693dc09091e72c02e5586fdb2f8e7d2b5"
ARMS = ("cold", "stations", "soundings", "both")
# All groups below retain the unmodified IGRA history.
GROUPS = {
    "thermal": (0, 1), "wind": (2, 3), "pressure": (4, 5),
    "no_thermal": (2, 3, 4, 5), "no_wind": (0, 1, 4, 5), "no_pressure": (0, 1, 2, 3),
    "ps": (4,), "mslp": (5,),
}
FACTORIAL = ("soundings", *GROUPS, "both")


def withdraw(arm, raw, mask, rows):
    """Validate the unmodified paired history *before* deliberate withdrawal."""
    validate_history(raw, mask, rows, ISSUE)
    if arm in GROUPS:
        keep = mask & np.isin(np.arange(len(NATIVE_VARIABLES)), GROUPS[arm])
        return np.where(keep, raw, 0), keep, rows
    if arm not in ARMS:
        raise ValueError("Unknown assimilation arm")
    keep = mask if arm in ("stations", "both") else np.zeros_like(mask)
    return np.where(keep, raw, 0), keep, rows if arm in ("soundings", "both") else []


def issue_arm(model, history, elevation, climate):
    frames, timing = timed_forecast(model, *history, ISSUE, device=model.xyz.device,
                                    horizon_hours=72, warmups=0, repeats=1)
    if any(f.lead_hours != h or f.valid_time != ISSUE + int(h)*HOUR
           for h, f in zip(LEADS, frames, strict=True)):
        raise ValueError("Incomplete forecast")
    fields = np.stack([f.profiles.cpu().numpy() for f in frames])
    masks = np.stack([f.profile_variable_mask.cpu().numpy() for f in frames])
    native = np.stack([f.native_physical.cpu().numpy() for f in frames])
    if not np.isfinite(fields[..., :5]).all() or not np.isfinite(native).all() or masks[..., 5].any():
        raise ValueError("Invalid raw prediction")
    fields, _, _ = apply_forecast_physics(fields, masks, model.grid, elevation, copy=False)
    covered = climate.monthly_counts[[f.valid_time.month-1 for f in frames]] > 0
    return fields, np.where(covered, native, np.nan), timing


def paired(obs, forecasts, normal, prior, *, expected_arms=None):
    """Compute each contrast on exactly the same target indices across all arms."""
    allowed = (set(ARMS), set(FACTORIAL)) if expected_arms is None else (set(expected_arms),)
    if (not forecasts or set(forecasts) not in allowed or {"climate", "persistence"} & forecasts.keys()
            or any(x.shape != obs.shape for x in (*forecasts.values(), normal, prior))):
        raise ValueError("Incompatible common support")
    present = np.isfinite(obs)
    common = present & np.logical_and.reduce([np.isfinite(x) for x in forecasts.values()])
    result = {"targets": int(present.sum()), "n": int(common.sum())}
    if not common.any():
        return result
    for key, ref in (("full", None), ("climate", normal), ("persistence", prior)):
        use = common if ref is None else common & np.isfinite(ref)
        values = forecasts if ref is None else {**forecasts, key: ref}
        if use.any():
            err = {k: v[use].astype(float) - obs[use].astype(float) for k, v in values.items()}
            result[key] = dict(n=int(use.sum()),
                               rmse={k: float(np.sqrt(np.mean(d*d))) for k, d in err.items()},
                               bias={k: float(d.mean()) for k, d in err.items()})
    return result


def by_time(obs, predictions, normal, prior, hours, local, units, *, expected_arms=None):
    """Bin an observation at its actual time in (h-3,h], excluding the analysis."""
    if (hours.shape != obs.shape or local.shape != obs.shape or local.dtype != bool
            or not np.all((hours > 0) & (hours <= 72))):
        raise ValueError("Invalid verification time or locality")

    def subset(use):
        return paired(obs[use], {k: x[use] for k, x in predictions.items()}, normal[use], prior[use],
                      expected_arms=expected_arms)

    return dict(**paired(obs, predictions, normal, prior, expected_arms=expected_arms), units=units,
                local=subset(local), other=subset(~local),
                by_lead={str(h): subset((hours > h-3) & (hours <= h)) for h in LEADS[1:]})


def station_scores(data, station, inputs, climate, *, expected_arms=None, issue=ISSUE):
    indices = (issue-START)//HOUR + LEADS[1:]
    obs = np.where(data.mask[indices], data.values[indices], np.nan)
    months = [(issue+int(h)*HOUR).month-1 for h in LEADS[1:]]
    normal = np.where(climate.monthly_counts[months] > 0, climate.monthly[months], np.nan)
    mask = inputs["surface_mask"]
    prior = np.broadcast_to(persistence_surface(inputs["surface"], mask), obs.shape)
    local = np.broadcast_to(mask.any(0), obs.shape)
    hours = np.broadcast_to(LEADS[1:, None], obs.shape[:2])
    return {name: by_time(obs[..., j], {k: v[1:, :, j] for k, v in station.items()},
                          normal[..., j], prior[..., j], hours, local[..., j], UNITS[j],
                          expected_arms=expected_arms)
            for j, name in enumerate(NATIVE_VARIABLES)}


def profile_scores(model, fields, common, inputs, rows, *, expected_arms=None, issue=ISSUE):
    if not rows:
        raise ValueError("No profile targets")
    grid = model.grid

    def sample(frames):
        out = []
        for i in range(0, len(rows), 8192):
            x, m = predict_profiles_batched(frames, grid, PRESSURE, rows[i:i+8192])
            out.append(np.where(m.numpy(), x.numpy(), np.nan))
        return np.concatenate(out)

    # Identical spatial weights and pressure brackets even if terrain support changed.
    predicted = {k: sample(frames_for_scoring(torch.from_numpy(v), torch.from_numpy(common), issue))
                 for k, v in fields.items()}
    normal = sample([_climate_frame(model, issue+int(h)*HOUR) for h in LEADS])
    persist = persistence_profiles(inputs)
    prior = np.array([persist.get((r["variable"], r["latitude"], r["longitude"], r["pressure_pa"]), np.nan)
                      for r in rows])
    names = np.array([r["variable"] for r in rows])
    obs = np.array([r["value"] for r in rows], float)
    hours = np.array([(utc(r["observed_at"]) - issue) / HOUR for r in rows])

    def cells(records):
        return grid.locate([r["latitude"] for r in records], [r["longitude"] for r in records])

    local = np.isin(cells(rows), cells(inputs)) if inputs else np.zeros(len(rows), bool)
    results = {}
    for j, name in enumerate(PROFILE_VARIABLES[:5]):
        use = names == name
        results[name] = by_time(obs[use], {k: x[use] for k, x in predicted.items()},
                                normal[use], prior[use], hours[use], local[use], PROFILE_UNITS[j],
                                expected_arms=expected_arms)
    return results


def wind_growth(fields, common):
    """Keep both common-support maxima and extremes outside that intersection."""
    ok = common[..., 2] & common[..., 3]
    if not ok.any((1, 2)).all():
        raise ValueError("Missing common wind coverage")
    result = {}
    for k, x in fields.items():
        speed = np.hypot(x[..., 2], x[..., 3])
        result[k] = dict(peak_ms=np.nanmax(speed, axis=(1, 2)).tolist(),
                         common_peak_ms=np.max(np.where(ok, speed, -np.inf), axis=(1, 2)).tolist(),
                         common_above_150=((speed > 150) & ok).sum((1, 2)).tolist())
    return result


def validate_receipt(receipt, checkpoint, arms):
    if (receipt["target_windows_read"] is not False or receipt["wp_manifest_sha256"] != WP
            or receipt["checkpoint_sha256"] != checkpoint or utc(receipt["issue"]) != ISSUE
            or set(receipt["arms"]) != set(arms)):
        raise ValueError("Different forecast experiment")


def run(training, additional, folder, output, factorial=False, verify_issued=None, receipt_sha=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if (verify_issued is None) != (receipt_sha is None):
        raise ValueError("Verification needs both a directory and SHA256")
    manifest = pinned(folder/"manifest.json", WP)
    if manifest["future_targets_read"] is not False or utc(manifest["issue"]) != ISSUE:
        raise ValueError("Invalid WP issue")
    for name in ("inputs.npz", "profile_inputs.json", "fields.nc"):
        verified(folder/name, manifest["files"][name])
    inputs = read_arrays(folder/"inputs.npz")
    profiles = read_json(folder/"profile_inputs.json")
    selected = device()
    model, data = load(training)
    identity = model.frozen_metadata["identity"]
    static = load_static(identity["static_path"], model.grid)
    if (model.training or selected != model.xyz.device.type
            or model.frozen_checkpoint_sha256 != manifest["checkpoint_sha256"]
            or model.grid.fingerprint != manifest["grid_fingerprint"]
            or data.profile.manifest_sha256 != manifest["profile_data_sha256"]
            or static["static_sha256"] != manifest["static_sha256"]
            or identity["norm_sha256"] != manifest["profile_norm_sha256"]
            or identity["station_climatology_sha256"] != manifest["station_norm_sha256"]
            or model.climatology.fingerprint != manifest["climate_sha256"]
            or not np.array_equal(inputs["station_latlon"], data.surface.latlon)):
        raise ValueError("Different direct-10 configuration")
    climate = StationClimatology.load(identity["station_climatology_path"])
    output.mkdir(parents=True, exist_ok=False)
    arms = FACTORIAL if factorial else ARMS
    if verify_issued is not None:
        issued = pinned(verify_issued/"issued.json", receipt_sha)
        validate_receipt(issued, model.frozen_checkpoint_sha256, arms)
        for arm in arms:
            history = withdraw(arm, inputs["surface"], inputs["surface_mask"], profiles)
            meta = issued["arms"][arm]
            if meta["station_scalars"] != int(history[1].sum()) or meta["profile_scalars"] != len(history[2]):
                raise ValueError("Changed inputs")
            verified(folder/"fields.nc" if arm == "both" else verify_issued/f"{arm}.npz", meta["sha256"])
        return score(model, data, climate, manifest, inputs, profiles, issued, receipt_sha,
                     additional, folder, verify_issued, output)
    issued = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  wp_manifest_sha256=WP, checkpoint_sha256=model.frozen_checkpoint_sha256,
                  issue=ISSUE.isoformat(), started=datetime.now(timezone.utc).isoformat(),
                  target_windows_read=False, arms={})
    for arm in arms:
        history = withdraw(arm, inputs["surface"], inputs["surface_mask"], profiles)
        meta = dict(station_scalars=int(history[1].sum()), profile_scalars=len(history[2]))
        if arm == "both":
            meta.update(sha256=manifest["files"]["fields.nc"], source="sealed_wp")
        else:
            fields, station, timing = issue_arm(model, history, static["elevation_m"], climate)
            path = output/f"{arm}.npz"
            write_arrays(path, profiles=fields, stations=station)
            meta.update(sha256=sha256(path), timing=timing)
        issued["arms"][arm] = meta
        print(arm, meta["sha256"], flush=True)
    issued["sealed"] = datetime.now(timezone.utc).isoformat()
    atomic_json(output/"issued.json", issued)
    receipt = sha256(output/"issued.json")
    print("sealed", receipt, flush=True)
    return score(model, data, climate, manifest, inputs, profiles, issued, receipt,
                 additional, folder, output, output)


def score(model, data, climate, manifest, inputs, profiles, issued, receipt, additional, folder, saved, output):
    # No verification archive is opened by the counterfactual forecaster.
    pinned(additional/"surface/dataset.json", manifest["station_data"]["dataset_sha256"])
    archive = ObservationDataset(additional/"surface")
    fields, station = {}, {}
    for arm, meta in issued["arms"].items():
        if arm == "both":
            fields[arm], station[arm] = read(verified(folder/"fields.nc", meta["sha256"]), model.grid, archive)
        else:
            a = read_arrays(verified(saved/f"{arm}.npz", meta["sha256"]))
            fields[arm], station[arm] = a["profiles"], a["stations"]
    common = np.logical_and.reduce([np.isfinite(x) for x in fields.values()])
    raw = data.profile.records(ISSUE, ISSUE+72*HOUR, split="test")
    rows = admitted_profiles(raw, len(raw), policy=model.physical_policy)
    summary = dict(issued_sha256=receipt, issue=ISSUE.isoformat(), forecast_hours=LEADS.tolist(),
                   retrospective=True, independent_issues=1, model_selection=False, scientific_acceptance=False,
                   support="Common geometric issue masks before IGRA sampling. No qualified P1.",
                   local_definition=dict(stations="same station and variable available in full history",
                                         profiles="same nearest cell as any input sounding"),
                   wind=wind_growth(fields, common),
                   stations=station_scores(archive, station, inputs, climate),
                   profiles=profile_scores(model, fields, common, profiles, rows))
    data.verify()
    model.climatology.verify_sources()
    verified(saved/"issued.json", receipt)
    atomic_json(output/"summary.json", summary)
    print("complete", sha256(output/"summary.json"), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("training", "additional", "folder", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--factorial", action="store_true", help="Retain soundings, vary station channels")
    parser.add_argument("--verify-issued", type=Path, help="Score previously sealed fields only")
    parser.add_argument("--receipt-sha", help="Pinned SHA256 of issued.json")
    run(**vars(parser.parse_args()))
