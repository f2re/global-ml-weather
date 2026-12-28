"""R1: reproduce the sealed direct-10 issue of 2026-01-20T06:00Z at +3 h and compare full arrays."""
import argparse
import csv
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.io import netcdf_file

from global_weather.grid import build_grid, latlon
from global_weather.joint_forecast_physics import apply_forecast_physics
from global_weather.joint_observation_inference import timed_forecast
from global_weather.joint_observation_training import _joint_source_hashes
from global_weather.joint_static import load_static
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256, write_arrays
from scripts.aviation_assimilation import ARMS, WP, validate_receipt, wind_growth, withdraw
from scripts.check_real_fields import native
from scripts.issue_real_fields import ISSUE, LEADS, PRESSURE
from scripts.prepare_qc_retraining import HOUR, pinned
from scripts.prepare_wind_extremes import PLAN, load
from scripts.prepare_wind_reliability import device
from scripts.score_wind_extremes import verified

VARIABLES = {"temperature": 0, "specific_humidity": 1, "u": 2, "v": 3, "geopotential": 4}
UNITS = {"temperature": "K", "specific_humidity": "kg kg-1", "u": "m s-1", "v": "m s-1",
         "geopotential": "m2 s-2"}
EPS32 = 2.0 ** -23
K_FACTOR = 8
SCALES = {"temperature": 350.0, "specific_humidity": 0.05, "u": 200.0, "v": 200.0,
          "geopotential": 5.0e5}
TOL = {name: K_FACTOR * EPS32 * scale for name, scale in SCALES.items()}
TOL_PEAK = 2.0 * K_FACTOR * EPS32 * SCALES["u"]
REFERENCE_PEAKS = {"cold": {0: 15.528528, 3: 35.068676}, "both": {0: 15.528528, 3: 65.015160}}
READ_ORDER = []
ASSIM_RECEIPT = "f72e68901470af59599329ce2448e5ad74c9e24327df89c4b76ded76ff6f51bb"


def now():
    return datetime.now(timezone.utc).isoformat()


def log(work, name, **fields):
    row = dict(utc=now(), event=name, **fields)
    with (work / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def opened(path, purpose):
    READ_ORDER.append(dict(utc=now(), path=str(path), purpose=purpose))


def identity_phase(run, wp, assim, work):
    plan = read_json(PLAN)
    opened(PLAN, "passport")
    pinned(run / "joint/dataset.json", plan["data_manifest_sha256"])
    opened(run / "joint/dataset.json", "pinned dataset manifest")
    config = pinned(run / "direct.json", plan["config_sha256"])
    opened(run / "direct.json", "pinned direct config")
    best = read_json(run / "direct/best.json")
    opened(run / "direct/best.json", "best checkpoint reference")
    if best["epoch"] != 10 or best["sha256"] != plan["checkpoint_sha256"]:
        raise ValueError("Different frozen direct trajectory.")
    complete = read_json(run / "direct/complete.json")
    opened(run / "direct/complete.json", "completion identity")
    ident = complete["identity"]
    expected_sources = ident["joint_source_sha256"]
    current_sources = _joint_source_hashes(config)
    source_check = {name: dict(expected=expected_sources.get(name),
                               current=current_sources.get(name),
                               match=expected_sources.get(name) == current_sources.get(name))
                    for name in sorted(set(expected_sources) | set(current_sources))}
    if not all(row["match"] for row in source_check.values()):
        raise ValueError("Transferred revision differs from frozen identity sources.")
    wm = pinned(wp / "manifest.json", WP)
    opened(wp / "manifest.json", "WP manifest")
    if (wm["future_targets_read"] is not False or utc(wm["issue"]) != ISSUE
            or wm["checkpoint_sha256"] != plan["checkpoint_sha256"]):
        raise ValueError("Wrong WP trajectory.")
    verified(wp / "inputs.npz", wm["files"]["inputs.npz"])
    verified(wp / "profile_inputs.json", wm["files"]["profile_inputs.json"])
    opened(wp / "inputs.npz", "WP surface inputs")
    opened(wp / "profile_inputs.json", "WP profile inputs")
    ai = pinned(assim / "issued.json", ASSIM_RECEIPT)
    opened(assim / "issued.json", "assimilation receipt metadata")
    validate_receipt(ai, plan["checkpoint_sha256"], ARMS)
    if ai["arms"]["both"]["sha256"] != wm["files"]["fields.nc"]:
        raise ValueError("Wrong reference field for both")
    cold_sha = ai["arms"]["cold"]["sha256"]
    archive_telemetry = wm["telemetry"]
    current_environment = dict(
        python=platform.python_version(), torch=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        precision="float32")
    same_environment = bool(
        archive_telemetry["device"] == "cuda:0" and current_environment["cuda_available"]
        and archive_telemetry["torch_version"] == current_environment["torch"]
        and archive_telemetry["python_version"] == current_environment["python"]
        and archive_telemetry["precision"] == current_environment["precision"]
        and archive_telemetry["device_name"] == current_environment["gpu"])
    load_info = dict(
        schema="r1-load-v1", utc=now(), plan_sha256=sha256(PLAN),
        data_manifest_sha256=plan["data_manifest_sha256"],
        config_sha256=plan["config_sha256"], checkpoint_sha256=plan["checkpoint_sha256"],
        best_epoch=best["epoch"], git_sha_plan=plan["git_sha"], identity_commit=ident["commit"],
        joint_source_files=len(source_check), joint_source_check=source_check,
        wp_manifest_sha256=WP,
        wp_files={k: wm["files"][k] for k in ("inputs.npz", "profile_inputs.json", "fields.nc")},
        assim_cold_sha256=cold_sha,
        assim_receipt=dict(issue=ai["issue"], sealed=ai["sealed"],
                           target_windows_read=ai["target_windows_read"]),
        archive_environment=archive_telemetry, current_environment=current_environment,
        same_environment=same_environment,
        tolerance=dict(
            rule=("same numerical environment: bitwise equality expected, pass criterion "
                  "max_abs_diff == 0; different environment: float32 eps-based tolerance "
                  "K*eps32*a_priori_scale with K=8"),
            eps32=EPS32, k_factor=K_FACTOR, scales_a_priori=SCALES,
            per_variable=TOL, peak_ms=TOL_PEAK,
            note="Scales are a priori physical bounds, not derived from any comparison result."),
        read_order=READ_ORDER)
    atomic_json(work / "load.json", load_info)
    log(work, "identity_phase_done", same_environment=same_environment,
        source_files=len(source_check))
    return load_info, wm, cold_sha


def forecast_phase(run, wp, work, wm):
    selected = device()
    arms = {}
    for arm in ("cold", "both"):
        model, data = load(run)
        opened(run, "fresh model load for arm " + arm)
        mid = model.frozen_metadata["identity"]
        static = load_static(mid["static_path"], model.grid)
        opened(mid["static_path"], "static terrain")
        inputs = read_arrays(wp / "inputs.npz")
        profiles = read_json(wp / "profile_inputs.json")
        if (model.training or selected != model.xyz.device.type
                or model.frozen_checkpoint_sha256 != wm["checkpoint_sha256"]
                or model.grid.fingerprint != wm["grid_fingerprint"]
                or data.profile.manifest_sha256 != wm["profile_data_sha256"]
                or static["static_sha256"] != mid["static_fingerprint"]
                or static["static_sha256"] != wm["static_sha256"]
                or mid["norm_sha256"] != wm["profile_norm_sha256"]
                or mid["station_climatology_sha256"] != wm["station_norm_sha256"]
                or model.climatology.fingerprint != wm["climate_sha256"]
                or not np.array_equal(inputs["station_latlon"], data.surface.latlon)):
            raise ValueError("Different direct-10 configuration for arm " + arm)
        history = withdraw(arm, inputs["surface"], inputs["surface_mask"], profiles)
        frames, timing = timed_forecast(model, history[0], history[1], history[2], ISSUE,
                                        horizon_hours=3, device=model.xyz.device,
                                        warmups=0, repeats=1)
        if [f.lead_hours for f in frames] != [0, 3] or any(
                f.valid_time != ISSUE + h * HOUR for h, f in zip((0, 3), frames, strict=True)):
            raise ValueError("Incomplete 3-hour forecast for arm " + arm)
        fields_raw = np.stack([f.profiles.cpu().numpy() for f in frames])
        masks_raw = np.stack([f.profile_variable_mask.cpu().numpy() for f in frames])
        if not np.isfinite(fields_raw[..., :5]).all() or masks_raw[..., 5].any():
            raise ValueError("Unexpected raw prediction for arm " + arm)
        raw_path = work / f"raw_{arm}.npz"
        write_arrays(raw_path, profiles=fields_raw, masks=masks_raw)
        fields_post, masks_post, physics = apply_forecast_physics(
            fields_raw, masks_raw, model.grid, static["elevation_m"], copy=False)
        post_path = work / f"fields_{arm}.npz"
        write_arrays(post_path, profiles=fields_post, masks=masks_post)
        peaks = wind_growth({arm: fields_post}, masks_post)[arm]["peak_ms"]
        arms[arm] = dict(
            station_scalars=int(history[1].sum()), profile_scalars=len(history[2]),
            raw_sha256=sha256(raw_path), post_sha256=sha256(post_path),
            peaks_ms={0: peaks[0], 3: peaks[1]}, timing=timing, physics=physics)
        log(work, "arm_done", arm=arm, raw_sha256=arms[arm]["raw_sha256"],
            post_sha256=arms[arm]["post_sha256"], peaks_ms=arms[arm]["peaks_ms"])
        del model, data
    issued = dict(
        schema="r1-replay-v1", issue=ISSUE.isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sealed=now(), target_windows_read=False, future_targets_read=False,
        horizon_hours=3, warmups=0, repeats=1,
        state_note="fresh model load per arm; JointObservationModel.forward resets "
                   "_surface_history in finally, so the model carries no state between calls",
        arms=arms, read_order=READ_ORDER + [dict(utc=now(), path="seal",
                                                 purpose="forecast sealed before any reference read")])
    atomic_json(work / "issued.json", issued)
    seal = {name: sha256(work / name) for name in
            ("issued.json", "raw_cold.npz", "fields_cold.npz", "raw_both.npz", "fields_both.npz")}
    atomic_json(work / "seal.json", seal)
    log(work, "sealed", seal=seal)
    return issued, seal


def compare_field(o, om, r, rm, name, arm, lead, same_environment):
    """Compare valid (cell, level) pairs. NetCDF byte masks are integer indices in NumPy."""
    if o.ndim != 2 or o.shape != r.shape or o.shape != om.shape or o.shape != rm.shape:
        raise ValueError("Incompatible profile shapes")
    for values, mask in ((o, om), (r, rm)):
        if (values.dtype != np.float32 or not np.isin(mask, (0, 1)).all()
                or not np.array_equal(mask, np.isfinite(values)) or np.isinf(values).any()):
            raise ValueError("Invalid issued values or mask")
    common = om.astype(bool) & rm.astype(bool)
    if not common.any():
        raise ValueError("No common profile support")
    x, y = o[common], r[common]
    diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
    pairs = np.flatnonzero(common)
    worst = np.unravel_index(pairs[diff.argmax()], o.shape)
    mismatch = om != rm
    unequal = x.view(np.uint32) != y.view(np.uint32)
    first = mismatch.copy()
    first[common] = unequal
    first_cell, first_level = np.argwhere(first)[0] if first.any() else (-1, -1)
    bitwise = not first.any()
    above = int((diff > TOL[name]).sum())
    within = not mismatch.any() and above == 0
    return dict(
        arm=arm, lead_hours=lead, variable=name, units=UNITS[name],
        n_compared=diff.size, mask_mismatch=int(mismatch.sum()),
        max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()),
        n_above_tol=above, tolerance=TOL[name], bitwise=bitwise,
        within_tolerance=within,
        **{"pass": bitwise if same_environment else within},
        pass_d5=bitwise if arm == "cold" and lead == 0 else within,
        first_cell=int(first_cell), first_level=int(first_level),
        max_cell=int(worst[0]), max_level=int(worst[1]))


def compare_phase(work, wp, assim, load_info, wm, cold_sha):
    seal = read_json(work / "seal.json")
    for name in ("issued.json", "raw_cold.npz", "raw_both.npz", "fields_cold.npz", "fields_both.npz"):
        if sha256(work / name) != seal[name]:
            raise ValueError("Sealed forecast file changed before comparison: " + name)
    issued = read_json(work / "issued.json")
    if (utc(issued["issue"]) != ISSUE or issued["horizon_hours"] != 3
            or issued["target_windows_read"] is not False or issued["future_targets_read"] is not False
            or set(issued["arms"]) != {"cold", "both"}):
        raise ValueError("Wrong replay issue")
    for arm, record in issued["arms"].items():
        if (record["raw_sha256"] != seal[f"raw_{arm}.npz"]
                or record["post_sha256"] != seal[f"fields_{arm}.npz"]):
            raise ValueError("Replay receipt disagrees with seal")
    grid = build_grid(4)
    if grid.fingerprint != wm["grid_fingerprint"]:
        raise ValueError("Wrong Mesh")
    ll = latlon(grid.xyz)
    cold = read_arrays(verified(assim / "cold.npz", cold_sha))
    opened(assim / "cold.npz", "reference cold profiles after seal")
    cold_profiles = cold["profiles"]
    if cold_profiles.shape != (25, grid.n_cells, 37, 6):
        raise ValueError("Wrong cold archive shape")
    verified(wp / "fields.nc", wm["files"]["fields.nc"])
    opened(wp / "fields.nc", "reference both fields after seal")
    both = {}
    with netcdf_file(wp / "fields.nc", "r", mmap=False) as nc:
        for key, expected in (("time", LEADS), ("lead_hours", LEADS), ("pressure", PRESSURE),
                              ("latitude", ll[:, 0]), ("longitude", ll[:, 1])):
            if not np.array_equal(nc.variables[key][:], expected):
                raise ValueError("Wrong coordinate " + key)
        if (nc.grid_fingerprint.decode() != grid.fingerprint
                or nc.checkpoint_sha256.decode() != wm["checkpoint_sha256"]
                or utc(nc.issue_time.decode()) != ISSUE):
            raise ValueError("Wrong NetCDF metadata")
        for name in list(VARIABLES) + ["omega", "wind_speed"]:
            both[name] = native(nc, name, (25, grid.n_cells, 37))
            both[name + "_mask"] = nc.variables[name + "_mask"][:].astype(bool)
    post_physics = {}
    for arm in ("cold", "both"):
        omega = cold_profiles[..., 5] if arm == "cold" else both["omega"]
        post_physics[arm] = dict(
            omega_finite_lead0=int(np.isfinite(omega[0]).sum()),
            omega_finite_lead3=int(np.isfinite(omega[1]).sum()),
            note="raw omega is unsupervised (mask all False before physics); finite archive "
                 "omega proves the archive stores post-physics fields")
    rows = []
    peaks_rows = []
    for arm in ("cold", "both"):
        sealed = read_arrays(work / f"fields_{arm}.npz")
        ours = sealed["profiles"]
        omasks = sealed["masks"]
        if ours.shape != (2, grid.n_cells, 37, 6) or omasks.shape != ours.shape or omasks.dtype != bool:
            raise ValueError("Invalid replay dimensions or masks")
        for lead_idx, lead_h in ((0, 0), (1, 3)):
            for name, j in VARIABLES.items():
                o = ours[lead_idx][..., j]
                om = omasks[lead_idx][..., j]
                if arm == "cold":
                    r = cold_profiles[lead_idx][..., j]
                    rm = np.isfinite(r)
                else:
                    r = both[name][lead_idx]
                    rm = both[name + "_mask"][lead_idx]
                row = compare_field(o, om, r, rm, name, arm, lead_h, load_info["same_environment"])
                lat, lon = ll[row["max_cell"]]
                rows.append(dict(row, max_lat=float(lat), max_lon=float(lon)))
            if arm == "cold":
                speed = np.hypot(cold_profiles[lead_idx][..., 2],
                                 cold_profiles[lead_idx][..., 3]).astype(np.float64)
            else:
                speed = np.hypot(both["u"][lead_idx], both["v"][lead_idx]).astype(np.float64)
            ref_peak = float(np.nanmax(speed))
            ours_peak = float(np.nanmax(np.hypot(ours[lead_idx][..., 2],
                                                 ours[lead_idx][..., 3]).astype(np.float64)))
            task_ref = REFERENCE_PEAKS[arm][lead_h]
            peaks_rows.append(dict(
                arm=arm, lead_hours=lead_h, recomputed_peak_ms=ours_peak,
                archive_peak_ms=ref_peak, task_reference_peak_ms=task_ref,
                diff_vs_archive=ours_peak - ref_peak, diff_vs_task=ours_peak - task_ref,
                tolerance=TOL_PEAK,
                pass_archive=(ours_peak == ref_peak) if load_info["same_environment"]
                else abs(ours_peak - ref_peak) <= TOL_PEAK,
                pass_d5=(ours_peak == ref_peak) if arm == "cold" and lead_h == 0
                else abs(ours_peak - ref_peak) <= TOL_PEAK,
                pass_task=abs(ours_peak - task_ref) <= 5e-7))
    with (work / "replay-diff.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (work / "peaks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(peaks_rows[0]))
        w.writeheader()
        w.writerows(peaks_rows)
    metrics = dict(
        schema="r1-metrics-v1", utc=now(), issue=ISSUE.isoformat(),
        same_environment=load_info["same_environment"],
        pass_criterion=("bitwise (max_abs_diff == 0)" if load_info["same_environment"]
                        else "float32 eps-based tolerance"),
        post_physics_confirmation=post_physics,
        comparisons=rows, peaks=peaks_rows,
        passed_strict=all(row["pass"] for row in rows) and all(
            row["pass_archive"] and row["pass_task"] for row in peaks_rows),
        passed_d5=all(row["pass_d5"] for row in rows) and all(
            row["pass_d5"] and row["pass_task"] for row in peaks_rows),
        scientific_acceptance=False, operational=False)
    atomic_json(work / "metrics.json", metrics)
    log(work, "compare_done", rows=len(rows))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-only", action="store_true",
                        help="Rescore a copy of the sealed 20261222T031010Z-73b6d2a R1 files")
    for key in ("run", "wp", "assim", "work"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    protected = ["metrics.json", "peaks.csv", "replay-diff.csv", "events.jsonl"]
    if not args.compare_only:
        protected.extend(["issued.json", "seal.json", "load.json"])
    for name in protected:
        if (args.work / name).exists():
            raise FileExistsError(args.work / name)
    READ_ORDER.clear()
    log(args.work, "start", run=str(args.run), wp=str(args.wp), assim=str(args.assim))
    if args.compare_only:
        verified(args.work / "seal.json", "c4e1f257fa2c7fc8d53ae5a956a490219e8b2566f45bfc73801148cd9fe2dc60")
        load_info = pinned(args.work / "load.json", "b5f91c558d874a45cd48f114057a985d9fbc38cc6b65e17738c21faad093b299")
        wm = pinned(args.wp / "manifest.json", WP)
        receipt = pinned(args.assim / "issued.json", ASSIM_RECEIPT)
        validate_receipt(receipt, wm["checkpoint_sha256"], ARMS)
        cold_sha = receipt["arms"]["cold"]["sha256"]
    else:
        load_info, wm, cold_sha = identity_phase(args.run, args.wp, args.assim, args.work)
        forecast_phase(args.run, args.wp, args.work, wm)
    metrics = compare_phase(args.work, args.wp, args.assim, load_info, wm, cold_sha)
    log(args.work, "done", passed_strict=metrics["passed_strict"], passed_d5=metrics["passed_d5"])
    if not metrics["passed_d5"]:
        raise SystemExit("R1 failed the d5 comparison")


if __name__ == "__main__":
    main()
