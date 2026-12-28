"""Issue frozen WR controls before opening calibration and audit labels."""
from argparse import ArgumentParser
from datetime import timedelta
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.joint_observation_inference import timed_forecast, validate_history
from global_weather.joint_observation_training import load_frozen
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.station_extreme_heads import features
from global_weather.wind_readout import AXIS, G0, grid_features, trajectory
from scripts.forecast_wind_extremes import checkpoints
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_extremes import PLAN as PARENT, admit, load, select
from scripts.verify_profile_scale_development import ISSUES as DEVELOPMENT

PLAN = Path("experiments/measured-profile-scale/wind-reliability.json")


def check_plan():
    plan = read_json(PLAN)
    pinned(PARENT, plan["parent_plan"])
    return plan


def device():
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        return "cpu"
    if torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        raise RuntimeError("Insufficient available VRAM")
    torch.cuda.set_per_process_memory_fraction(3.5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    return "cuda"


def seasonal_basis(z, when):
    # Latitude harmonics times annual and semiannual cycles, dimensionless.
    t = 2 * np.pi * ((when.timetuple().tm_yday - 1) + when.hour / 24) / 365.25
    period = np.array([1., np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t)])
    return (np.polynomial.legendre.legvander(z, 3)[..., None] * period).reshape(-1, 20)


def train_mean(data, dates, policy):
    x, y = [], []
    for issue in dates:
        if issue.year not in (2023, 2024) or issue + timedelta(hours=72) >= utc("2025-01-01T00:00:00Z"):
            raise ValueError("Mean outside train")
        rows = data.sample(issue, limit=2000, target_limit=4000, policy=policy)[-1]
        for r in rows:
            if r["variable"] == "v" and r["pressure_pa"] <= 5000:
                if r["units"] != "m s-1" or not issue < utc(r["observed_at"]) <= issue + timedelta(hours=72):
                    raise ValueError("Wrong train window or units.")
                x.append(seasonal_basis(np.sin(np.deg2rad(r["latitude"])), utc(r["observed_at"]))[0])
                y.append(r["value"])
    if not y or not np.isfinite(y).all():
        raise ValueError("No usable stratospheric wind.")
    x = np.stack(x)
    beta = np.linalg.solve(x.T @ x + len(x) * .05 * np.eye(x.shape[1]), x.T @ np.array(y))
    return dict(coeff=beta.tolist(), count=len(y))


def upper_mean(grid, issue, coeff):
    return np.stack([seasonal_basis(grid.xyz[:, 2], issue + timedelta(hours=3*i)) @ coeff
                     for i in range(25)]).astype(np.float32)


def blend(we, control, seasonal, wk, ws):
    if min(wk, ws) < 0 or wk + ws > 1:
        raise ValueError("Require convex mixture.")
    alpha = np.clip((10000. - AXIS) / 5000., 0., 1.).astype(np.float32)
    new = we.copy()
    v = we[..., 1]
    k = np.where(np.isfinite(control[..., 1]), control[..., 1], v)
    new[..., 1] = v + alpha * (wk * (k - v) + ws * (seasonal[..., None] - v))
    return new


def terrain_mask(frames, model):
    valid = torch.stack([f.profile_variable_mask[..., 2:5].all(-1) &
                         (f.profiles[..., 4] >= G0 * model.terrain_elevation_m[:, None]) for f in frames])
    return valid.cpu().numpy()


@torch.inference_mode()
def issue_controls(model, control, heads, data, issue):
    raw, valid, inputs = data.forecast_history(issue, limit=2000, policy=model.physical_policy)
    validate_history(raw, valid, inputs, issue)
    kframes, _ = timed_forecast(control, raw, valid, inputs, issue, horizon_hours=72,
                               device=control.xyz.device, warmups=0, repeats=1)
    k = torch.stack([f.profiles[..., 2:4] for f in kframes]).cpu().numpy()
    kmask = terrain_mask(kframes, control)
    del kframes
    rows = list(trajectory(model, issue, raw, valid, inputs))
    uv = [r + model.std[:, 2:4] * heads["wind"](grid_features(model, f, state, r))
          for f, _, r, state in rows]
    base = torch.stack([f.native_physical for f, *_ in rows[1:]])
    x = features(raw, valid, base.cpu().numpy(), data.surface.latlon,
                 model.surface_monthly.cpu().numpy(), model.surface_scales.cpu().numpy(), issue)
    _, logits = heads["events"](torch.from_numpy(x).to(base.device), base, model.surface_scales)
    result = dict(we=torch.stack(uv).cpu().numpy(), control=k, kmask=kmask,
                  wmask=terrain_mask([f for f, *_ in rows], model), raw=raw, valid=valid,
                  old=logits[..., 2].sigmoid().cpu().numpy())
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite forecast.")
    return result


def prepare(run, previous, output):
    plan = check_plan()
    output.mkdir(exist_ok=False)
    dev = device()
    print("device", dev, flush=True)
    cache = pinned(previous / "cache/manifest.json", plan["we_manifest"])
    selection = pinned(previous / "training/selection.json", plan["selection"])
    if selection["identity"]["cache"] != plan["we_manifest"]:
        raise ValueError("Incorrect WE lineage")
    loaded = checkpoints(previous / "training", selection)
    heads = {k: loaded[k, "best"].to(dev) for k in ("wind", "events")}
    prior = pinned(run / "preflight.json", read_json(PARENT)["calendar_sha256"])
    pinned(run / "control.json", plan["config_sha256"])
    model, data = load(run)
    print("loaded WE", flush=True)
    control, other = load_frozen(run / "joint", run / "control")
    if (control.frozen_checkpoint_sha256 != plan["checkpoint_sha256"] or data.fingerprint != other.fingerprint
            or control.grid.fingerprint != model.grid.fingerprint or control.physical_policy != model.physical_policy
            or control.frozen_metadata["identity"]["station_climatology_sha256"] != plan["normalization_sha256"]):
        raise ValueError("Control metadata differs")
    validation = list(map(utc, cache["issues"]["validation"]))
    exclude = validation + [utc(x["utc"]) for x in prior["selected"]["validation"]] + list(DEVELOPMENT)
    audit, missing = admit(data, select(data.issues("validation"), exclude, 32), model.physical_policy)
    calendar = {"validation": validation, "audit": audit}
    meta = dict(calendar={k: [t.isoformat() for t in dates] for k, dates in calendar.items()},
                missing=missing, plan=sha256(PLAN), source=subprocess.check_output(["git", "rev-parse", "HEAD"],
                text=True).strip(), device=dev, files={}, audit_targets_read=False)
    atomic_json(output / "calendar.json", meta)
    print("calendar", len(validation), len(audit), missing, flush=True)
    meta["seasonal"] = train_mean(data, list(map(utc, cache["issues"]["train"])), model.physical_policy)
    for split, dates in calendar.items():
        for i, issue in enumerate(dates, 1):
            out = issue_controls(model, control, heads, data, issue)
            file = output / issue.strftime("%Y%m%dT%H%M%SZ.npz")
            np.savez(file, **out)
            meta["files"][file.name] = sha256(file)
            print(split, i, len(dates), issue, flush=True)
    data.verify()
    model.normalization.verify_sources()
    model.climatology.verify_sources()
    atomic_json(output / "controls.json", meta)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "previous", "output"):
        parser.add_argument(key, type=Path)
    prepare(**vars(parser.parse_args()))
