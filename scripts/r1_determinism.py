"""R1 determinism probe: separate run-to-run CUDA nondeterminism from the horizon effect."""
import argparse
from pathlib import Path

import numpy as np

from global_weather.joint_observation_inference import timed_forecast
from global_weather.pipeline.io import read_arrays, read_json
from scripts.aviation_assimilation import WP, withdraw
from scripts.issue_real_fields import ISSUE
from scripts.prepare_qc_retraining import HOUR, pinned
from scripts.prepare_wind_extremes import load
from scripts.prepare_wind_reliability import device
from scripts.score_wind_extremes import verified


def run_arm(model, arm, inputs, profiles, horizon):
    history = withdraw(arm, inputs["surface"], inputs["surface_mask"], profiles)
    frames, _ = timed_forecast(model, history[0], history[1], history[2], ISSUE,
                               horizon_hours=horizon, device=model.xyz.device,
                               warmups=0, repeats=1)
    leads = range(0, horizon + 1, 3)
    if len(frames) != len(leads) or any(
            f.lead_hours != lead or f.valid_time != ISSUE + lead * HOUR
            for f, lead in zip(frames, leads, strict=True)):
        raise ValueError("Incomplete determinism probe")
    raw = np.stack([f.profiles.cpu().numpy() for f in frames])
    masks = np.stack([f.profile_variable_mask.cpu().numpy() for f in frames])
    if (raw.shape != (len(leads), model.grid.n_cells, 37, 6) or masks.shape != raw.shape
            or masks.dtype != bool or masks[..., 5].any() or not masks[..., :5].all()
            or not np.isfinite(raw[..., :5]).all()):
        raise ValueError("Invalid raw determinism fields")
    return raw


NAMES = ("temperature", "specific_humidity", "u", "v", "geopotential")


def diff_per_var(a, b):
    if (a.ndim != 4 or b.ndim != 4 or a.shape[1:] != b.shape[1:]
            or min(len(a), len(b)) < 2 or a.shape[-1] != 6 or not a.size):
        raise ValueError("Incompatible probe fields")
    out = {}
    for lead in (0, 1):
        row = {}
        for j, name in enumerate(NAMES):
            x = a[lead][..., j].astype(np.float64)
            y = b[lead][..., j].astype(np.float64)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Nonfinite " + name)
            row[name] = float(np.max(np.abs(x - y)))
        out[f"lead{lead * 3}"] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "wp"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    device()
    model, data = load(args.run)
    wm = pinned(args.wp / "manifest.json", WP)
    inputs = read_arrays(verified(args.wp / "inputs.npz", wm["files"]["inputs.npz"]))
    profiles = read_json(verified(args.wp / "profile_inputs.json", wm["files"]["profile_inputs.json"]))
    if (model.training or model.frozen_checkpoint_sha256 != wm["checkpoint_sha256"]
            or model.grid.fingerprint != wm["grid_fingerprint"]
            or not np.array_equal(inputs["station_latlon"], data.surface.latlon)):
        raise ValueError("Determinism probe trajectory changed")
    result = {}
    for arm in ("cold", "both"):
        a = run_arm(model, arm, inputs, profiles, 3)
        b = run_arm(model, arm, inputs, profiles, 3)
        c = run_arm(model, arm, inputs, profiles, 72)
        result[arm] = {
            "h3_run1_vs_run2": diff_per_var(a, b),
            "h3_vs_h72": diff_per_var(a, c),
        }
        print(arm, flush=True)
        for key, val in result[arm].items():
            print(" ", key, {lead: {n: f"{d:.3e}" for n, d in row.items()}
                             for lead, row in val.items()}, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
