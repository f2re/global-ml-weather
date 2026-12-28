"""WG-20261215 remaining non-overlapping windows. Do not access labels."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np

from global_weather.joint_observation_training import load_frozen
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.forecast_wind_extremes import checkpoints
from scripts.prepare_wind_extremes import PLAN as WE, admit, load, GAP
from scripts.prepare_wind_reliability import PLAN as WR, DEVELOPMENT, device, issue_controls, check_plan
from scripts.prepare_qc_retraining import pinned

PLAN = Path("experiments/measured-profile-scale/wind-guard.json")


def remainder(issues, previous):
    keep = []
    for t in sorted(issues):
        if all(abs(t-q) >= GAP for q in previous) and (not keep or t - keep[-1] >= GAP):
            keep.append(t)
    return keep


def prepare(run, previous, controls, output):
    guard, plan = read_json(PLAN), check_plan()
    pinned(WR, guard["parent_plan"])
    base = pinned(controls / "controls.json", guard["controls"])
    prior = pinned(run / "preflight.json", read_json(WE)["calendar_sha256"])
    selection = pinned(previous / "training/selection.json", plan["selection"])
    used = [utc(r["utc"]) for r in prior["selected"]["validation"]] + list(DEVELOPMENT)
    used += [utc(t) for dates in base["calendar"].values() for t in dates]
    used += [utc(r["issue"]) for r in base["missing"]]
    joint = pinned(run / "joint/dataset.json", plan["data_manifest_sha256"])
    reserved = remainder([utc(r["issue"]) for r in joint["samples"] if r["split"] == "validation"], used)
    if not reserved:
        raise ValueError("No reserve.")
    output.mkdir(exist_ok=False)
    dev = device()
    info = dict(plan=sha256(PLAN), calendar=[t.isoformat() for t in reserved], device=dev,
                source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                targets_read=False, files={})
    atomic_json(output / "reserve.json", info)
    print("reserve", info, flush=True)
    loaded = checkpoints(previous / "training", selection)
    heads = {k: loaded[k, "best"].to(dev) for k in ("wind", "events")}
    model, data = load(run)
    dates, info["missing"] = admit(data, reserved, model.physical_policy)
    print("loaded WE", len(dates), flush=True)
    control, other = load_frozen(run / "joint", run / "control")
    if (control.frozen_checkpoint_sha256 != plan["checkpoint_sha256"] or data.fingerprint != other.fingerprint
            or control.grid.fingerprint != model.grid.fingerprint or control.physical_policy != model.physical_policy):
        raise ValueError("Wrong control")
    info["accepted"] = [t.isoformat() for t in dates]
    for issue in dates:
        forecast = issue_controls(model, control, heads, data, issue)
        path = output / issue.strftime("%Y%m%dT%H%M%SZ.npz")
        np.savez(path, **forecast)
        info["files"][path.name] = sha256(path)
        print("forecast", issue, flush=True)
    data.verify()
    atomic_json(output / "controls.json", info)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("run", "previous", "controls", "output"):
        parser.add_argument(arg, type=Path)
    prepare(**vars(parser.parse_args()))
