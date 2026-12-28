"""Freeze validation-selected and final checkpoints, then issue and score the declared replay."""
import argparse
import math
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.joint_observation_data import _validate_issue
from global_weather.joint_observation_inference import ReplaySurfaceHistory, save_issue
from global_weather.joint_observation_training import _restore_joint_checkpoint
from global_weather.joint_static import load_static
from global_weather.observation_data import ObservationDataset
from global_weather.observation_training import checkpoint_path
from global_weather.pipeline.io import read_json, atomic_json, sha256, read_arrays
from scripts.prepare_qc_retraining import ISSUES, START, pinned
from scripts.verify_profile_scale_development import score

VARIANTS = ("control", "direct")
REPLAY_SHA = "b99cf41ffd5d6275e7437392e6a85e3e8b2e0a1c2b5ef6d84a8a4952e9eb5a28"
SURFACE_SHA = "a3887bb5ff101aef56372196f89a423721260c332d8a57167ff478dac85c2d72"


def stage_inputs(data, output):
    """Run separately from inference. Keep only the causal 12-hour input windows."""
    for folder, digest in (("surface", SURFACE_SHA), ("replay", REPLAY_SHA)):
        pinned(data / folder / "dataset.json", digest)
    archive = ObservationDataset(data / "replay")
    frozen = ObservationDataset(data / "surface")
    replay = ReplaySurfaceHistory(archive, frozen, START)
    if archive.manifest["storage_role"] != "replay_hourly" or archive.manifest["stations"] != frozen.manifest["stations"]:
        raise ValueError("Unexpected replay or station axis.")
    output.mkdir(exist_ok=False)
    for issue in ISSUES:
        values, mask = replay.history(issue)
        path = output / issue.strftime("%Y%m%dT%H%M%SZ.npz")
        np.savez_compressed(path, surface=values, surface_mask=mask, station_latlon=frozen.latlon)
        atomic_json(path.with_suffix(".json"), dict(replay.provenance, issue=issue.isoformat(), history_sha256=sha256(path)))
    replay.verify()


class CausalHistory:
    def __init__(self, directory, issue, stations):
        self.path = directory / issue.strftime("%Y%m%dT%H%M%SZ.npz")
        self.provenance = read_json(self.path.with_suffix(".json"))
        self.stations = stations

    def history(self, issue):
        if (self.provenance["issue"] != issue.isoformat() or self.provenance["dataset_sha256"] != REPLAY_SHA
                or sha256(self.path) != self.provenance["history_sha256"]):
            raise ValueError("Different history or issue.")
        arrays = read_arrays(self.path)
        if not np.array_equal(arrays["station_latlon"], self.stations):
            raise ValueError("Different station order.")
        return arrays["surface"], arrays["surface_mask"]


def select(training):
    complete = read_json(training / "complete.json")
    best = read_json(training / "best.json")
    last = read_json(training / "latest.json")
    if last["epoch"] != 10 or complete["best_epoch"] != best["epoch"]:
        raise ValueError("Incomplete ten-epoch run.")
    losses = []
    for epoch in range(1, 11):
        metrics = read_json(training / f"epoch-{epoch:04d}" / "metrics.json")
        if (metrics["epoch"] != epoch or metrics["validation"]["issues"] != 16
                or not math.isfinite(metrics["validation"]["joint"])
                or not metrics["nonzero_gradients"] or not all(metrics["nonzero_gradients"].values())
                or min(metrics["profile_target_counts"] + metrics["native_target_counts"]) <= 0):
            raise ValueError("Missing causal training support.")
        losses.append(metrics["validation"]["joint"])
    if best["epoch"] != 1 + losses.index(min(losses)):
        raise ValueError("Selected epoch differs from minimum validation loss.")
    for ref in (last, best):
        checkpoint_path(training, ref)
    return {"final": last, "validation": best, "loss": losses}


def forecast(run, data, output, variant, ref, revision):
    training = run / variant
    complete = read_json(training / "complete.json")
    identity = complete["identity"]
    state = torch.load(checkpoint_path(training, ref), map_location="cpu", weights_only=True)
    if state["epoch"] != ref["epoch"] or identity["rollout_hours"] != 72:
        raise ValueError("Unexpected epoch or horizon.")
    model, joint = _restore_joint_checkpoint(run / "joint", identity, state, ref["sha256"], device="cpu")
    static = load_static(identity["static_path"], model.grid)
    if static["static_sha256"] != identity["static_fingerprint"]:
        raise ValueError("Wrong terrain.")
    for issue in ISSUES:
        if _validate_issue(issue, 72, boundaries=joint.boundaries)[1] != "test":
            raise ValueError("Not a guarded test issue.")
        dest = output / issue.strftime("%Y%m%dT%H%M%SZ")
        print(variant, ref["epoch"], issue, flush=True)
        save_issue(joint, model, model.frozen_metadata, ref["sha256"], issue, dest, horizon_hours=72,
                   warmups=0, repeats=1, spacing=10, source_revision=revision, static_fields=static,
                   replay_surface=CausalHistory(data, issue, joint.surface.latlon))
    joint.verify()


def evaluate(run, data, output):
    torch.set_num_threads(4)
    if (run / "status").read_text().strip() != "trained":
        raise ValueError("Both runs must have completed before scoring.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    refs = {name: select(run / name) for name in VARIANTS}
    config = read_json(run / "control/complete.json")["identity"]
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "selection.json", refs)
    forecasts, pairs, groups = {}, {}, {}
    for tag in ("final", "validation"):
        paths = []
        for variant in VARIANTS:
            ref = refs[variant][tag]
            key = (variant, ref["sha256"])
            if key not in forecasts:
                folder = output / f"{variant}-{ref['epoch']}"
                forecast(run, data, folder, variant, ref, revision)
                forecasts[key] = folder
            paths.append(forecasts[key])
        groups[tag] = {"forecasts": [p.name for p in paths]}
    for tag, group in groups.items():
        paths = [output / name for name in group["forecasts"]]
        if tuple(paths) not in pairs:
            directory = output / f"{tag}-paired"
            score(*paths, run / "joint", run / "preflight.json", Path(config["climatology_path"]), directory,
                  control_config=run / "control.json", layer_config=run / "direct.json",
                  training_revision=config["commit"], forecast_revision=revision, issues=ISSUES, split="test")
            pairs[tuple(paths)] = directory
        group["pairs"] = pairs[tuple(paths)].name
    atomic_json(output / "groups.json", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Omit to stage the causal inputs in a separate process.")
    for arg in ("data", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.run is None:
        stage_inputs(args.data, args.output)
    else:
        evaluate(args.run, args.data, args.output)
