"""Issue WE-20261215 ablations using only the staged 12-hour histories."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.joint_forecast_physics import apply_forecast_physics
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.station_extreme_heads import features
from global_weather.wind_readout import trajectory, grid_features
from scripts.prepare_qc_retraining import ISSUES, pinned
from scripts.prepare_wind_extremes import PLAN, load
from scripts.train_wind_extremes import KINDS, create

PAIR_SHA = "3c0447da19ec7c5ef97016337e18305c4d949e38b8db23ad1cbaa651d246b5aa"
READOUT_FILES = ("global_weather/station_extreme_heads.py", "global_weather/wind_readout.py",
                 "scripts/train_wind_extremes.py", "scripts/prepare_wind_extremes.py")


def checkpoints(training, selection):
    identity = selection["identity"]
    if sha256(PLAN) != identity["plan"]:
        raise ValueError("Different experiment plan.")
    subprocess.run(["git", "diff", "--exit-code", identity["commit"], "HEAD", "--", *READOUT_FILES], check=True)
    heads = {}
    for kind in KINDS:
        for which in ("best", "final"):
            description = selection["results"][kind]
            ref = description[which]
            path = training / kind / f"epoch-{ref['epoch']:04d}.pt"
            if sha256(path) != ref["sha256"]:
                raise ValueError("Changed readout checkpoint.")
            state = torch.load(path, weights_only=True, map_location="cpu")
            if state["kind"] != kind or state["epoch"] != ref["epoch"] or state["identity"] != identity:
                raise ValueError("Readout provenance mismatch.")
            head = create(kind, description["width"])
            head.load_state_dict(state["model"])
            heads[kind, which] = head.eval()
    return heads


def history(root, issue, receipt, latlon):
    """No observation or target data source is passed into the readout."""
    inputs = root / "inputs.npz"
    if sha256(inputs) != receipt["surface_input_sha256"]:
        raise ValueError("Changed station inputs.")
    x = read_arrays(inputs)
    if not np.array_equal(x["station_latlon"], latlon) or receipt["replay_surface"]["issue"] != issue.isoformat():
        raise ValueError("Different station axis or time.")
    return x["surface"], x["surface_mask"], pinned(root / "profile_inputs.json", receipt["profile_input_sha256"])


@torch.inference_mode()
def issue_forecast(model, latlon, issue, past, heads, output):
    raw, mask, inputs = past
    frames = list(trajectory(model, issue, raw, mask, inputs))
    values = torch.stack([f.profiles for f, *_ in frames]).numpy()
    masks = torch.stack([f.profile_variable_mask for f, *_ in frames]).numpy()
    station = torch.stack([f.native_physical for f, *_ in frames])
    x = features(raw, mask, station[1:].numpy(), latlon, model.surface_monthly.numpy(),
                 model.surface_scales.numpy(), issue)
    result = dict(base=station.numpy(), direct=values[..., 2:4],
                  stencil=torch.stack([s for _, s, *_ in frames]).numpy(),
                  damped=torch.stack([r for _, _, r, _ in frames]).numpy())
    for tag in ("best", "final"):
        corrected = []
        for frame, _, r, state in frames:
            a = grid_features(model, frame, state, r)
            corrected.append(r + model.std[:, 2:4] * heads["wind", tag](a))
        result["wind_" + tag] = torch.stack(corrected).numpy()
        for kind in KINDS[1:]:
            point, logits = heads[kind, tag](torch.from_numpy(x), station[1:], model.surface_scales)
            if (not torch.equal(point[..., 4:], station[1:, :, 4:]) or (point[..., :2] <= 0).any()
                    or (point[..., 1] > point[..., 0]).any()):
                raise ValueError("Invalid station pressure or dew point.")
            result[kind + "_" + tag] = point.numpy()
            if kind == "events":
                result["prob_" + tag] = logits.sigmoid().numpy()
    if not all(np.isfinite(item).all() for item in result.values()):
        raise FloatingPointError("Invalid readout.")
    new = values.copy()
    new[..., 2:4] = result["wind_best"]
    fields, support, diagnostic = apply_forecast_physics(new, masks, model.grid, model.terrain_elevation_m.numpy())
    np.savez_compressed(output, **result, profiles=fields, mask=support, leads=np.arange(0, 73, 3),
                        station_latlon=latlon, xyz=model.grid.xyz, pressure_pa=model.pressure_pa.numpy())
    return diagnostic


def forecast(run, training, selection_sha, archive, output):
    torch.set_num_threads(4)
    output.mkdir(exist_ok=False)
    selection = pinned(training / "selection.json", selection_sha)
    heads = checkpoints(training, selection)
    model, data = load(run)
    if model.xyz.device.type != "cpu":
        raise ValueError("Use the same CPU forecast path as QC direct 10.")
    meta = pinned(archive / "final-paired/comparison.json", PAIR_SHA)
    receipts = {}
    for issue in ISSUES:
        key = issue.isoformat()
        tag = issue.strftime("%Y%m%dT%H%M%SZ")
        receipt = meta["scope"][key]
        if receipt["checkpoint_sha256"]["layer"] != model.frozen_checkpoint_sha256:
            raise ValueError("Wrong input parent.")
        print("forecast", key, flush=True)
        past = history(archive / "direct-10" / tag, issue, receipt, data.surface.latlon)
        path = output / (tag + ".npz")
        physics = issue_forecast(model, data.surface.latlon, issue, past, heads, path)
        receipts[key] = dict(sha256=sha256(path), physics=physics, history=receipt["surface_input_sha256"],
                             profile=receipt["profile_input_sha256"])
    atomic_json(output / "issued.json", dict(receipts=receipts, selection_sha256=selection_sha,
                source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                future_targets_read=False, scientific_acceptance=False, control_sha256=PAIR_SHA))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("run", "training", "selection_sha", "archive", "output"):
        parser.add_argument(arg, type=str if arg == "selection_sha" else Path)
    forecast(**vars(parser.parse_args()))
