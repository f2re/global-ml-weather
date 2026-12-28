"""Build an additional retrospective replay with frozen QC and paired WE and K."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np

from global_weather.joint_observation_data import _validate_issue
from global_weather.joint_observation_inference import ReplaySurfaceHistory
from global_weather.joint_observation_training import load_frozen
from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.evaluate_qc_retraining import SURFACE_SHA
from scripts.forecast_wind_extremes import checkpoints
from scripts.prepare_qc_retraining import ISSUES, START, HOUR, pinned, prepare
from scripts.prepare_wind_extremes import load
from scripts.prepare_wind_guard import PLAN as WG
from scripts.prepare_wind_reliability import PLAN as WR, check_plan, device, issue_controls

PLAN = Path("experiments/measured-profile-scale/wind-tail.json")


def parents():
    wt = read_json(PLAN)
    wg = pinned(WG, wt["config_sha256"])
    pinned(WR, wg["parent_plan"])
    wr = check_plan()
    if (wt["data_manifest_sha256"] != wr["data_manifest_sha256"] or
            any(wt[k] != wg[k] for k in ("checkpoint_sha256", "normalization_sha256"))):
        raise ValueError("Wrong parent")
    return wt, wg, wr


def calendar():
    seen = (*ISSUES, utc("2026-03-16T12:00:00Z"))
    start = utc("2026-01-05T00:00:00Z")
    dates = (start + 246*i*HOUR for i in range(26))
    return [t for t in dates if all(abs(t-s) >= 84*HOUR for s in seen)]


class Replay:
    def __init__(self, data, archive):
        self.data = data
        self.history = ReplaySurfaceHistory(archive, data.surface, START)
        self.surface = data.surface

    def forecast_history(self, issue, **options):
        raw, mask = self.history.history(issue)
        _, _, inputs = self.data.forecast_history(issue, **options)
        return raw, mask, inputs


def stage(run, previous, parent, source, train, output):
    _, _, wr = parents()
    pinned(train / "dataset.json", SURFACE_SHA)
    output.mkdir(exist_ok=False)
    dates = calendar()
    meta = dict(plan=sha256(PLAN), calendar=[t.isoformat() for t in dates], accepted=[], missing=[],
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                files={}, targets_used_for_selection=False)
    atomic_json(output / "calendar.json", meta)
    prepare(parent, output / "surface", source, train, workers=8, full_replay=True)
    meta["surface"] = sha256(output / "surface/dataset.json")
    dev = device()
    selection = pinned(previous / "training/selection.json", wr["selection"])
    loaded = checkpoints(previous / "training", selection)
    heads = {k: loaded[k, "best"].to(dev) for k in ("wind", "events")}
    model, data = load(run)
    control, other = load_frozen(run / "joint", run / "control")
    if (control.frozen_checkpoint_sha256 != wr["checkpoint_sha256"] or data.fingerprint != other.fingerprint
            or control.grid.fingerprint != model.grid.fingerprint or control.physical_policy != model.physical_policy):
        raise ValueError("Different control")
    replay = Replay(data, ObservationDataset(output / "surface"))
    for t in dates:
        if _validate_issue(t, 72, boundaries=data.boundaries)[1] != "test":
            raise ValueError("Unguarded date")
        _, m, profiles = replay.forecast_history(t, limit=2000, policy=model.physical_policy)
        if not m.any() or not profiles:
            meta["missing"].append(dict(issue=t.isoformat(), station=int(m.sum()), profiles=len(profiles)))
            continue
        a = issue_controls(model, control, heads, replay, t)
        path = output / t.strftime("%Y%m%dT%H%M%SZ.npz")
        np.savez(path, **a)
        meta["files"][path.name] = sha256(path)
        meta["accepted"].append(t.isoformat())
        print("issued", t, flush=True)
    if not meta["accepted"]:
        raise ValueError("No additional histories")
    data.verify()
    replay.history.verify()
    atomic_json(output / "controls.json", meta)
    print("sealed controls", sha256(output / "controls.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "previous", "parent", "source", "train", "output"):
        parser.add_argument(name, type=Path)
    stage(**vars(parser.parse_args()))
