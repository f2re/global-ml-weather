"""Freeze extra WG endpoints and retain only causal lower-air histories for WF."""
from argparse import ArgumentParser
from pathlib import Path
import gzip
import json
import subprocess

import numpy as np
import torch

from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.station_extreme_heads import features
from global_weather.wind_readout import trajectory
from scripts.forecast_wind_extremes import checkpoints
from scripts.prepare_qc_retraining import ISSUES, START, HOUR, STOP, pinned
from scripts.prepare_wind_extremes import load
from scripts.prepare_wind_reliability import device
from scripts.prepare_wind_tail import PLAN as WT, Replay, calendar, parents

PLAN = Path("experiments/measured-profile-scale/wind-factors.json")


def plans():
    plan = read_json(PLAN)
    pinned(WT, plan["config_sha256"])
    wt, wg, wr = parents()
    if plan["checkpoint_sha256"] != wt["checkpoint_sha256"]:
        raise ValueError("Unexpected parent")
    return plan, wt, wg, wr


def schedule():
    first = utc("2026-01-10T00:00:00Z")
    dates = [first + 246*i*HOUR for i in range(26)]
    seen = (*calendar(), *ISSUES, utc("2026-03-16T12:00:00Z"))
    return [t for t in dates if all(abs(t-s) >= 84*HOUR for s in seen)]


def tag(t):
    return t.strftime("%Y%m%dT%H%M%SZ")


@torch.inference_mode()
def endpoint(model, events, data, t, raw, mask, obs):
    base = torch.stack([f.native_physical for f, *_ in trajectory(model, t, raw, mask, obs)][1:])
    x = features(raw, mask, base.cpu().numpy(), data.surface.latlon, model.surface_monthly.cpu().numpy(),
                 model.surface_scales.cpu().numpy(), t)
    _, logits = events(torch.from_numpy(x).to(base.device), base, model.surface_scales)
    if not torch.isfinite(logits).all():
        raise ValueError("Bad WE forecast")
    return logits[-1, :, 2].sigmoid().cpu().numpy()


def lower(rows, t):
    for r in rows:
        if r["variable"] not in ("temperature", "u", "v") or not 65000 <= r["pressure_pa"] <= 105000:
            continue
        if not t-12*HOUR < utc(r["observed_at"]) <= utc(r["available_at"]) <= t:
            raise ValueError("Not available at issue")
        yield {k: r[k] for k in ("variable", "units", "value", "latitude", "longitude", "pressure_pa",
                                  "profile_id", "observed_at", "available_at", "provider", "observation_id")}


def stage(run, previous, controls, reserve, additional, output):
    plan, wt, wg, wr = plans()
    wr_meta = pinned(controls/"controls.json", wg["controls"])
    wg_meta = pinned(reserve/"controls.json", wt["reserve"])
    more = pinned(additional/"controls.json", plan["additional"])
    pinned(additional/"surface/dataset.json", more["surface"])
    dates = dict(fresh=schedule(), train=[START+h*HOUR for h in range(60, STOP-72-42, 12)],
                 validation=list(map(utc, wr_meta["calendar"]["validation"])),
                 reserve=list(map(utc, wg_meta["accepted"])), prior=list(map(utc, wr_meta["calendar"]["audit"])),
                 additional=list(map(utc, more["accepted"])), archive=list(ISSUES))
    output.mkdir(exist_ok=False)
    meta = dict(plan=sha256(PLAN), files={}, missing=[], calendar={k: [t.isoformat() for t in v] for k, v in dates.items()},
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), targets_read=False)
    atomic_json(output/"calendar.json", meta)
    dev = device()
    heads = checkpoints(previous/"training", pinned(previous/"training/selection.json", wr["selection"]))
    events = heads["events", "best"].to(dev)
    model, data = load(run)
    if data.profile.manifest_sha256 != plan["data_manifest_sha256"]:
        raise ValueError("Different profile database")
    replay = Replay(data, ObservationDataset(additional/"surface"))
    for split, windows in dates.items():
        for i, t in enumerate(windows):
            part = "train" if t.year < 2025 else "validation" if t.year == 2025 else "test"
            begin, end = data.boundaries[part]
            if not begin + 54*HOUR <= t < end - 114*HOUR:
                raise ValueError("Wrong guard")
            if split == "fresh":
                raw, mask, obs = replay.forecast_history(t, limit=2000, policy=model.physical_policy)
                if not mask.any() or not obs:
                    meta["missing"].append(t.isoformat())
                    continue
                path = output/(tag(t)+".npz")
                np.savez(path, raw=raw, valid=mask, endpoint=endpoint(model, events, data, t, raw, mask, obs))
                meta["files"][path.name] = sha256(path)
            rows = data.profile.records(t-12*HOUR, t, issue=t, split=part)
            path = output/(tag(t)+".json.gz")
            with gzip.open(path, "xt", compresslevel=1) as f:
                json.dump(list(lower(rows, t)), f, allow_nan=False, separators=(",", ":"))
            meta["files"][path.name] = sha256(path)
            if i % 100 == 0:
                print(split, i, t, flush=True)
        print("ready", split, len(windows), flush=True)
    if len(meta["missing"]) >= len(dates["fresh"]):
        raise ValueError("No fresh issues")
    replay.history.verify()
    data.verify()
    atomic_json(output/"manifest.json", meta)
    print("sealed", sha256(output/"manifest.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "previous", "controls", "reserve", "additional", "output"):
        parser.add_argument(key, type=Path)
    stage(**vars(parser.parse_args()))
