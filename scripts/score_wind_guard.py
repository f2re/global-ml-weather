"""Fixed WG forecasts, then separate verification on reserve and previously seen dates."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.grid import build_grid
from global_weather.joint_forecast_physics import apply_forecast_physics
from global_weather.joint_observation_data import JointObservationDataset
from global_weather.local_wind_guard import correct
from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from global_weather.profile_physics import parse_policy
from global_weather.seasonal_climatology import SeasonalClimatology
from global_weather.wind_reliability_metrics import report
from scripts.evaluate_qc_retraining import REPLAY_SHA
from scripts.forecast_wind_extremes import PAIR_SHA
from scripts.prepare_qc_retraining import ISSUES, pinned
from scripts.prepare_wind_guard import PLAN, WR
from scripts.prepare_wind_reliability import AXIS, check_plan
from scripts.score_trained_wind_heights import _issue_sources, _sources
from scripts.score_wind_extremes import METRICS, verified
from scripts.score_wind_reliability import (
    archived_columns, archived_controls, event_case, grid_wind, load_network,
    paired, records, sample, wind_case,
)
from scripts.train_wind_reliability import control_file, predictors, station_context


@torch.inference_mode()
def issue_guard(a, issue, inputs, net, norm, climate, limits, grid, path):
    x = predictors(a["raw"], a["valid"], norm["latlon"], climate, limits, norm["prior"], issue)
    prob = net(torch.from_numpy((x-norm["center"])/norm["scale"])).sigmoid().squeeze(-1).numpy()
    prob[-1] = a["old"][-1]
    base = grid_wind(a, np.zeros(a["we"].shape[:2], np.float32), 1., 0.)
    uv = base.copy()
    uv[..., 1], count = correct(base[..., 1], AXIS, grid, issue, paired(inputs))
    if not np.isfinite(prob).all() or not np.isfinite(uv[a["wmask"]]).all():
        raise ValueError("Invalid WG forecast")
    extra = {}
    if "fields" in a:
        fields = a["fields"].copy()
        fields[..., 2:4] = np.where(a["wmask"][..., None], uv, np.nan)
        fields, mask, _ = apply_forecast_physics(fields, a["mask"], grid, a["terrain"])
        if not np.array_equal(mask, a["mask"]):
            raise ValueError("Changed physical support")
        extra = dict(omega=fields[..., 5], omega_mask=mask[..., 5])
    np.savez(path, uv=uv, base=base, mask=a["wmask"], prob=prob, **extra)
    return dict(sha256=sha256(path), cell_levels=count)


def background_score(a, issued, issue, grid, cols):
    rows, y, high = records(cols)
    v, ok = sample(issued["base"], a["wmask"], issue, grid, rows)
    _, m = sample(a["control"], a["kmask"], issue, grid, rows)
    use = high & m & ok
    return dict(count=int(use.sum()), sse=float(np.square(v[use, 1] - y[use, 1]).sum()))


def evaluate(run, previous, controls, reserve, digest, training, archive, old, replay, output):
    torch.set_num_threads(4)
    guard, plan = read_json(PLAN), check_plan()
    pinned(WR, guard["parent_plan"])
    parent = pinned(previous / "cache/manifest.json", plan["we_manifest"])
    wr = pinned(controls / "controls.json", guard["controls"])
    hold = pinned(reserve / "controls.json", digest)
    selection = pinned(training / "selection.json", guard["selection"])
    if (hold["plan"] != sha256(PLAN) or hold["targets_read"] is not False
            or selection["identity"]["controls"] != guard["controls"] or wr["plan"] != guard["parent_plan"]
            or selection["best"]["sha256"] != guard["checkpoint_sha256"]
            or selection["identity"]["norm"] != guard["normalization_sha256"]):
        raise ValueError("Wrong guard artifacts")
    output.mkdir(exist_ok=False)
    grid = build_grid(4)
    net, norm = load_network(training, selection)
    climate, limits = station_context(run, previous, plan)
    policy = parse_policy(pinned(run / "control.json", plan["config_sha256"])["physical_policy"])
    receipts = pinned(old / "issued/issued.json", plan["issued"])
    reference = pinned(archive / "final-paired/comparison.json", PAIR_SHA)
    pinned(run / "joint/dataset.json", plan["data_manifest_sha256"])
    data = JointObservationDataset(run / "joint")
    if not np.array_equal(norm["latlon"], data.surface.latlon):
        raise ValueError("Wrong station order")
    dates = dict(reserve=list(map(utc, hold["accepted"])), prior=list(map(utc, wr["calendar"]["audit"])), archive=ISSUES)
    if not dates["reserve"]:
        raise ValueError("Empty reserve")
    folder = output / "issued"
    folder.mkdir()

    def get_control(split, issue):
        if split == "archive":
            return archived_controls(archive, old, receipts, reference, issue, norm["latlon"])
        return control_file(reserve, hold, issue) if split == "reserve" else control_file(controls, wr, issue)

    sealed = {}
    for split, windows in dates.items():
        for issue in windows:
            tag = issue.strftime("%Y%m%dT%H%M%SZ")
            a = get_control(split, issue)
            if split == "archive":
                inputs = pinned(archive / "direct-10" / tag / "profile_inputs.json",
                                reference["scope"][issue.isoformat()]["profile_input_sha256"])
            else:
                raw, mask, inputs = data.forecast_history(issue, limit=2000, policy=policy)
                if not np.array_equal(raw, a["raw"]) or not np.array_equal(mask, a["valid"]):
                    raise ValueError("Different station histories")
            if tag in sealed:
                raise ValueError("Duplicate issue across windows")
            sealed[tag] = issue_guard(a, issue, inputs, net, norm, climate, limits, grid, folder / (tag+".npz"))
        print("issued", split, len(windows), flush=True)
    atomic_json(output / "issued.json", dict(sealed=sealed, reserve=digest, plan=sha256(PLAN), targets_read=False,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    print("sealed", sha256(output / "issued.json"), flush=True)
    noaa = SeasonalClimatology(parent["parent"]["climatology_path"], grid=grid)
    if noaa.fingerprint != parent["parent"]["climatology_sha256"]:
        raise ValueError("Changed climate.")
    pinned(replay / "dataset.json", REPLAY_SHA)
    surface = ObservationDataset(replay)
    if not np.array_equal(surface.latlon, norm["latlon"]):
        raise ValueError("Different station axis.")
    root = archive / "final-paired"
    for k, h in METRICS.items():
        verified(root / (k + "-metrics.json"), h)
    groups = iter(_issue_sources(root, _sources(root)))
    for split, windows in dates.items():
        cases, coverage, ablation = [], {}, []
        for issue in windows:
            key = issue.isoformat()
            tag = issue.strftime("%Y%m%dT%H%M%SZ")
            a = get_control(split, issue)
            issued = read_arrays(verified(folder / (tag+".npz"), sealed[tag]["sha256"]))
            if not np.array_equal(issued["mask"], a["wmask"]):
                raise ValueError("Changed mask")
            archive_issue = split == "archive"
            events = event_case(a, issued, surface if archive_issue else data.surface, issue, climate,
                                limits, selection["cutoff"]["threshold"])
            if archive_issue:
                cols, values = archived_columns(next(groups), issue)
                wind, coverage[key] = wind_case(a, issued, issue, grid, cols, archive=values)
            else:
                _, _, _, _, inputs, targets = data.sample(issue, limit=2000, target_limit=4000, policy=policy)
                cols = paired(targets)
                wind, coverage[key] = wind_case(a, issued, issue, grid, cols, inputs=inputs, climate=noaa)
            ablation.append(background_score(a, issued, issue, grid, cols))
            cases.append(dict(issue=key, events=events, wind=wind))
            print("scored", split, key, flush=True)
        scores = report(cases, endpoint_guard=True)
        n = sum(r["count"] for r in ablation)
        if not n or n != scores["all"]["wind"]["high"]["common"]["new"]["count"]:
            raise ValueError("Different high V support")
        bg = float(np.sqrt(sum(r["sse"] for r in ablation)/n))
        atomic_json(output / (split+".json"), dict(**scores, coverage=coverage, upper_background_v=bg,
                    scientific_acceptance=False, retrospective=True))
    noaa.verify_sources()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("run", "previous", "controls", "reserve", "digest", "training", "archive", "old", "replay", "output"):
        parser.add_argument(arg, type=str if arg == "digest" else Path)
    evaluate(**vars(parser.parse_args()))
