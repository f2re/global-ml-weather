"""Freeze WT and baseline predictions before any paired scores are computed."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.grid import build_grid
from global_weather.joint_forecast_physics import apply_forecast_physics
from global_weather.joint_observation_data import JointObservationDataset
from global_weather.local_wind_guard import correct as guard
from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.profile_physics import parse_policy
from global_weather.seasonal_climatology import SeasonalClimatology
from global_weather.tail_metrics import summarize
from global_weather.tail_upper_wind import correct
from global_weather.wind_readout import AXIS
from scripts.evaluate_qc_retraining import REPLAY_SHA
from scripts.forecast_wind_extremes import PAIR_SHA
from scripts.prepare_qc_retraining import ISSUES, pinned
from scripts.prepare_wind_extremes import months
from scripts.prepare_wind_tail import PLAN, parents, calendar
from scripts.score_trained_wind_heights import _issue_sources, _sources
from scripts.score_wind_extremes import METRICS, verified, last_pair
from scripts.score_wind_reliability import (
    archived_columns, archived_controls, event_case, grid_wind, load_network,
    paired, wind_case,
)
from scripts.train_wind_reliability import LEADS, control_file, station_context
from scripts.train_wind_tail import inputs, normalise, restore, targets


def thresholds(rules):
    rows = [rules[str(h)] for h in LEADS]
    replace = np.array([r["replace"] for r in rows])[:, None]
    old, raw = (np.array([r[k] for r in rows], float)[:, None] for k in ("wg_cut", "raw_cut"))
    if (replace.dtype != bool or old[-1, 0] != .05 or
            not all(((p >= 0) & (p <= 1)).all() for p in (old, raw))):
        raise ValueError("Invalid thresholds")
    return replace, old, raw, np.where(replace, raw, old)


@torch.inference_mode()
def forecast(a, t, obs, grid, path, baseline, head, args, rules):
    x, offset, wg = inputs(a["raw"], a["valid"], t, *args)
    wg[-1] = a["old"][-1]
    pairs = paired(obs)
    if baseline is None:
        bg = grid_wind(a, np.zeros(a["we"].shape[:2], np.float32), 1., 0.)
        wg_v, _ = guard(bg[..., 1], AXIS, grid, t, pairs)
    else:
        if not (np.array_equal(baseline["mask"], a["wmask"])
                and np.array_equal(wg, baseline["prob"])
                and np.array_equal(baseline["uv"][..., 0], a["we"][..., 0])):
            raise ValueError("WG input, probability or support mismatch")
        wg_v = baseline["uv"][..., 1]
    z = torch.from_numpy(normalise(x, args[-1])).float()
    y = head(z, torch.from_numpy(offset))
    raw, cold, heat = y[..., :3].sigmoid().numpy().transpose(2, 0, 1)
    prob = np.where(thresholds(rules)[0], raw, wg)
    uv = a["we"].copy()
    uv[..., 1], count = correct(uv[..., 1], AXIS, grid, t, pairs, mask=a["wmask"])
    if not y.isfinite().all() or not np.isfinite(wg).all():
        raise ValueError("Invalid tail predictions")
    diagnostic = {}
    if "fields" in a:
        fields = a["fields"].copy()
        fields[..., 2:4] = np.where(a["wmask"][..., None], uv, np.nan)
        fields, mask, _ = apply_forecast_physics(fields, a["mask"], grid, a["terrain"])
        if not np.array_equal(mask, a["mask"]):
            raise ValueError("Changed physical support")
        diagnostic = dict(omega=fields[..., 5], omega_mask=mask[..., 5])
    np.savez(path, uv=uv, wg_v=wg_v, mask=a["wmask"], prob=prob, raw=raw, wg=wg,
             cold=cold, heat=heat, excess=y[..., 3].numpy(), **diagnostic)
    return dict(sha256=sha256(path), cell_levels=count)


def events(a, issued, data, t, climate, limits, rules, rates):
    e = event_case(a, issued, data, t, climate, limits, 0.)
    y, mask = targets(data, t, a["raw"], a["valid"], limits, climate)
    ok = mask[..., 0]
    if not np.array_equal(y[..., 0][ok], e["truth"]):
        raise ValueError("Changed event pairs")
    _, old, raw, new = thresholds(rules)
    case = dict(lead=e["lead"], truth=e["truth"], we=e["old"], persistence=e["persistence"],
                raw=issued["raw"][ok], new=e["new"], wg=issued["wg"][ok],
                **{k: np.broadcast_to(v, ok.shape)[ok] for k, v in
                   (("wg_cut", old), ("raw_cut", raw), ("new_cut", new))})
    temp = np.take_along_axis(a["raw"][..., 0], (11-a["valid"][::-1, :, 0].argmax(0))[None], 0)
    cuts = limits[months(t)]
    speed = np.hypot(*last_pair(a["raw"], a["valid"]).astype(float).T)
    inertia = [temp < cuts[..., 0], temp > cuts[..., 1], np.maximum(speed-cuts[..., 2], 0.)]
    aux = {}
    for j, key in enumerate(("cold", "heat", "excess"), 1):
        use = mask[..., j]
        baseline = rates[months(t), :, j-1] if j < 3 else np.zeros_like(y[..., j])
        aux[key] = np.column_stack((y[..., j][use], issued[key][use], inertia[j-1][use], baseline[use])).astype(float)
    aux["wind"] = np.column_stack((e["truth"], issued["raw"][ok], e["persistence"],
                                   rates[months(t), :, 2][ok])).astype(float)
    return case, aux


def auxiliary(rows):
    result = {}
    for key in ("cold", "heat", "excess", "wind"):
        y, pred, reference, base = np.concatenate([a[key] for a in rows]).T
        if not len(y) or not np.isfinite([y, pred, reference, base]).all():
            raise ValueError("No valid auxiliary comparison")
        positive = y > 0
        result[key] = dict(count=len(y), positives=int(positive.sum()), mean=float(y.mean()),
                           predicted=float(pred.mean()), mse=float(np.square(pred-y).mean()),
                           persistence_mse=float(np.square(reference-y).mean()))
        result[key]["zero_mse" if key == "excess" else "train_rate_brier"] = float(np.square(base-y).mean())
        if key == "wind":
            bins = [0., .02, .04, .05, .06, .08, .1, .2, .4, 1.01]
            result[key]["reliability"] = []
            for lo, hi in zip(bins, bins[1:]):
                mask = (lo <= pred) & (pred < hi)
                if mask.any():
                    result[key]["reliability"].append(dict(lower=lo, upper=hi, n=int(mask.sum()),
                        probability=float(pred[mask].mean()), frequency=float(y[mask].mean())))
        if key == "excess" and positive.any():
            result[key].update(observed_positive=float(y[positive].mean()), predicted_positive=float(pred[positive].mean()))
    return result


def evaluate(run, previous, controls, reserve, training, archive, old, replay, prior_wg,
             additional, digest, fitted, selection_sha, output):
    torch.set_num_threads(4)
    wt, wg, wr = parents()
    parent = pinned(previous/"cache/manifest.json", wr["we_manifest"])
    base = pinned(controls/"controls.json", wg["controls"])
    hold = pinned(reserve/"controls.json", wt["reserve"])
    additional_meta = pinned(additional/"controls.json", digest)
    frozen = pinned(prior_wg/"issued.json", wt["wg_issued"])
    chosen = pinned(fitted/"selection.json", selection_sha)
    if (additional_meta["plan"] != sha256(PLAN) or additional_meta["calendar"] != [t.isoformat() for t in calendar()]
            or not additional_meta["accepted"] or chosen["identity"]["parent"] != wg["selection"]
            or hold["plan"] != wt["config_sha256"] or frozen["targets_read"] is not False):
        raise ValueError("Changed provenance")
    selection = pinned(training/"selection.json", wg["selection"])
    net, norm = load_network(training, selection)
    head, context = restore(fitted, chosen)
    climate, limits = station_context(run, previous, wr)
    rates = read_arrays(verified(previous/"cache/reference.npz", parent["files"]["reference.npz"]))["rate"]
    args = climate, limits, net, norm, context
    grid = build_grid(4)
    policy = parse_policy(pinned(run/"control.json", wr["config_sha256"])["physical_policy"])
    receipts = pinned(old/"issued/issued.json", wr["issued"])
    reference = pinned(archive/"final-paired/comparison.json", PAIR_SHA)
    pinned(run/"joint/dataset.json", wr["data_manifest_sha256"])
    data = JointObservationDataset(run/"joint")
    windows = dict(additional=list(map(utc, additional_meta["accepted"])), reserve=list(map(utc, hold["accepted"])),
                   prior=list(map(utc, base["calendar"]["audit"])), archive=ISSUES)
    def control(split, t):
        if split == "archive":
            return archived_controls(archive, old, receipts, reference, t, norm["latlon"])
        root, meta = {"additional": (additional, additional_meta), "reserve": (reserve, hold),
                      "prior": (controls, base)}[split]
        return control_file(root, meta, t)

    output.mkdir(exist_ok=False)
    folder = output/"issued"
    folder.mkdir()
    sealed = {}
    for split, dates in windows.items():
        for t in dates:
            tag = t.strftime("%Y%m%dT%H%M%SZ")
            if tag in sealed:
                raise ValueError("Repeated issue")
            a = control(split, t)
            if split == "archive":
                obs = pinned(archive/"direct-10"/tag/"profile_inputs.json",
                             reference["scope"][t.isoformat()]["profile_input_sha256"])
            else:
                _, _, obs = data.forecast_history(t, limit=2000, policy=policy)
            baseline = None
            if split != "additional":
                baseline = read_arrays(verified(prior_wg/"issued"/(tag+".npz"), frozen["sealed"][tag]["sha256"]))
            sealed[tag] = forecast(a, t, obs, grid, folder/(tag+".npz"), baseline, head, args, chosen["rules"])
        print("issued", split, len(dates), flush=True)
    atomic_json(output/"issued.json", dict(plan=sha256(PLAN), controls=digest, selection=selection_sha,
                sealed=sealed, rules=chosen["rules"], targets_read=False, scientific_acceptance=False,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    print("sealed", sha256(output/"issued.json"), flush=True)
    noaa = SeasonalClimatology(parent["parent"]["climatology_path"], grid=grid)
    if noaa.fingerprint != parent["parent"]["climatology_sha256"]:
        raise ValueError("Changed climate")
    pinned(replay/"dataset.json", REPLAY_SHA)
    pinned(additional/"surface/dataset.json", additional_meta["surface"])
    sources = dict(archive=ObservationDataset(replay), additional=ObservationDataset(additional/"surface"),
                   prior=data.surface, reserve=data.surface)
    if any(not np.array_equal(s.latlon, norm["latlon"]) for s in sources.values()):
        raise ValueError("Changed station support")
    root = archive/"final-paired"
    for k, h in METRICS.items():
        verified(root/(k+"-metrics.json"), h)
    groups = iter(_issue_sources(root, _sources(root)))
    for split, dates in windows.items():
        cases, coverage, extra = [], {}, []
        for t in dates:
            tag = t.strftime("%Y%m%dT%H%M%SZ")
            a = control(split, t)
            issued = read_arrays(verified(folder/(tag+".npz"), sealed[tag]["sha256"]))
            if not np.array_equal(issued["mask"], a["wmask"]):
                raise ValueError("Changed forecast mask")
            e, aux = events(a, issued, sources[split], t, climate, limits, chosen["rules"], rates)
            extra.append(aux)
            if split == "archive":
                cols, values = archived_columns(next(groups), t)
                opts = dict(archive=values)
            else:
                _, _, _, _, obs, future = data.sample(t, limit=2000, target_limit=4000, policy=policy)
                cols, opts = paired(future), dict(inputs=obs, climate=noaa)
            w, coverage[tag] = wind_case(a, issued, t, grid, cols, guard_v=issued["wg_v"], **opts)
            cases.append(dict(issue=t.isoformat(), events=e, wind=w))
            print("scored", split, tag, flush=True)
        result = summarize(cases)
        atomic_json(output/(split+".json"), dict(**result, auxiliary=auxiliary(extra), coverage=coverage,
                    retrospective=True, issued=sha256(output/"issued.json")))
    noaa.verify_sources()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "previous", "controls", "reserve", "training", "archive", "old", "replay", "prior_wg",
                 "additional", "digest", "fitted", "selection_sha", "output"):
        parser.add_argument(name, type=str if name in ("digest", "selection_sha") else Path)
    evaluate(**vars(parser.parse_args()))
