"""WR validation-only selection, frozen forecasts, then paired retrospective audit."""
from argparse import ArgumentParser
from datetime import timedelta
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import math
import subprocess

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.grid import build_grid
from global_weather.joint_forecast_physics import apply_forecast_physics, G0
from global_weather.joint_monthly_verification import _climate_frame, persistence_profiles
from global_weather.joint_observation_data import JointObservationDataset
from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.profile_physics import parse_policy, _collocation
from global_weather.seasonal_climatology import SeasonalClimatology
from global_weather.wind_readout import AXIS, frames_for_scoring
from global_weather.wind_reliability_metrics import report
from scripts.evaluate_qc_retraining import REPLAY_SHA
from scripts.forecast_wind_extremes import history, PAIR_SHA
from scripts.prepare_qc_retraining import ISSUES, pinned
from scripts.prepare_wind_reliability import PLAN, check_plan, upper_mean, blend
from scripts.score_trained_wind_heights import _issue_sources, _sources
from scripts.score_wind_extremes import columns, verified, METRICS
from scripts.train_wind_reliability import (
    LEADS, control_file, labels, history as native_history, predictors, network, station_context,
)


def sample(uv, mask, issue, grid, rows):
    """The same linear ENU operator and validity rules for every branch."""
    if not np.isfinite(uv[mask]).all():
        raise ValueError("Nonfinite wind on forecast support")
    shape = mask.shape + (6,)
    fields = torch.full(shape, torch.nan)
    valid = torch.zeros(shape, dtype=torch.bool)
    valid[..., 2:4] = torch.from_numpy(mask[..., None])
    fields[..., 2:4] = torch.from_numpy(uv)
    frames = frames_for_scoring(fields, valid, issue)
    values, ok = predict_profiles_batched(frames, grid, AXIS, rows)
    return values.numpy().reshape(-1, 2), ok.numpy().reshape(-1, 2).all(1)


def paired(rows):
    grouped = {}
    for r in rows:
        key = _collocation(r)
        if key is None or r["variable"] not in ("u", "v", "geopotential"):
            continue
        col = grouped.setdefault(key, {})
        if r["variable"] in col:
            raise ValueError("Repeated profile quantity")
        col[r["variable"]] = r
    return [col for col in grouped.values() if "u" in col and "v" in col]


def records(cols):
    rows = [c[name] for c in cols for name in ("u", "v")]
    y = np.array([r["value"] for r in rows]).reshape(-1, 2)
    high = np.array(["geopotential" in c and c["geopotential"]["value"] > 25000*G0 for c in cols], bool)
    if not np.isfinite(y).all():
        raise ValueError("Invalid observed wind")
    return rows, y, high


def grid_wind(a, mean, wk, ws):
    k = np.where(a["kmask"][..., None], a["control"], np.nan)
    return blend(a["we"], k, mean, wk, ws)


def select_v(validation):
    if not validation:
        raise ValueError("No validation profiles")
    y, old, k, s, control = np.concatenate(validation, axis=0).T
    if not len(y) or not np.isfinite([y, old, k, s, control]).all():
        raise ValueError("No valid upper V")
    candidates = []
    for i in range(5):
        for j in range(5-i):
            forecast = old + i/4 * (k-old) + j/4 * (s-old)
            candidates.append(dict(wk=i/4, ws=j/4, rmse=float(np.sqrt(np.mean((forecast-y)**2)))))
    return dict(best=min(candidates, key=lambda r: r["rmse"]), grid=candidates,
                count=len(y), control=float(np.sqrt(np.mean((control-y)**2))))


def calibrate(data, policy, controls, meta, grid):
    validation = []
    for stamp in meta["calendar"]["validation"]:
        issue = utc(stamp)
        a = control_file(controls, meta, issue)
        raw, mask, _, _, _, targets = data.sample(issue, limit=2000, target_limit=4000, policy=policy)
        if not np.array_equal(raw, a["raw"]) or not np.array_equal(mask, a["valid"]):
            raise ValueError("Changed calibration input.")
        cols = [c for c in paired(targets) if "geopotential" in c and c["geopotential"]["value"] > 25000*G0]
        if not cols:
            continue
        rows, y, high = records(cols)
        k, ok = sample(a["control"], a["kmask"], issue, grid, rows)
        mean = upper_mean(grid, issue, meta["seasonal"]["coeff"])
        values = []
        for wk, ws in ((0, 0), (1, 0), (0, 1)):
            uv, support = sample(grid_wind(a, mean, wk, ws), a["wmask"], issue, grid, rows)
            values.append(uv[:, 1])
            ok &= support
        validation.append(np.column_stack([y[:, 1], *values, k[:, 1]])[ok & high])
    return select_v(validation)


def archived_controls(archive, old, receipts, reference, issue, latlon):
    tag = issue.strftime("%Y%m%dT%H%M%SZ")
    key = issue.isoformat()
    ref = reference["scope"][key]
    receipt = receipts["receipts"][key]
    raw, valid, _ = history(archive / "direct-10" / tag, issue, ref, latlon)
    prev = read_arrays(verified(old / "issued" / (tag+".npz"), receipt["sha256"]))
    k = read_arrays(verified(archive / "control-10" / tag / "forecast.npz", ref["forecast_sha256"]["control"]))
    if not (receipt["history"] == ref["surface_input_sha256"] and receipt["profile"] == ref["profile_input_sha256"]
            and np.array_equal(prev["station_latlon"], latlon) and np.array_equal(prev["xyz"], k["xyz"])
            and np.array_equal(k["pressure_pa"], AXIS) and np.array_equal(prev["pressure_pa"], AXIS)
            and np.array_equal(prev["leads"], k["lead_hours"])):
        raise ValueError("Archive identity mismatch")
    return dict(raw=raw, valid=valid, we=prev["wind_best"], wmask=prev["mask"][..., 2:4].all(-1),
                control=k["profiles"][..., 2:4], kmask=k["profile_variable_mask"][..., 2:4].all(-1),
                old=prev["prob_best"][..., 2], fields=prev["profiles"], mask=prev["mask"],
                terrain=k["terrain_elevation_m"])


def archived_columns(groups, issue):
    cols, values = [], []
    inventory = columns(groups, issue)
    for col in inventory.values():
        if "u" not in col or "v" not in col:
            continue
        new = {}
        for name in ("u", "v", "geopotential"):
            if name not in col:
                continue
            r = col[name][0]
            new[name] = dict(observed_at=r.when, latitude=r.latitude, longitude=r.longitude, variable=name,
                             pressure_pa=r.pressure, units="m s-1" if name != "geopotential" else "m2 s-2",
                             value=r.observed)
        cols.append(new)
        values.append([col[m][1] for m in ("u", "v")] +
                      [dict(col[m][0].controls).get(k, np.nan)
                       for k in ("climatology", "persistence") for m in ("u", "v")])
    return cols, np.array(values)


def references(rows, inputs, climate, grid):
    prior = persistence_profiles(inputs)
    persistence = np.array([prior.get((r["variable"], r["latitude"], r["longitude"], r["pressure_pa"]), np.nan)
                            for r in rows]).reshape(-1, 2)
    noaa = np.full(len(rows), np.nan)
    idx = sorted(range(len(rows)), key=lambda i: utc(rows[i]["observed_at"]))
    for when, group in groupby(idx, key=lambda i: utc(rows[i]["observed_at"])):
        ids = list(group)
        frame = _climate_frame(SimpleNamespace(climatology=climate), when)
        v, _ = predict_profiles_batched([frame], grid, AXIS, [rows[i] for i in ids])
        noaa[ids] = v.numpy()
    return noaa.reshape(-1, 2), persistence


def wind_case(a, issued, issue, grid, cols, archive=None, inputs=None, climate=None, *, guard_v=None):
    rows, y, high = records(cols)
    if not rows:
        raise ValueError("No vector observations")
    k, km = sample(a["control"], a["kmask"], issue, grid, rows)
    we, wm = sample(a["we"], a["wmask"], issue, grid, rows)
    new, m = sample(issued["uv"], a["wmask"], issue, grid, rows)
    if not np.array_equal(m, wm):
        raise ValueError("Changed WE mask")
    shared = m & km
    if archive is not None:
        if not shared.all() or not np.allclose(k, archive[:, :2], rtol=2e-5, atol=3e-4):
            raise ValueError("Changed archive control")
        noaa, persistence = archive[:, 2:4], archive[:, 4:6]
    else:
        noaa, persistence = references(rows, inputs, climate, grid)
    lead = np.array([3*math.ceil((utc(r["observed_at"])-issue)/timedelta(hours=3)) for r in rows[::2]])
    result = dict(lead=lead[shared], high=high[shared], u=y[shared, 0], v=y[shared, 1])
    if guard_v is not None:
        if guard_v.shape != a["wmask"].shape:
            raise ValueError("Wrong guard V shape")
        wg = a["we"].copy()
        wg[..., 1] = guard_v
        guard, gm = sample(wg, a["wmask"], issue, grid, rows)
        if not np.array_equal(gm, wm):
            raise ValueError("Changed guard support")
        result["wg_u"], result["wg_v"] = guard[shared].T
    for name, values in (("control", k), ("old", we), ("new", new), ("noaa", noaa), ("persistence", persistence)):
        result[name+"_u"], result[name+"_v"] = values[shared].T
    return result, dict(observed=len(cols), shared=int(shared.sum()), high=int(high.sum()), high_shared=int(high[shared].sum()))


@torch.inference_mode()
def forecast(a, issue, net, norm, grid, selected, climate, limits, file):
    x = predictors(a["raw"], a["valid"], norm["latlon"], climate, limits, norm["prior"], issue)
    p = net(torch.from_numpy((x-norm["center"])/norm["scale"])).sigmoid().squeeze(-1).numpy()
    choice = selected["wind"]["best"]
    mean = upper_mean(grid, issue, selected["seasonal"]["coeff"])
    uv = grid_wind(a, mean, choice["wk"], choice["ws"])
    if not np.isfinite(p).all() or not np.isfinite(uv[a["wmask"]]).all():
        raise ValueError("Nonfinite prediction")
    extra = {}
    if "fields" in a:
        fields = a["fields"].copy()
        fields[..., 2:4] = np.where(a["wmask"][..., None], uv, np.nan)
        fields, mask, diag = apply_forecast_physics(fields, a["mask"], grid, a["terrain"])
        if not np.array_equal(mask, a["mask"]):
            raise ValueError("Changed issuance mask")
        extra = dict(omega=fields[..., 5], omega_mask=mask[..., 5])
    np.savez(file, uv=uv, mask=a["wmask"], prob=p, **extra)
    return sha256(file)


def event_case(a, issued, data, issue, climate, limits, threshold):
    raw, mask = native_history(data, issue)
    if not np.array_equal(a["raw"], raw) or not np.array_equal(a["valid"], mask):
        raise ValueError("Causal history changed")
    valid, truth, prior = labels(data, issue, raw, mask, limits, climate)
    return dict(lead=np.broadcast_to(LEADS[:, None], truth.shape)[valid], truth=truth[valid],
                old=a["old"][valid], new=issued["prob"][valid], threshold=threshold, persistence=prior[valid])


def load_network(training, selection):
    ident = selection["identity"]
    norm = read_arrays(verified(training / "norm.npz", ident["norm"]))
    best = selection["best"]
    file = verified(training / f"epoch-{best['epoch']:04d}.pt", best["sha256"])
    state = torch.load(file, weights_only=True, map_location="cpu")
    if state["identity"] != ident or state["epoch"] != best["epoch"]:
        raise ValueError("Wrong WR epoch")
    net = network(ident["width"])
    net.load_state_dict(state["model"])
    return net.eval(), norm


def evaluate(run, previous, controls, control_sha, training, selection_sha, archive, old, replay, output):
    plan = check_plan()
    torch.set_num_threads(4)
    meta = pinned(controls / "controls.json", control_sha)
    selected = pinned(training / "selection.json", selection_sha)
    if (meta["plan"] != sha256(PLAN) or meta["audit_targets_read"] is not False or
            selected["identity"]["controls"] != control_sha or selected["identity"]["plan"] != meta["plan"]):
        raise ValueError("Wrong forecast lineage")
    net, norm = load_network(training, selected)
    climate, limits = station_context(run, previous, plan)
    parent = pinned(previous / "cache/manifest.json", plan["we_manifest"])
    if parent["issues"]["validation"] != meta["calendar"]["validation"]:
        raise ValueError("Calibration windows changed")
    pinned(run / "joint/dataset.json", plan["data_manifest_sha256"])
    policy = parse_policy(pinned(run / "control.json", plan["config_sha256"])["physical_policy"])
    grid = build_grid(4)
    output.mkdir(exist_ok=False)
    print("loading controls", flush=True)
    data = JointObservationDataset(run / "joint")
    if not np.array_equal(data.surface.latlon, norm["latlon"]):
        raise ValueError("Different station geometry")
    print("calibration", flush=True)
    choice = calibrate(data, policy, controls, meta, grid)
    print("upper", choice["count"], choice["control"], choice["best"], flush=True)
    frozen = dict(wind=choice, seasonal=meta["seasonal"], threshold=selected["cutoff"]["threshold"],
                  controls=control_sha, selection=selection_sha, plan=meta["plan"],
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  scientific_acceptance=False)
    atomic_json(output / "frozen.json", frozen)
    seal = sha256(output / "frozen.json")
    receipts = pinned(old / "issued/issued.json", plan["issued"])
    reference = pinned(archive / "final-paired/comparison.json", PAIR_SHA)
    if receipts["selection_sha256"] != plan["selection"] or receipts["future_targets_read"] is not False:
        raise ValueError("Changed parent forecast")
    folder = output / "issued"
    folder.mkdir()
    audit_dates = list(map(utc, meta["calendar"]["audit"]))
    issued = {}
    for dates in (audit_dates, ISSUES):
        for issue in dates:
            a = (control_file(controls, meta, issue) if dates is audit_dates else
                 archived_controls(archive, old, receipts, reference, issue, data.surface.latlon))
            file = folder / issue.strftime("%Y%m%dT%H%M%SZ.npz")
            issued[file.name] = forecast(a, issue, net, norm, grid, frozen, climate, limits, file)
    atomic_json(output / "issued.json", dict(frozen=seal, files=issued, audit_targets_read=False))
    print("sealed", len(issued), sha256(output / "issued.json"), flush=True)
    pinned(output / "frozen.json", seal)

    def retrieve(issue):
        f = folder / issue.strftime("%Y%m%dT%H%M%SZ.npz")
        return read_arrays(verified(f, issued[f.name]))

    noaa = SeasonalClimatology(parent["parent"]["climatology_path"], grid=grid)
    if noaa.fingerprint != parent["parent"]["climatology_sha256"]:
        raise ValueError("Different NOAA reference")
    cases, coverage = [], {}
    for issue in audit_dates:
        stamp = issue.isoformat()
        a = control_file(controls, meta, issue)
        new = retrieve(issue)
        _, _, _, _, inputs, targets = data.sample(issue, limit=2000, target_limit=4000, policy=policy)
        events = event_case(a, new, data.surface, issue, climate, limits, frozen["threshold"])
        wind, coverage[stamp] = wind_case(a, new, issue, grid, paired(targets), inputs=inputs, climate=noaa)
        cases.append(dict(issue=stamp, events=events, wind=wind))
        print("audit", stamp, coverage[stamp], flush=True)
    noaa.verify_sources()
    atomic_json(output / "audit.json", dict(**report(cases), coverage=coverage, scientific_acceptance=False))

    pinned(replay / "dataset.json", REPLAY_SHA)
    surface = ObservationDataset(replay)
    if not np.array_equal(surface.latlon, data.surface.latlon):
        raise ValueError("Different archive geometry")
    cases, coverage = [], {}
    pairs = archive / "final-paired"
    for k, h in METRICS.items():
        verified(pairs / (k + "-metrics.json"), h)
    for issue, groups in zip(ISSUES, _issue_sources(pairs, _sources(pairs)), strict=True):
        stamp = issue.isoformat()
        a = archived_controls(archive, old, receipts, reference, issue, surface.latlon)
        new = retrieve(issue)
        events = event_case(a, new, surface, issue, climate, limits, frozen["threshold"])
        cols, values = archived_columns(groups, issue)
        wind, coverage[stamp] = wind_case(a, new, issue, grid, cols, archive=values)
        cases.append(dict(issue=stamp, events=events, wind=wind))
        print("archive", stamp, coverage[stamp], flush=True)
    result = report(cases)
    prior = pinned(old / "results/events.json", plan["previous_events"])["all"]["all"]["wind"]
    for k, key in (("old", "warn_best"), ("persistence", "persistence")):
        if any(result["all"]["events"][k][j] != prior[key][j] for j in ("tp", "fp", "tn", "fn")):
            raise ValueError("Changed archival event support or threshold")
    atomic_json(output / "archive.json", dict(**result, coverage=coverage, scientific_acceptance=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("run", "previous", "controls", "control_sha", "training", "selection_sha",
                "archive", "old", "replay", "output"):
        parser.add_argument(arg, type=str if arg.endswith("_sha") else Path)
    evaluate(**vars(parser.parse_args()))
