"""Retrospective paired WE-20261215 diagnostics. All forecasts must already exist."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.grid import build_grid
from global_weather.joint_monthly_verification import persistence_surface
from global_weather.observation_data import NATIVE_VARIABLES, UNITS, ObservationDataset
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from global_weather.profile_layer_verification import _Errors
from global_weather.station_climatology import StationClimatology
from global_weather.station_extreme_heads import EVENTS
from global_weather.wind_readout import AXIS, frames_for_scoring
from scripts.compare_direct_wind import _height_band
from scripts.evaluate_qc_retraining import REPLAY_SHA
from scripts.forecast_wind_extremes import PAIR_SHA, history
from scripts.prepare_qc_retraining import ISSUES, START, HOUR, pinned
from scripts.prepare_wind_extremes import measure, months, triggers, valid_events, PLAN
from scripts.score_trained_wind_heights import _issue_sources, _sources

WIND = ("direct", "stencil", "damped", "wind_best", "wind_final")
POINT = ("local_best", "tail_best", "events_best", "local_final", "tail_final", "events_final")
METRICS = {"control": "ed477022f94dd8bc82869f912f607af6f74f85b6f68c925b58c0c9f3bf03ac40",
           "layer": "26213e5f2d083c81138615a7360ab6e8468f7d095ef2930ff80d807b6106b605"}


def verified(path, digest):
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f"Changed archive {path.name}.")
    return path


def columns(groups, issue):
    profile = defaultdict(dict)
    for group, pairs in groups:
        for row, control in pairs.values():
            col = profile[group, row.provider, row.latitude, row.longitude, row.pressure]
            if row.issue != issue or row.variable in col:
                raise ValueError("Non-unique pressure level or wrong issue.")
            col[row.variable] = (row, control)
    return profile


def scores_for_wind(data, grid, issue, profile):
    rows, obs = [], []
    for key, column in profile.items():
        phi = column.get("geopotential")
        band = _height_band(phi[0].observed) if phi else None
        for name in ("u", "v"):
            if name not in column:
                continue
            row, control = column[name]
            rows.append((key, band, row, control))
            obs.append(dict(observed_at=row.when, pressure_pa=row.pressure, variable=row.variable,
                            units="m s-1", latitude=row.latitude, longitude=row.longitude))
    if not obs:
        raise ValueError("Empty wind inventory.")
    fields = torch.from_numpy(data["profiles"].copy())
    valid = torch.from_numpy(data["mask"])
    forecast = {}
    for method in WIND:
        fields[..., 2:4] = torch.from_numpy(data[method])
        frames = frames_for_scoring(fields, valid, issue)
        value, support = predict_profiles_batched(frames, grid, AXIS, obs)
        if not support.all() or not torch.isfinite(value).all():
            raise ValueError("Wind support changed.")
        forecast[method] = value.tolist()
    for i, (key, band, row, control) in enumerate(rows):
        if not math.isclose(forecast["direct"][i], row.predicted, abs_tol=3e-4, rel_tol=2e-5):
            raise ValueError(f"Original direct wind not reproduced: {forecast['direct'][i]} vs {row.predicted}")
        methods = {m: values[i] for m, values in forecast.items()}
        methods.update(control=control, **dict(row.controls))
        yield key, band, row, methods


def add(stats, issue, lead, name, band, observed, values):
    if "climatology" not in values:
        return
    for mask in ("climate", "strict"):
        if mask == "strict" and "persistence" not in values:
            continue
        for level in (("all", band) if band is not None else ("all",)):
            for day, hour in (("all", 0), (issue, 0), ("all", lead)):
                errors = stats[mask, day, hour, level, name]
                for method, value in values.items():
                    if mask == "strict" or method != "persistence":
                        errors[method].add(float(value), float(observed))


def last_pair(raw, mask):
    valid = mask[..., 2:4].all(-1)
    uv = np.take_along_axis(raw[..., 2:4], (11 - valid[::-1].argmax(axis=0))[None, :, None], axis=0)[0]
    return np.where(valid.any(0)[:, None], uv, np.nan)


def station_arrays(archive, issue, receipt, data, replay, climate, reference):
    tag = issue.strftime("%Y%m%dT%H%M%SZ")
    raw, mask, _ = history(archive / "direct-10" / tag, issue, receipt, replay.latlon)
    lead = np.arange(3, 73, 3)
    idx = (issue-START)//HOUR + lead
    target, available = replay.values[idx], replay.mask[idx]
    origin = (issue-START)//HOUR
    inds = np.arange(origin - 11, origin + 1)
    causal = replay.mask[inds] & (replay.available[inds] <= 3600 * origin)
    if not np.array_equal(causal, mask) or not np.array_equal(raw, np.where(causal, replay.values[inds], 0)):
        raise ValueError("Replay history not reproduced.")
    prior = persistence_surface(raw, mask)
    prior[:, 2:4] = last_pair(raw, mask)
    monthly = months(issue)
    methods = dict(climatology=np.where(climate.monthly_counts[monthly] > 0, climate.monthly[monthly], np.nan),
                   persistence=np.broadcast_to(prior, target.shape))
    for name, label in (("control", "control"), ("direct", "layer")):
        folder = archive / (name + "-10") / tag
        old = read_arrays(verified(folder / "forecast.npz", receipt["forecast_sha256"][label]))
        if not (np.array_equal(old["station_latlon"], replay.latlon) and old["surface_issue_mask"].all()
                and np.array_equal(old["lead_hours"], data["leads"])):
            raise ValueError("Changed station geometry or mask.")
        methods[name] = old["surface"][1:]
        if name == "direct" and (not np.array_equal(old["profile_variable_mask"], data["mask"])
                                or not np.allclose(old["surface"], data["base"], rtol=1e-6, atol=1e-5)):
            raise ValueError("Changed direct forecast.")
    methods.update({m: data[m] for m in POINT})
    return target, available, methods, reference["limits"][monthly], reference["rate"][monthly]


def reliability(p, truth):
    """Ten equal bins [lower,upper), including p=1 in the last bin."""
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid probability on paired support.")
    bins = np.minimum((p * 10).astype(int), 9)
    return np.stack([np.bincount(bins, weights=w, minlength=10) for w in (None, p, truth)], axis=1)


def events(table, brier, severity, calibration, issue, target, mask, methods, limits, rate, data, cutoffs):
    valid = valid_events(mask) & np.isfinite(limits)
    for values in methods.values():
        valid &= valid_events(np.isfinite(values))
    truth = triggers(target, limits)
    alarms = {m: triggers(x, limits) for m, x in methods.items()}
    # Condition on the observation alone. Include missed events in the
    # amplitude error, even when the forecast never crossed the threshold.
    actual = measure(target)
    for method, field in methods.items():
        predicted = measure(field)
        for j, name in enumerate(EVENTS):
            positive = valid[..., j] & truth[..., j]
            for day in ("all", issue):
                err = severity[day][name][method]
                for p, y in zip(predicted[..., j][positive], actual[..., j][positive], strict=True):
                    err.add(float(p), float(y))
    probs = dict(frequency=rate)
    for tag in ("best", "final"):
        p = data["prob_" + tag]
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("Invalid event probability.")
        alarms["warn_" + tag] = p >= cutoffs[tag]
        probs["prob_" + tag] = p
    for day, h, ids in [("all", 0, slice(None)), (issue, 0, slice(None)),
                        *(("all", 3*i+3, slice(i, i+1)) for i in range(24))]:
        for j, name in enumerate(EVENTS):
            m = valid[ids, :, j]
            observed = truth[ids, :, j][m]
            for method, alarm in alarms.items():
                a = alarm[ids, :, j][m]
                table[day, h, name, method] += np.bincount(2*observed.astype(int) + a, minlength=4)
            for method, p in probs.items():
                q = p[ids, :, j][m].astype(float)
                brier[day, h, name, method] += np.array([len(q), np.square(q-observed).sum(), q.sum(), observed.sum()])
                if day == "all" and h == 0:
                    calibration[name, method] += reliability(q, observed)


def event_summary(table, brier):
    result = {}
    for (day, h, name, method), cells in table.items():
        tn, fp, fn, tp = map(int, cells)
        stats = result.setdefault(day, {}).setdefault(str(h or "all"), {}).setdefault(name, {})
        stats[method] = dict(tp=tp, fp=fp, tn=tn, fn=fn, miss_rate=fn/(tp+fn) if tp+fn else None,
                             pod=tp/(tp+fn) if tp+fn else None, far=fp/(tp+fp) if tp+fp else None,
                             csi=tp/(tp+fn+fp) if tp+fn+fp else None)
    for (day, h, name, method), (n, loss, total, hits) in brier.items():
        result[day][str(h or "all")][name][method] = dict(count=int(n), brier=float(loss/n) if n else None,
                forecast_rate=float(total/n) if n else None, observed_rate=float(hits/n) if n else None)
    return result


def score(archive, replay, training, cache, run, issued, selection_sha, issue_sha, output):
    torch.set_num_threads(4)
    plan = read_json(PLAN)
    selection = pinned(training / "selection.json", selection_sha)
    records = pinned(issued / "issued.json", issue_sha)
    if (records["selection_sha256"] != selection_sha or records["future_targets_read"] is not False
            or records["control_sha256"] != PAIR_SHA):
        raise ValueError("Unfrozen scoring attempt.")
    cutoffs = {tag: selection["results"]["events"][tag]["detail"]["cutoffs"] for tag in ("best", "final")}
    meta = pinned(cache / "manifest.json", selection["identity"]["cache"])
    reference = read_arrays(verified(cache / "reference.npz", meta["files"]["reference.npz"]))
    climate = StationClimatology.load(verified(run / "direct/station_climatology.npz", plan["normalization_sha256"]))
    pinned(replay / "dataset.json", REPLAY_SHA)
    station = ObservationDataset(replay)
    pairs = archive / "final-paired"
    base = pinned(pairs / "comparison.json", PAIR_SHA)
    for k, val in METRICS.items():
        verified(pairs / (k + "-metrics.json"), val)
    grid = build_grid(4)
    stats = defaultdict(lambda: defaultdict(_Errors))
    table = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    brier = defaultdict(lambda: np.zeros(4))
    severity = defaultdict(lambda: defaultdict(lambda: defaultdict(_Errors)))
    calibration = defaultdict(lambda: np.zeros((10, 3)))
    isobars = defaultdict(lambda: defaultdict(_Errors))
    counts = Counter()
    for issue, groups in zip(ISSUES, _issue_sources(pairs, _sources(pairs)), strict=True):
        key, day = issue.isoformat(), issue.strftime("%Y%m%dT%H%M%SZ")
        info, original = records["receipts"][key], base["scope"][key]
        data = read_arrays(verified(issued / (day + ".npz"), info["sha256"]))
        if (not np.array_equal(data["xyz"], grid.xyz) or not np.array_equal(data["pressure_pa"], AXIS)
                or not np.array_equal(data["station_latlon"], station.latlon)
                or not np.array_equal(data["leads"], np.arange(0, 73, 3))
                or info["history"] != original["surface_input_sha256"] or info["profile"] != original["profile_input_sha256"]):
            raise ValueError("Different axes or causal inputs.")
        print("scoring", day, flush=True)
        profile = columns(groups, issue)
        if sum(map(len, profile.values())) != original["common_pairs"]:
            raise ValueError("Different number of targets.")
        vectors = defaultdict(dict)
        for identity, band, row, values in scores_for_wind(data, grid, issue, profile):
            counts[row.variable + ("_height" if band is not None else "_no_height")] += 1
            add(stats, day, row.lead, row.variable, band, row.observed, values)
            if row.pressure in AXIS:
                add(isobars, day, row.lead, row.variable, str(int(row.pressure)), row.observed, values)
            vectors[identity][row.variable] = row, band, values
        for pair in vectors.values():
            if len(pair) != 2:
                continue
            (u, band, eu), (v, _, ev) = pair["u"], pair["v"]
            errors = {k: math.hypot(eu[k] - u.observed, ev[k] - v.observed) for k in eu.keys() & ev.keys()}
            add(stats, day, u.lead, "vector", band, 0., errors)
        target, valid, methods, limits, rate = station_arrays(archive, issue, original, data, station, climate, reference)
        events(table, brier, severity, calibration, day, target, valid, methods, limits, rate, data, cutoffs)
        for i, j, v in np.argwhere(valid):
            values = {k: a[i, j, v] for k, a in methods.items() if np.isfinite(a[i, j, v])}
            if any(k not in values for k in (*POINT, "control", "direct")):
                raise ValueError("Missing predicted station value.")
            add(stats, day, int(3*i + 3), NATIVE_VARIABLES[v], None, target[i, j, v], values)
    output.mkdir(exist_ok=False)
    totals = {}
    units = dict(zip(NATIVE_VARIABLES, UNITS), u="m s-1", v="m s-1", vector="m s-1")
    with (output / "paired.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask", "issue", "lead", "height", "variable", "unit", "method", "count", "rmse", "mae", "bias"])
        for (mask, day, h, band, name), group in sorted(stats.items()):
            if len({x.count for x in group.values()}) != 1:
                raise ValueError("Unequal paired support.")
            for method, err in sorted(group.items()):
                score = err.result()
                if name == "vector":
                    score["bias"] = None
                writer.writerow([mask, day, h or "all", band, name, units[name], method, score["count"],
                                 score["rmse"], score["mae"], score["bias"]])
                if day == "all" and not h:
                    totals.setdefault(mask, {}).setdefault(name, {}).setdefault(band, {})[method] = score
    with (output / "isobars.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask", "issue", "lead", "pressure_pa", "variable", "method", "count", "rmse", "mae", "bias"])
        for (mask, day, h, pa, name), group in sorted(isobars.items()):
            if pa == "all":
                continue
            if len({x.count for x in group.values()}) != 1:
                raise ValueError("Unequal isobaric support.")
            for method, err in sorted(group.items()):
                row = err.result()
                writer.writerow([mask, day, h or "all", pa, name, method, row["count"], row["rmse"], row["mae"], row["bias"]])
    event_scores = event_summary(table, brier)
    with (output / "calibration.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["event", "method", "lower", "upper", "count", "mean_probability", "observed_rate"])
        for (event, method), bins in sorted(calibration.items()):
            if bins[:, 0].sum() != event_scores["all"]["all"][event][method]["count"]:
                raise ValueError("Reliability support changed.")
            for i, (n, prob, hits) in enumerate(bins):
                writer.writerow([event, method, i/10, (i+1)/10, int(n), prob/n if n else None, hits/n if n else None])
    for day, fields in severity.items():
        for name, methods in fields.items():
            for method, err in methods.items():
                entry = event_scores[day]["all"][name][method]
                if err.count != entry["tp"] + entry["fn"]:
                    raise ValueError("Tail magnitude support changed.")
                entry["observed_tail"] = err.result()
    atomic_json(output / "events.json", event_scores)
    atomic_json(output / "summary.json", dict(counts=dict(counts), totals=totals, cutoffs=cutoffs,
                selection_sha256=selection_sha, issued_sha256=issue_sha, scientific_acceptance=False,
                retrospective=True, controls="NOAA LTM profiles, train month stations, last available observation"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("archive", "replay", "training", "cache", "run", "issued", "selection_sha", "issue_sha", "output"):
        parser.add_argument(arg, type=str if arg.endswith("_sha") else Path)
    score(**vars(parser.parse_args()))
