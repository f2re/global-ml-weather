"""Post hoc diagnostics for the three frozen Mesh-4 wind comparisons. No inference."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from global_weather.joint_monthly_verification import persistence_surface
from global_weather.joint_observation_inference import ReplaySurfaceHistory
from global_weather.observation_data import NATIVE_VARIABLES, UNITS, campaign_bounds
from global_weather.observations import utc
from global_weather.pipeline.io import artifact, atomic_json, read_arrays, read_json, sha256
from global_weather.profile_layer_verification import DENSITY, RD, SCALAR_UNITS, _Errors, _air
from scripts.compare_direct_wind import _height_band
from scripts.score_trained_wind_heights import _issue_sources, _sources, _verify_reference

STAGES = ("test", "epoch500", "validation-best")
MODELS = ("control10", "direct10", "control500", "direct500", "control493", "direct221")
ISSUES = tuple(utc(f"2026-{day}T00:00:00Z") for day in ("02-12", "05-14", "08-13"))


def checked(root, filename, digest, limit=512 * 1024**2):
    return artifact(root, {"path": filename, "sha256": digest}, limit=limit)


def add(stats, variable, units, lead, band, values, climate):
    # Columns are observation, six forecasts, monthly reference and optionally persistence.
    observed, *predictions = values
    names = (*MODELS, climate, "persistence")
    for support, size in (("monthly", 7), ("monthly_and_persistence", 8)):
        if any(value is None for value in values[:size + 1]):
            continue
        for hour, height in (("all", "all"), (lead, "all"), ("all", band)):
            if height is None:
                continue
            key = (support, variable, units, hour, height)
            for name, prediction in zip(names[:size], predictions[:size], strict=True):
                stats[key][name].add(float(prediction), float(observed))


def common_rows(stages):
    # Join using the actual target identity, never the position within a file.
    pools = []
    for groups in stages:
        rows = {}
        for group, matched in groups:
            for identity, item in matched.items():
                key = group, identity
                if key in rows:
                    raise ValueError("Repeated target identity")
                rows[key] = item
        pools.append(rows)
    for key in sorted(set.intersection(*(set(pool) for pool in pools))):
        row = pools[0][key][0]
        values = [row.observed]
        for pool in pools:
            direct, control = pool[key]
            if replace(direct, predicted=row.predicted) != row:
                raise ValueError("Changed observation or control across epochs")
            values.extend((control, direct.predicted))
        refs = dict(row.controls)
        yield row, [*values, refs.get("climatology"), refs.get("persistence")]


def profile_scores(stats, pairs, summaries):
    streams = [_issue_sources(root, _sources(root)) for root in pairs]
    for issue, groups in zip(ISSUES, zip(*streams, strict=True), strict=True):
        columns = defaultdict(dict)
        for row, values in common_rows(groups):
            if row.issue != issue:
                raise ValueError("Wrong profile verification cycle")
            column = columns[row.group, row.provider, row.latitude, row.longitude, row.pressure]
            if row.variable in column:
                raise ValueError("Ambiguous profile collocation")
            column[row.variable] = (row, values)
        total = sum(map(len, columns.values()))
        if not total or any(total > s["scope"][issue.isoformat()]["common_pairs"] for s in summaries):
            raise ValueError("Invalid profile intersection")
        for column in columns.values():
            phi = column.get("geopotential")
            band = _height_band(phi[0].observed) if phi else None
            for row, values in column.values():
                add(stats, row.variable, SCALAR_UNITS[row.variable], row.lead, band, values, "NOAA")
            if "temperature" in column and "specific_humidity" in column:
                temp, temperatures = column["temperature"]
                densities = []
                for t, q in zip(temperatures, column["specific_humidity"][1], strict=True):
                    tv = _air(t, q) if t is not None and q is not None else None
                    densities.append(temp.pressure / RD / tv if tv else None)
                add(stats, DENSITY, "kg m-3", temp.lead, band, densities, "NOAA")


def station_data(path, digest):
    manifest = read_json(checked(path, "dataset.json", digest))
    if (manifest["variables"] != list(NATIVE_VARIABLES) or manifest["units"] != list(UNITS)
            or manifest["data_kind"] != "real" or manifest["campaign"] != "extended_2023_2026"):
        raise ValueError("Unexpected native dataset")
    file = checked(path, "hourly.npz", manifest["hourly_sha256"], 3 * 1024**3)
    arrays = read_arrays(file, limit=3 * 1024**3)
    return SimpleNamespace(root=path, manifest=manifest, values=arrays["values"], mask=arrays["mask"])


def station_scores(stats, root, archive, summaries, runs):
    base = root.parent.parent / "development-256"
    joint = read_json(checked(base / "joint-dataset", "dataset.json", summaries[0]["dataset_sha256"]))
    frozen = station_data(base / "surface-dataset", joint["fingerprint"]["surface_dataset_sha256"])
    provenance = summaries[0]["scope"][ISSUES[0].isoformat()]["replay_surface"]
    replay = station_data(archive, provenance["dataset_sha256"])
    start, train_end, test_start, end, _ = campaign_bounds(replay.manifest["campaign"])
    axis = ReplaySurfaceHistory(replay, frozen, start)
    if axis.provenance != provenance or len(axis.columns) != 241:
        raise ValueError("Wrong replay archive")
    stations = frozen.manifest["stations"]
    coords = np.array([[s["latitude"], s["longitude"]] for s in stations], dtype=np.float32)
    # Match the training climatology's trailing hourly window, excluding the first partial hour.
    stop = (train_end - start) // timedelta(hours=1)
    months = np.array([(start + timedelta(hours=i)).month for i in range(1, stop)])
    diagnostics = {}
    for issue in ISSUES:
        key = issue.isoformat()
        tag = issue.strftime("%Y%m%dT%H%M%SZ")
        if not test_start <= issue < issue + timedelta(hours=72) < end:
            raise ValueError("Invalid test issue")
        offset = (issue - start) // timedelta(hours=1)
        forecasts = []
        diagnostics[key] = {}
        for stage, summary, run in zip(STAGES, summaries, runs, strict=True):
            scope = summary["scope"][key]
            if scope["replay_surface"] != provenance:
                raise ValueError("Changed native target archive")
            for variant, label in (("control", "control"), ("direct", "layer")):
                folder = run / f"{stage}-{variant}-forecasts" / tag
                meta = read_json(folder / "completion.json")
                name = MODELS[len(forecasts)]
                if (meta["issue_time"] != key or meta["surface_variables"] != list(NATIVE_VARIABLES)
                        or meta["surface_units"] != list(UNITS) or meta["future_targets_read"] is not False
                        or name != variant + str(meta["checkpoint_epoch"])
                        or meta["checkpoint_sha256"] != scope["checkpoint_sha256"][label]
                        or meta["forecast_npz_sha256"] != scope["forecast_sha256"][label]):
                    raise ValueError("Unexpected checkpoint or native forecast")
                data = read_arrays(checked(folder, "forecast.npz", scope["forecast_sha256"][label]))
                if (not np.array_equal(data["station_latlon"], coords)
                        or not np.array_equal(data["lead_hours"], np.arange(0, 73, 3))
                        or data["surface"].shape != (25, 241, 6) or not data["surface_issue_mask"].all()
                        or not np.isfinite(data["surface"]).all()):
                    raise ValueError("Invalid native output")
                forecasts.append(data["surface"])
                diagnostics[key][name] = meta["diagnostic_physics"]["continuity_residual"]
        inputs = read_arrays(checked(root.parent / "test-control-forecasts" / tag, "inputs.npz",
                                     summaries[0]["scope"][key]["surface_input_sha256"]))
        if not np.array_equal(inputs["station_latlon"], coords):
            raise ValueError("Inconsistent station order")
        persistence = persistence_surface(inputs["surface"], inputs["surface_mask"])
        for index in range(1, 25):
            lead = index * 3
            hour = offset + lead
            month = (issue + timedelta(hours=lead)).month
            select = months == month
            valid = frozen.mask[1:stop][select]
            count = valid.sum(axis=0)
            total = np.where(valid, frozen.values[1:stop][select], 0).sum(axis=0, dtype=float)
            for station, var in np.argwhere(replay.mask[hour, axis.columns] & (count > 0)):
                prev = persistence[station, var]
                observed = replay.values[hour, axis.columns[station], var]
                values = [observed, *(f[index, station, var] for f in forecasts),
                          total[station, var] / count[station, var], prev if np.isfinite(prev) else None]
                add(stats, NATIVE_VARIABLES[var], UNITS[var], lead, None, values, "train_month")
    axis.verify()
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    runs = (args.root.parent, args.root, args.root)
    pairs = [run / f"{stage}-paired" for stage, run in zip(STAGES, runs, strict=True)]
    summaries = [read_json(path / "comparison.json") for path in pairs]
    for summary in summaries:
        _verify_reference(summaries[0], summary)
        if summary["target_split"] != "test" or set(map(utc, summary["scope"])) != set(ISSUES):
            raise ValueError("Wrong forecast set")
    stats = defaultdict(lambda: defaultdict(_Errors))
    profile_scores(stats, pairs, summaries)
    diagnostics = station_scores(stats, args.root, args.archive, summaries, runs)
    args.output.mkdir(exist_ok=False)
    with (args.output / "fields.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("support", "variable", "unit", "lead_upper_h", "height_km", "method",
                         "count", "rmse", "mae", "bias"))
        for key, methods in stats.items():
            for name, errors in methods.items():
                result = errors.result()
                writer.writerow((*key, name, *(result[k] for k in ("count", "rmse", "mae", "bias"))))
    atomic_json(args.output / "audit.json", {
        "scientific_acceptance": False, "issues": list(diagnostics), "continuity_residual": diagnostics,
        "sources": {stage: {f.name: sha256(f) for f in path.glob("*.json")}
                    for stage, path in zip(STAGES, pairs, strict=True)},
        "target_archive": summaries[0]["scope"][ISSUES[0].isoformat()]["replay_surface"],
        "fields_sha256": sha256(args.output / "fields.csv"),
    })


if __name__ == "__main__":
    main()
