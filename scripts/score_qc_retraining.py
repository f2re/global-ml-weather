"""Common-target diagnostics across the archived and QC-screened experiments."""
import argparse
from collections import Counter, defaultdict
import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from global_weather.joint_monthly_verification import persistence_surface
from global_weather.joint_observation_inference import ReplaySurfaceHistory
from global_weather.observation_data import NATIVE_VARIABLES, ObservationDataset, UNITS
from global_weather.pipeline.io import atomic_json, read_arrays, read_json, sha256
from global_weather.profile_layer_verification import DENSITY, RD, SCALAR_UNITS, _Errors, _air
from global_weather.station_climatology import StationClimatology
from scripts.compare_direct_wind import _height_band
from scripts.evaluate_qc_retraining import REPLAY_SHA, SURFACE_SHA
from scripts.prepare_qc_retraining import ISSUES, START, STOP, HOUR, pinned
from scripts.score_trained_wind_heights import _issue_sources, _sources
from scripts.score_wind_campaign_fields import checked

ARCHIVE = [
    ("4df3f0245d55f17a4d07be42fc7bdda7ece1c149873c31043c928fd1d8639656",
     "bd8e6bd046556940cc49f5f301ba8ea726978789d2feb94b06ef10cf566b6a73",
     "1442063f33d7f2fa1941321fb54aa3880fcb08b58bc72ca0823bce918d2527dd"),
    ("923f0535786f5be557adedc875a7e52ed669d75eb9aa569a363382c1b5153e58",
     "3e7f9d8cebfef26368697c4c0f4ab9b584e470238d44acf526d1019cdafe3d26",
     "4f96113601286eccb44f3bd6b20fd12c7142ae8719a833d19ed7e81ae37a92c5"),
]
MODELS = ("old_control10", "old_direct10", "old_control493", "old_direct221",
          "qc_control10", "qc_direct10", "qc_control_best", "qc_direct_best")
UNITS_BY_FIELD = dict(zip(NATIVE_VARIABLES, UNITS), **SCALAR_UNITS)


def accumulate(stats, name, lead, band, column):
    observation, *forecasts, climate, persistence = column
    if len(forecasts) != len(MODELS):
        raise ValueError("Incomplete forecast set.")
    if climate is None or any(value is None for value in column[:-1]):
        return
    methods = dict(zip(MODELS, forecasts, strict=True))
    methods["month"] = climate
    for sample in ("monthly", "monthly_persistence"):
        if sample == "monthly_persistence":
            if persistence is None:
                break
            methods["persistence"] = persistence
        for level in (("all", band) if band is not None else ("all",)):
            for hour in (0, lead):
                key = (sample, name, level, hour)
                for model, value in methods.items():
                    stats[key][model].add(float(value), float(observation))


def common(groups):
    """Only persistence may differ across experiments with distinct initial observations."""
    pools = []
    for stream in groups:
        pool = {}
        for key, items in stream:
            for identity, item in items.items():
                if (key, identity) in pool:
                    raise ValueError("Duplicate identity.")
                pool[key, identity] = item
        pools.append(pool)
    for key in sorted(set.intersection(*(set(pool) for pool in pools))):
        row = pools[-1][key][0]
        controls = dict(row.controls)
        values = [row.observed]
        for i, pool in enumerate(pools):
            direct, control = pool[key]
            if (replace(direct, predicted=row.predicted, controls=row.controls) != row
                    or dict(direct.controls).get("climatology") != controls.get("climatology")
                    or (i >= 2 and direct.controls != row.controls)):
                raise ValueError("Mismatched target, climate or QC persistence.")
            values.extend((control, direct.predicted))
        yield row, values + [controls.get("climatology"), controls.get("persistence")]


def profiles(stats, paths, inventory, summaries):
    streams = [_issue_sources(root, _sources(root)) for root in paths]
    for issue, groups in zip(ISSUES, zip(*streams, strict=True), strict=True):
        columns = defaultdict(dict)
        for row, values in common(groups):
            column = columns[row.group, row.provider, row.latitude, row.longitude, row.pressure]
            if row.issue != issue or row.variable in column:
                raise ValueError("Ambiguous pressure level or cycle.")
            column[row.variable] = row, values
            inventory["common_" + row.variable] += 1
        count = sum(map(len, columns.values()))
        if not count or any(count > s["scope"][issue.isoformat()]["common_pairs"] for s in summaries):
            raise ValueError("Invalid profile intersection.")
        inventory["common_" + issue.isoformat()] = count
        for column in columns.values():
            band = _height_band(column["geopotential"][0].observed) if "geopotential" in column else None
            for name, (row, values) in column.items():
                accumulate(stats, name, row.lead, band, values)
            if "temperature" in column and "specific_humidity" in column:
                t, temperatures = column["temperature"]
                densities = []
                for temp, q in zip(temperatures, column["specific_humidity"][1], strict=True):
                    tv = _air(temp, q) if temp is not None and q is not None else None
                    densities.append(t.pressure / (RD * tv) if tv else None)
                accumulate(stats, DENSITY, t.lead, band, densities)


def percentiles(training, months):
    """Research thresholds per station and month, based only on complete measured train bins."""
    calendar = np.array([(START + i * HOUR).month for i in range(1, STOP)])
    thresholds = {}
    for month in months:
        selected = np.flatnonzero(calendar == month) + 1
        x, m = training.values[selected], training.mask[selected]
        for station in range(x.shape[1]):
            t = x[:, station, 0][m[:, station, 0]]
            speed = np.hypot(x[:, station, 2], x[:, station, 3])[m[:, station, 2:4].all(axis=1)]
            if len(t) >= 100:
                thresholds[month, station, 'cold'], thresholds[month, station, 'heat'] = np.percentile(t, [5, 95])
            if len(speed) >= 100:
                thresholds[month, station, 'wind'] = np.percentile(speed, 95)
    return thresholds


def event_scores(tables):
    result = {}
    for (event, lead, model), cells in tables.items():
        tn, fp, fn, tp = map(int, cells)
        scores = dict(tn=tn, fp=fp, fn=fn, tp=tp, detection=tp / (tp + fn) if tp + fn else None,
                      miss=fn / (tp + fn) if tp + fn else None,
                      false_alarm_ratio=fp / (tp + fp) if tp + fp else None,
                      csi=tp / (tp + fp + fn) if tp + fp + fn else None)
        result.setdefault(event, {}).setdefault(str(lead or "all"), {})[model] = scores
    return result


def events(tables, thresholds, month, lead, target, mask, models):
    for station in range(len(target)):
        for event in ('cold', 'heat', 'wind'):
            threshold = thresholds.get((month, station, event))
            if threshold is None:
                continue
            if event == 'wind':
                if not mask[station, 2:4].all():
                    continue
                values = [math.hypot(*x[station, 2:4]) for x in (target, *models)]
            else:
                if not mask[station, 0]:
                    continue
                values = [x[station, 0] for x in (target, *models)]
            if not all(math.isfinite(x) for x in values):
                continue
            observed, *predicted = [x < threshold if event == 'cold' else x > threshold for x in values]
            for name, forecast in zip((*MODELS, "month", "persistence"), predicted, strict=True):
                for hour in (0, lead):
                    tables[event, hour, name][2 * int(observed) + int(forecast)] += 1


def station_fields(stats, roots, summaries, run, data, inventory):
    pinned(data / "replay/dataset.json", REPLAY_SHA)
    native = pinned(data / "surface/dataset.json", SURFACE_SHA)
    replay = ObservationDataset(data / "replay")
    training = ObservationDataset(data / "surface")
    history = ReplaySurfaceHistory(replay, training, START)
    thresholds = percentiles(training, {t.month for t in ISSUES})
    tables = defaultdict(lambda: [0, 0, 0, 0])
    physics = {}
    expected = "a3190cf5a50a96eff05846e5284759525d1f241b4492f1c1d9019938578b0b3e"
    for variant in ("control", "direct"):
        identity = read_json(run / variant / "complete.json")["identity"]
        if (identity["station_climatology_sha256"] != expected
                or sha256(run / variant / "station_climatology.npz") != expected):
            raise ValueError("Station anomaly scales or monthly reference changed.")
    climate = StationClimatology.load(run / "control/station_climatology.npz")
    if (climate.metadata["joint_train_provenance"]["surface_dataset_sha256"] != sha256(data / "surface/dataset.json")
            or replay.manifest["stations"] != native["stations"]):
        raise ValueError("Wrong monthly reference or station axis.")
    for issue in ISSUES:
        key = issue.isoformat()
        tag = issue.strftime("%Y%m%dT%H%M%SZ")
        hour = (issue - START) // HOUR
        predictions = []
        for stage, (folders, summary) in enumerate(zip(roots, summaries, strict=True)):
            scope = summary["scope"][key]
            if stage >= 2 and scope["replay_surface"]["dataset_sha256"] != sha256(data / "replay/dataset.json"):
                raise ValueError("Wrong replay.")
            for folder, label in zip(folders, ("control", "layer"), strict=True):
                target = folder / tag
                meta = read_json(target / "completion.json")
                payload = read_arrays(checked(target, "forecast.npz", scope["forecast_sha256"][label]))
                if (meta["issue_time"] != key or meta["future_targets_read"] is not False
                        or meta["forecast_npz_sha256"] != scope["forecast_sha256"][label]
                        or (stage < 2 and MODELS[len(predictions)] !=
                            "old_" + ("control" if label == "control" else "direct") + str(meta["checkpoint_epoch"]))
                        or meta["checkpoint_sha256"] != scope["checkpoint_sha256"][label]
                        or meta["surface_units"] != list(UNITS) or meta["surface_variables"] != list(NATIVE_VARIABLES)
                        or not np.array_equal(payload["station_latlon"], replay.latlon)
                        or payload["surface"].shape != (25, len(replay.latlon), len(NATIVE_VARIABLES))
                        or not np.array_equal(payload["lead_hours"], np.arange(0, 73, 3))
                        or not payload["surface_issue_mask"].all() or not np.isfinite(payload["surface"]).all()):
                    raise ValueError("Forecast station inventory or geometry changed.")
                physics.setdefault(key, {})[MODELS[len(predictions)]] = {
                    k: meta["diagnostic_physics"][k] for k in
                    ("continuity_residual", "hydrostatic_residual", "specific_humidity", "omega_boundary")}
                predictions.append(payload["surface"])
        inputs = read_arrays(checked(roots[-1][0] / tag, "inputs.npz", summaries[-1]["scope"][key]["surface_input_sha256"]))
        values, mask = history.history(issue)
        if (not np.array_equal(inputs["station_latlon"], replay.latlon)
                or not np.array_equal(inputs["surface"], values) or not np.array_equal(inputs["surface_mask"], mask)):
            raise ValueError("Inconsistent persistence inputs.")
        persistence = persistence_surface(inputs["surface"], inputs["surface_mask"])
        for index in range(1, 25):
            lead = index * 3
            month = (issue + lead * HOUR).month - 1
            reference = np.where(climate.monthly_counts[month] > 0, climate.monthly[month], np.nan)
            events(tables, thresholds, month + 1, lead, replay.values[hour + lead], replay.mask[hour + lead],
                   [*(x[index] for x in predictions), reference, persistence])
            for station, v in np.argwhere(replay.mask[hour + lead]):
                name = NATIVE_VARIABLES[v]
                inventory["observed_" + name] += 1
                if climate.monthly_counts[month, station, v] == 0:
                    inventory["no_train_month_" + name] += 1
                    continue
                previous = persistence[station, v]
                values = [replay.values[hour + lead, station, v],
                          *(x[index, station, v] for x in predictions), climate.monthly[month, station, v],
                          float(previous) if np.isfinite(previous) else None]
                accumulate(stats, name, lead, None, values)
    return event_scores(tables), physics


def compare(run, data, old, forecasts, output):
    groups = read_json(forecasts / "groups.json")
    selection = read_json(forecasts / "selection.json")
    paths = [old.parent / "test-paired", old / "validation-best-paired"]
    roots = [[folder / f"{tag}-{variant}-forecasts" for variant in ("control", "direct")]
             for folder, tag in ((old.parent, "test"), (old, "validation-best"))]
    for path, expected in zip(paths, ARCHIVE, strict=True):
        for name, checksum in zip(("comparison", "control-metrics", "layer-metrics"), expected, strict=True):
            pinned(path / f"{name}.json", checksum)
    for tag in ("final", "validation"):
        paths.append(forecasts / groups[tag]["pairs"])
        roots.append([forecasts / name for name in groups[tag]["forecasts"]])
    summaries = [read_json(folder / "comparison.json") for folder in paths]
    for i, summary in enumerate(summaries):
        if (summary["target_split"] != "test" or summary["climatology_sha256"] != summaries[0]["climatology_sha256"]
                or set(summary["scope"]) != {issue.isoformat() for issue in ISSUES}):
            raise ValueError("Different test protocol.")
        if i >= 2:
            tag = "final" if i == 2 else "validation"
            if summary["dataset_sha256"] != sha256(run / "joint/dataset.json"):
                raise ValueError("Different joint dataset.")
            for key, scope in summary["scope"].items():
                if (scope["checkpoint_sha256"] != {label: selection[variant][tag]["sha256"]
                        for label, variant in (("control", "control"), ("layer", "direct"))}
                        or any(scope[k] != summaries[2]["scope"][key][k]
                               for k in ("profile_input_sha256", "surface_input_sha256"))):
                    raise ValueError("Different checkpoints or causal inputs.")
    stats, inventory = defaultdict(lambda: defaultdict(_Errors)), Counter()
    profiles(stats, paths, inventory, summaries)
    diagnostics, physics = station_fields(stats, roots, summaries, run, data, inventory)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "events.json", diagnostics)
    atomic_json(output / "physics.json", physics)
    totals = {}
    with (output / "paired.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mask", "variable", "unit", "height_km", "lead_h", "model", "count", "rmse", "mae", "bias"))
        for (sample, name, band, lead), scores in sorted(stats.items()):
            for model, errors in scores.items():
                metrics = errors.result()
                writer.writerow((sample, name, UNITS_BY_FIELD[name], band, lead or "all", model,
                                 metrics["count"], metrics["rmse"], metrics["mae"], metrics["bias"]))
                if lead == 0 and band in ("all", ">25"):
                    totals.setdefault(sample, {}).setdefault(name + "_" + band, {})[model] = metrics
    atomic_json(output / "summary.json", dict(totals=totals, counts=dict(inventory), selection=selection,
                source_sha256=[sha256(path / "comparison.json") for path in paths],
                archived_inputs_differ=True, retrospective=True, scientific_acceptance=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "data", "old", "forecasts", "output"):
        parser.add_argument(arg, type=Path)
    compare(**vars(parser.parse_args()))
