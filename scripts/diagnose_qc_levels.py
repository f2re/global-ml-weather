"""Post hoc IGRA diagnostics at exact standard pressures, without issuing any forecasts."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import math
from pathlib import Path

from global_weather.joint_observation_data import JointObservationDataset
from global_weather.joint_observation_training import _config, supported_issues
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.profile_layer_verification import _Errors
from global_weather.profile_physics import parse_policy, _collocation
from global_weather.vertical import PRESSURE_HPA, PROFILE_VARIABLES
from scripts.prepare_qc_retraining import ISSUES, pinned
from scripts.score_qc_retraining import MODELS, common, ARCHIVE
from scripts.score_trained_wind_heights import _issue_sources, _sources

VARIABLES = (*PROFILE_VARIABLES[:5], "wind_vector")
NAMES = (*MODELS, "month", "persistence")
PRIMARY = (24, 48, 72)
LEVELS = set(p * 100 for p in PRESSURE_HPA)


def training_support(run):
    """Count selected scalars, not independent launches or effective gradient weights."""
    dataset = JointObservationDataset(run / "joint")
    config = _config(read_json(run / "control.json"))
    policy = parse_policy(config["physical_policy"])
    totals = Counter()
    for issue in supported_issues(dataset, "train", config["max_train_issues"], 72):
        targets = dataset.sample(issue, config["max_records_per_window"], policy=policy,
                                 target_limit=config["max_profile_targets_per_window"])[-1]
        vectors = defaultdict(Counter)
        for row in targets:
            name = row["variable"]
            totals[name, row["pressure_pa"]] += 1
            if name in ("u", "v") and (key := _collocation(row)) is not None:
                vectors[key][name] += 1
        for key, counts in vectors.items():
            if counts["u"] == counts["v"] == 1:
                totals["wind_vector", key[3]] += 1
    dataset.verify()
    return totals


def differences(column):
    for name, values in column.items():
        actual, *outputs = values
        yield name, [None if x is None else x - actual for x in outputs]
    if "u" in column and "v" in column:
        u0, v0 = column["u"][0], column["v"][0]
        yield "wind_vector", [None if u is None or v is None else math.hypot(u - u0, v - v0)
                              for u, v in zip(column["u"][1:], column["v"][1:], strict=True)]


def accumulate(stats, column, pressure, lead):
    for name, errors in differences(column):
        if len(errors) != len(NAMES):
            raise ValueError("Incomplete comparison.")
        if any(x is None for x in errors):
            continue
        for level in ((0, int(pressure / 100)) if pressure in LEVELS else (0,)):
            for hour in (lead, 0):
                for model, error in zip(NAMES, errors, strict=True):
                    stats[name, level, hour, model].add(error, 0.)


def cell(stats, name, level, lead, method):
    key = (name, level, lead)
    score = stats.get((*key, method), _Errors()).result()
    if name == "wind_vector":
        score["bias"] = None
    for baseline in ("month", "persistence"):
        ref = stats.get((*key, baseline), _Errors()).result()
        if score["count"] != ref["count"]:
            raise ValueError("Unmatched support.")
        score["skill_" + baseline] = 1 - score["rmse"] / ref["rmse"] if ref["rmse"] else None
    return score


def report(run, old, evaluation, output):
    if (evaluation / "status").read_text().strip() != "complete":
        raise ValueError("Incomplete evaluation.")
    groups = read_json(evaluation / "forecasts/groups.json")
    result = read_json(evaluation / "results/summary.json")
    paths = [old.parent / "test-paired", old / "validation-best-paired"]
    paths.extend(evaluation / "forecasts" / groups[tag]["pairs"] for tag in ("final", "validation"))
    for path, checks in zip(paths[:2], ARCHIVE, strict=True):
        for name, expected in zip(("comparison", "control-metrics", "layer-metrics"), checks, strict=True):
            pinned(path / f"{name}.json", expected)
    if [sha256(p / "comparison.json") for p in paths] != result["source_sha256"]:
        raise ValueError("Different paired forecasts.")
    stats = defaultdict(_Errors)
    streams = [_issue_sources(root, _sources(root)) for root in paths]
    for issue, groups in zip(ISSUES, zip(*streams, strict=True), strict=True):
        columns = defaultdict(dict)
        for row, values in common(groups):
            column = columns[row.group, row.provider, row.latitude, row.longitude, row.pressure, row.lead]
            if row.issue != issue or row.variable in column:
                raise ValueError("Ambiguous IGRA sample.")
            column[row.variable] = values
        if sum(map(len, columns.values())) != result["counts"]["common_" + issue.isoformat()]:
            raise ValueError("Different target inventory.")
        for (*_, pressure, lead), column in columns.items():
            accumulate(stats, column, pressure, lead)
    for name in PROFILE_VARIABLES[:5]:
        for method in NAMES:
            recorded = result["totals"]["monthly_persistence"][name + "_all"][method]
            recalculated = cell(stats, name, 0, 0, method)
            if any(recorded[k] != recalculated[k] for k in ("count", "rmse", "bias", "mae")):
                raise ValueError("Profile totals do not reproduce paired scores.")
    support = training_support(run)
    output.mkdir(exist_ok=False)
    with gzip.open(output / "isobars.csv.gz", "xt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("variable", "pressure_hpa", "lead_h", "model", "train_selected", "count", "mae",
                         "rmse", "bias", "skill_month", "skill_persistence"))
        for name in VARIABLES:
            for level in PRESSURE_HPA:
                for lead in range(3, 73, 3):
                    for method in NAMES:
                        score = cell(stats, name, level, lead, method)
                        writer.writerow((name, level, lead, method, support[name, level * 100], *score.values()))
    totals = {name: {str(h or "all"): {m: cell(stats, name, 0, h, m) for m in NAMES}
                     for h in (0, *PRIMARY)} for name in VARIABLES}
    atomic_json(output / "primary.json", dict(totals=totals, scientific_acceptance=False,
                summary_sha256=sha256(evaluation / "results/summary.json"),
                supported_isobars={name: sum(bool(stats.get((name, z, 0, "month"))) for z in PRESSURE_HPA)
                                   for name in VARIABLES}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "old", "evaluation", "output"):
        parser.add_argument(arg, type=Path)
    report(**vars(parser.parse_args()))
