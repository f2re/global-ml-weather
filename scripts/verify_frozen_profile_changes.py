"""Verify observed and predicted 12-hour changes along frozen forecasts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import timedelta
from hashlib import sha256 as hash_sha256
from itertools import groupby
import json
import math
import os
from pathlib import Path
import tempfile

from global_weather.pipeline.io import artifact, atomic_json, read_json, sha256
from global_weather.profile_layer_verification import _Errors, _rows
from global_weather.profile_physics import EPSILON, RD

CHANGE_LAG = timedelta(hours=12)
MAX_ACTIVE_ROWS = 250_000
VARIANTS = ("control", "layer")
DENSITY = "density_proxy"


def _retain(readings, key, value):
    """Mark repeated quantities at identical geometry and time as ambiguous."""
    readings[key] = None if key in readings else value


def _snapshot(records):
    readings = {}
    moisture = {}
    for index, row in enumerate(records):
        if index >= MAX_ACTIVE_ROWS:
            raise ValueError("Too many profile rows share a timestamp.")
        site = row.provider, row.latitude, row.longitude, row.pressure
        value = row.observed, row.predicted
        _retain(readings, (site, row.variable), value)
        if row.variable in ("temperature", "specific_humidity"):
            _retain(moisture, (site, row.profile, row.variable), value)
    for (site, profile, variable), temperatures in moisture.items():
        if variable != "temperature" or temperatures is None:
            continue
        humidities = moisture.get((site, profile, "specific_humidity"))
        if humidities is None or not all(t > 0 and 0 <= q < 1 for t, q in zip(temperatures, humidities)):
            continue
        densities = tuple(site[-1] / (RD * t * (1 + (1 / EPSILON - 1) * q))
                          for t, q in zip(temperatures, humidities))
        _retain(readings, (site, DENSITY), densities)
    return readings


def _bound_rows(path, issues, fingerprint):
    for row in _rows(path, issues, Counter()):
        key = (row.issue.isoformat(), row.when.isoformat(), row.provider, row.profile, row.identity,
               row.latitude, row.longitude, row.pressure, row.variable, row.observed)
        fingerprint.update(json.dumps(key, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n")
        yield row


def score_changes(path: Path, digest: str) -> tuple[str, dict]:
    """Use exact coordinate/pressure matches from two times of the same issue."""
    times, history = deque(), {}
    active_size = 0
    moments = defaultdict(_Errors)
    observed_squares, predicted_squares = Counter(), Counter()
    issues = set()
    fingerprint = hash_sha256()
    for when, group in groupby(_bound_rows(path, issues, fingerprint), key=lambda row: row.when):
        earlier = when - CHANGE_LAG
        while times and times[0] < earlier:
            active_size -= len(history.pop(times.popleft()))
        current = _snapshot(group)
        if active_size + len(current) > MAX_ACTIVE_ROWS:
            raise ValueError("The active set of profile observations exceeds its bound.")
        previous = history.get(earlier, {})
        for key, now in current.items():
            prior = previous.get(key)
            if prior is None or now is None:
                continue
            variable = key[-1]
            observed, predicted = (later - first for first, later in zip(prior, now))
            moments[variable].add(predicted, observed)
            observed_squares[variable] += observed ** 2
            predicted_squares[variable] += predicted ** 2
        times.append(when)
        history[when] = current
        active_size += len(current)
    if sha256(path) != digest:
        raise ValueError("Profile pair file changed during tendency verification.")
    if len(issues) != 1 or not moments:
        raise ValueError("Expected one issue with matched 12-hour profile changes.")
    return next(iter(issues)).isoformat(), {
        "sha256": digest,
        "observational_support_sha256": fingerprint.hexdigest(),
        "metrics": {variable: {
            "count": errors.count,
            "observed_change_rms": math.sqrt(observed_squares[variable] / errors.count),
            "predicted_change_rms": math.sqrt(predicted_squares[variable] / errors.count),
            "change_rmse": errors.result()["rmse"],
        } for variable, errors in moments.items()},
    }


def verify_changes(audit: Path, output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new measured change report.")
    results = {}
    for variant in VARIANTS:
        metrics = read_json(audit / f"{variant}-metrics.json")
        by_issue = {}
        for item in metrics["inputs"]:
            digest = item["sha256"]
            file = artifact(audit, item, limit=64 * 1024**2)
            issue, result = score_changes(file, digest)
            if issue in by_issue:
                raise ValueError("Duplicate issue in measured change verification.")
            by_issue[issue] = result
        results[variant] = by_issue
    supports = [{issue: (result["observational_support_sha256"],
                         {name: v["count"] for name, v in result["metrics"].items()})
                 for issue, result in results[variant].items()} for variant in VARIANTS]
    if not supports[0] or supports[0] != supports[1]:
        raise ValueError("Measured change comparisons require the same support in both variants.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".profile-changes-", dir=output.parent) as temporary:
        staged = Path(temporary) / "changes.json"
        atomic_json(staged, {
            "lag_hours": int(CHANGE_LAG.total_seconds() // 3600),
            "scope": "exact archive coordinates and pressures, two times within a single forecast",
            "scientific_acceptance": False,
            "results": results,
        })
        os.link(staged, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    verify_changes(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
