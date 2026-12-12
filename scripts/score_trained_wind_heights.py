"""Report trained wind errors against the control and NOAA at observed heights."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from itertools import groupby, zip_longest
from pathlib import Path

from global_weather.pipeline.io import artifact, atomic_json, read_json, sha256
from global_weather.profile_layer_verification import _Errors, _rows
from scripts.compare_direct_wind import HEIGHT_BANDS, _wind_records


FORECASTS = ("control", "direct", "noaa")


def _add(source, provenance, stats):
    streams = [_rows(path, set(), Counter()) for path in source]
    count = 0
    for _, group in groupby(zip_longest(*streams), key=lambda pair: (pair[0] or pair[1]).group):
        candidate, baseline = [], {}
        for before, after in group:
            if before is None or after is None or replace(before, predicted=after.predicted) != after:
                raise ValueError("Both forecasts must use the same observed rows and climate reference.")
            if after.identity in baseline:
                raise ValueError("Duplicate observation identity within the profile.")
            baseline[after.identity] = before.predicted
            candidate.append(after)
        for row, band in _wind_records(candidate):
            if band is None:
                continue
            count += 1
            estimates = (baseline[row.identity], row.predicted, dict(row.controls)["climatology"])
            for issue in ("both", row.issue.isoformat()):
                for lead in ("all", row.lead):
                    for name, prediction in zip(FORECASTS, estimates, strict=True):
                        stats[issue, lead, band, row.variable, name].add(prediction, row.observed)
    if any(sha256(path) != receipt["sha256"] for path, receipt in zip(source, provenance, strict=True)):
        raise ValueError("The common-observation archive changed during verification.")
    return count


def score(pairs, output):
    manifests = [read_json(pairs / f"{name}-metrics.json") for name in ("control", "layer")]
    summary = read_json(pairs / "comparison.json")
    source_sets = [file["inputs"] for file in manifests]
    stats = defaultdict(_Errors)
    n = 0
    for receipts in zip(*source_sets, strict=True):
        source = [artifact(pairs, receipt, limit=64 * 1024**2) for receipt in receipts]
        n += _add(source, receipts, stats)
    if not n:
        raise ValueError("No matched wind measurements at observed geopotential height.")

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for issue in ("both", *summary["scope"]):
        for lead in ("all", *range(3, 73, 3)):
            for band in HEIGHT_BANDS:
                for variable in ("u", "v"):
                    errors = {name: stats[issue, lead, band, variable, name].result() for name in FORECASTS}
                    rows.append({"issue": issue, "lead_upper_h": lead, "height_km": band, "variable": variable,
                                 "count": errors["control"]["count"],
                                 **{f"{name}_rmse_m_s": error["rmse"] for name, error in errors.items()}})
    path = output / "height-rmse.csv"
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(output / "method.json", {
        "comparison_sha256": sha256(pairs / "comparison.json"),
        "sources": dict(zip(("control", "direct"), source_sets, strict=True)),
        "height": "Exact collocated IGRA geopotential / 9.80665",
        "lead": "right endpoint of 3 h bin; forecasts scored at measured time",
        "common_count": n, "csv_sha256": sha256(path), "scientific_acceptance": False,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    score(**vars(parser.parse_args()))
