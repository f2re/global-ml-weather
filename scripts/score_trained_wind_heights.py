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
BASELINE_FORECASTS = ("epoch2_control", "epoch2_direct")


def _matched_groups(source, provenance):
    streams = [_rows(path, set(), Counter()) for path in source]
    for key, group in groupby(zip_longest(*streams), key=lambda pair: (pair[0] or pair[1]).group):
        matched = {}
        for before, after in group:
            if before is None or after is None or replace(before, predicted=after.predicted) != after:
                raise ValueError("Both forecasts must use the same observed rows and climate reference.")
            if after.identity in matched:
                raise ValueError("Duplicate observation identity within the profile.")
            matched[after.identity] = (after, before.predicted)
        yield key, matched
    if any(sha256(path) != receipt["sha256"] for path, receipt in zip(source, provenance, strict=True)):
        raise ValueError("The common-observation archive changed during verification.")


def _add(matched, stats, baseline=None):
    count = 0
    baseline_group = next(baseline, None) if baseline is not None else None
    for key, current in matched:
        earlier = {}
        if baseline is not None:
            while baseline_group is not None and baseline_group[0] < key:
                baseline_group = next(baseline, None)
            if baseline_group is None or baseline_group[0] != key:
                continue
            original = baseline_group[1]
            current = {identity: values for identity, values in current.items() if identity in original}
            for identity, (row, _) in current.items():
                old_row, old_control = original[identity]
                if replace(old_row, predicted=row.predicted) != row:
                    raise ValueError("The archived and extended forecasts describe different target rows.")
                earlier[identity] = (old_control, old_row.predicted)
        for row, band in _wind_records(item[0] for item in current.values()):
            if band is None:
                continue
            count += 1
            controls = dict(row.controls)
            estimates = dict(zip(FORECASTS, (current[row.identity][1], row.predicted, controls["climatology"]), strict=True))
            estimates.update(zip(BASELINE_FORECASTS, earlier.get(row.identity, ())))
            for issue in ("both", row.issue.isoformat()):
                for lead in ("all", row.lead):
                    for name, prediction in estimates.items():
                        stats["common_noaa", issue, lead, band, row.variable, name].add(prediction, row.observed)
                    if baseline is not None and "persistence" in controls:
                        for name, prediction in {**estimates, "persistence": controls["persistence"]}.items():
                            stats["common_persistence", issue, lead, band, row.variable, name].add(prediction, row.observed)
    if baseline is not None:
        # Exhaust it to verify its digests even when it has unmatched rows at the end.
        for _ in baseline:
            pass
    return count


def _sources(pairs):
    manifests = [read_json(pairs / f"{name}-metrics.json") for name in ("control", "layer")]
    return [file["inputs"] for file in manifests]


def _issue_sources(pairs, source_sets):
    for receipts in zip(*source_sets, strict=True):
        source = [artifact(pairs, receipt, limit=64 * 1024**2) for receipt in receipts]
        yield _matched_groups(source, receipts)


def score(pairs, output, baseline=None):
    summary = read_json(pairs / "comparison.json")
    source_sets = _sources(pairs)
    current = _issue_sources(pairs, source_sets)
    stats = defaultdict(_Errors)
    original_sources = None
    if baseline is None:
        n = sum(_add(source, stats) for source in current)
    else:
        original = read_json(baseline / "comparison.json")
        for field in ("target_split", "dataset_sha256", "climatology_sha256"):
            if original[field] != summary[field]:
                raise ValueError("Archived and extended comparisons use different verification protocols.")
        if original["scope"].keys() != summary["scope"].keys():
            raise ValueError("Archived and extended comparisons use different issues.")
        for issue, receipt in summary["scope"].items():
            for field in ("profile_input_sha256", "surface_input_sha256", "replay_surface"):
                if original["scope"][issue][field] != receipt[field]:
                    raise ValueError("Archived and extended forecasts started from different inputs.")
        original_sources = _sources(baseline)
        n = sum(_add(source, stats, earlier) for source, earlier in
                zip(current, _issue_sources(baseline, original_sources), strict=True))
    if not n:
        raise ValueError("No matched wind measurements at observed geopotential height.")

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    supports = ("common_noaa",) if baseline is None else ("common_noaa", "common_persistence")
    forecasts = FORECASTS if baseline is None else (*FORECASTS, *BASELINE_FORECASTS, "persistence")
    for support in supports:
        for issue in ("both", *summary["scope"]):
            for lead in ("all", *range(3, 73, 3)):
                for band in HEIGHT_BANDS:
                    for variable in ("u", "v"):
                        errors = {name: stats[support, issue, lead, band, variable, name].result() for name in forecasts}
                        rows.append({"issue": issue, "lead_upper_h": lead, "height_km": band, "variable": variable,
                                     "count": errors["control"]["count"],
                                     **({"support": support} if baseline is not None else {}),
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
        **({"baseline_comparison_sha256": sha256(baseline / "comparison.json"),
            "baseline_sources": dict(zip(("control", "direct"), original_sources, strict=True)),
            "support": {"common_noaa": "four neural forecasts and NOAA LTM",
                        "common_persistence": "four neural forecasts, NOAA LTM and causal persistence"}}
           if baseline is not None else {}),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    score(**vars(parser.parse_args()))
