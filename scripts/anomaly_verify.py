"""Retrospective comparisons of sealed anomaly forecasts on the direct-10 archive.

The caller verifies and freezes the complete new candidate inventory before calling
evaluate. This module authenticates the older control inventory independently.
"""
from pathlib import Path
import re

import numpy as np
import torch

from global_weather.analysis.batched_profile_operator import predict_profiles_batched
from global_weather.joint_monthly_verification import _climate_frame
from global_weather.joint_observation_data import admitted_profiles
from global_weather.observations import utc
from global_weather.pipeline.io import read_arrays, read_json
from global_weather.wind_readout import frames_for_scoring
from scripts.aviation_assimilation import profile_scores, station_scores
from scripts.energy_extremes import pairs, skill
from scripts.energy_issuance import CASES, HOUR, LEADS, PRESSURE, WP, stamp
from scripts.energy_score import pool, stability
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stability_score import wind_bands

CONTROL = "6c408a62d06a2de2adfe9c1929460116dcc8414712b31296cded8308a04d6ce2"
RESERVED = {"base", "interface", "analysis", "noaa", "climate", "persistence",
            "observed", "threshold", "n", "by_lead", "issues"}
GROUPS = {
    "matched": ("matched", "full"),
    "upper": ("upper", "full"),
    "stations": ("stations", "full"),
    "station_norm": ("stations", "climate"),
    "persistence": ("matched", "persistence"),
    "upper_persistence": ("upper", "persistence"),
    "station_persistence": ("stations", "persistence"),
}


def _control(prior):
    summary = pinned(prior / "interface/summary.json", CONTROL)
    boundary = pinned(prior / "interface/sealed.json", summary["sealed"])
    profile = pinned(prior / "scores/sealed.json", boundary["parent"])
    issued = pinned(prior / "issued/issued.json", profile["parent"])
    expected = {stamp(t, arm) for t, arm in CASES}
    if (issued["wp_sha256"] != WP or issued["target_windows_read"] is not False
            or profile["target_windows_read"] is not False or boundary["targets_read_in_this_run"] is not False
            or any(set(m["cases"]) != expected for m in (issued, profile, boundary))):
        raise ValueError("Prior issue set or forecast barrier changed")
    return issued["cases"], boundary["cases"]


def _load(prior, folder, candidates, key, inventory):
    issued, boundary = inventory
    files = issued[key]

    def old(name):
        return verified(prior / "issued" / key / name, files[name])

    base = read_arrays(old("base.npz"))
    heads = read_arrays(old("surface_heads.npz"))
    if not np.array_equal(heads["baseline"], base["stations"], equal_nan=True):
        raise ValueError("Independent station baseline changed")
    control = read_arrays(verified(prior / "interface" / (key + ".npz"), boundary[key]["sha256"]))
    fields = {"base": base["profiles"], "interface": control["interface"]}
    stations = {"base": base["stations"], "analysis": heads["analysis"]}
    for name in candidates:
        arrays = read_arrays(folder / key / (name + ".npz"))
        fields[name], stations[name] = arrays["profiles"], arrays["stations"]
        for group in (fields, stations):
            x = group[name]
            if (x.shape != group["base"].shape or x.dtype.kind != "f" or np.isinf(x).any()
                    or not np.isfinite(x[..., :5]).any(axis=tuple(range(1, x.ndim-1))).all()):
                raise ValueError(f"Malformed forecast or missing frames for {name} in {key}")
    return fields, stations, read_json(old("profiles.json")), read_arrays(old("surface.npz"))


def _vectors(model, fields, matched, rows, issue, bands):
    """Use one velocity operator and one common mask for all event scores.

    Keep target timestamps and measured height labels through the support filter.
    No lead bin may be assigned by row number after filtering.
    """
    paired = pairs(rows)
    lookup = {id(r): band for band, subset in bands.items() for r in subset}
    labels = np.array([lookup.get(id(r), "unknown") for r in paired[::2]], dtype=str)
    hours = np.array([(utc(r["observed_at"])-issue)/HOUR for r in paired[::2]])
    if not ((hours > 0) & (hours <= 72)).all():
        raise ValueError("Target outside the forecast window")
    ends = LEADS[np.searchsorted(LEADS, hours, side="left")]
    values = {"observed": np.asarray([r["value"] for r in paired], float).reshape(-1, 2)}
    valid = np.isfinite(values["observed"]).all(-1)
    mask = torch.from_numpy(matched)
    for name, x in fields.items():
        frames = frames_for_scoring(torch.from_numpy(x), mask, issue)
        pred, available = predict_profiles_batched(frames, model.grid, PRESSURE, paired)
        values[name] = pred.numpy().astype(float).reshape(-1, 2)
        valid &= available.numpy().reshape(-1, 2).all(-1)
    return {k: v[valid] for k, v in values.items()}, ends[valid], labels[valid]


def _events(vectors, *, upper=False, lead=None, band=None):
    """Pool counts, never the conditional rates. Null means no denominator."""
    batches = []
    for values, ends, labels in vectors:
        use = np.ones(len(ends), bool)
        if upper or band is not None:
            use &= labels == ("gt25" if upper else band)
        if lead is not None:
            use &= ends == lead
        batches.append({k: x[use] for k, x in values.items()})
    data = {k: np.concatenate([b[k] for b in batches], axis=0) for k in batches[0]}
    result = skill(data, threshold=30.)
    result["issues"] = sum(bool(len(b["observed"])) for b in batches)
    for name in data.keys() - {"observed"}:
        counts = result[name]
        counts["far"] = counts["false"]/counts["alerts"] if counts["alerts"] else None
        counts["pod"] = counts["hits"]/result["observed"] if result["observed"] else None
    return result


def _case(model, data, climate, archive, issue, arm, forecasts):
    fields, stations, history, surface = forecasts
    common = np.logical_and.reduce([np.isfinite(x) for x in fields.values()])
    physical = stability(fields, common)
    for status in physical.values():
        status["passed"] = (not any(status["over150"]) and abs(status["delta48_72"]) < 10
                            and status["max_hydro"] < .2)
    fields["noaa"] = np.stack([_climate_frame(model, issue + int(h)*HOUR).profiles.numpy() for h in LEADS])
    matched = common & np.isfinite(fields["noaa"])
    raw = data.profile.records(issue, issue + 72*HOUR, split="test")
    rows = admitted_profiles(raw, len(raw), policy=model.physical_policy)
    bands = wind_bands(rows)
    vectors = _vectors(model, fields, matched, rows, issue, bands)

    def compare(subset):
        # These sealed four dates all have upper targets. Fail on a changed archive.
        return profile_scores(model, fields, matched, history, subset,
                              expected_arms=tuple(fields), issue=issue)

    result = dict(issue=issue.isoformat(), arm=arm, stability=physical,
                  matched=compare(rows), upper=compare(bands["gt25"]),
                  stations=station_scores(archive, stations, surface, climate,
                                          expected_arms=tuple(stations), issue=issue))
    for key in ("strong", "strong_upper"):
        upper = key == "strong_upper"
        result[key] = _events([vectors], upper=upper)
        result[key]["by_lead"] = {str(h): _events([vectors], upper=upper, lead=h) for h in LEADS[1:]}
    return result, vectors


def _aggregate(cases, vectors, lead=None):
    summary = {name: pool(cases, group, ref=ref, lead=lead)
               for name, (group, ref) in GROUPS.items()}
    summary["strong"] = _events(vectors, lead=lead)
    summary["strong_upper"] = _events(vectors, upper=True, lead=lead)
    return summary


def evaluate(model, data, climate, archive, prior, folder, *, candidates):
    """Score all controls and candidates. Exclude January cold from all pooling."""
    prior, folder = Path(prior), Path(folder)
    if (not isinstance(candidates, (list, tuple)) or not candidates
            or any(not isinstance(k, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", k) for k in candidates)
            or len(set(candidates)) != len(candidates) or RESERVED.intersection(candidates)):
        raise ValueError("Require distinct candidate names disjoint from controls")
    inventory = _control(prior)
    cases, vectors = {}, []
    for issue, arm in CASES:
        key = stamp(issue, arm)
        cases[key], batch = _case(model, data, climate, archive, issue, arm,
                                  _load(prior, folder, candidates, key, inventory))
        if arm == "both":
            vectors.append(batch)
        print("Verified", key, flush=True)

    pooled = _aggregate(cases, vectors)
    pooled["by_lead"] = {str(h): _aggregate(cases, vectors, lead=h) for h in LEADS[1:]}
    pooled["bands"] = {band: _events(vectors, band=band) for band in wind_bands([])}
    return dict(cases=cases, pooled=pooled, candidates=list(candidates), control_sha256=CONTROL,
                retrospective=True, scientific_acceptance=False,
                interpretation="24 three-hour bins (h-3,h]. Matched NOAA mask. "
                "Station norm is training-month climatology. IGRA events use unique co-located U/V. "
                "Bands require unique measured geopotential. No confidence claim from four seen dates.")
