"""Audit actual post-QC support, selected hours and all train-only anomaly inverses."""
import argparse
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np

from global_weather.joint_observation_data import JointObservationDataset
from global_weather.joint_observation_training import _config, supported_issues
from global_weather.observation_data import NATIVE_VARIABLES
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.profile_normalization import load_normalization
from global_weather.profile_physics import parse_policy
from global_weather.station_climatology import StationClimatology
from global_weather.vertical import PROFILE_VARIABLES


def normalization(data, norm):
    provenance = data.station_climatology_provenance()
    first, stop = provenance['native_rows']
    times = [data.surface_start + timedelta(hours=i) for i in range(first, stop)]
    x, mask = data.surface.values[first:stop], data.surface.mask[first:stop]
    climate = StationClimatology.fit(x, mask, times, np.ones(len(times), bool))
    by_variable = {}
    months = np.array([t.month - 1 for t in times])
    for v, name in enumerate(NATIVE_VARIABLES):
        actual = x[:, :, v]
        support = mask[:, :, v]
        baseline = climate.monthly[months, :, v]
        normalized = (actual - baseline) / climate.std[v]
        restored = baseline + normalized * climate.std[v]
        error = float(np.abs(restored - actual)[support].max())
        std = float(normalized[support].astype(float).std())
        if not np.isclose(std, 1, atol=1e-5) or error > (.02 if v >= 4 else .0001):
            raise ValueError(f"Station inverse or dispersion failed for {name}.")
        by_variable[name] = dict(accepted_hours=int(support.sum()), normalized_std=std, inverse_max=error,
                                 raw_std=climate.metadata['raw_stds'][v], scale=float(climate.std[v]),
                                 missing_station_months=int((climate.monthly_counts[:, :, v] == 0).sum()))
    profile = {}
    for v, name in enumerate(PROFILE_VARIABLES[:5]):
        values = norm.mean[:, v] + norm.std[:, v]
        scores = norm.normalize(v, values, norm.pressure_pa)
        decoded = norm.inverse(v, scores, norm.pressure_pa)
        if not np.allclose(scores, 1) or not np.allclose(values, decoded):
            raise ValueError("GraphCast inverse failed.")
        profile[name] = dict(levels=len(values), inverse_max=float(np.max(np.abs(decoded-values))))
    return dict(native=by_variable, graphcast=profile, provenance=provenance)


def audit(run, norms, output):
    data = JointObservationDataset(run / "joint")
    data.surface.require_pressure_qc()
    norm = load_normalization(read_json(norms))
    preflight = read_json(run / "preflight.json")
    if (sha256(norms) != preflight["manifest_sha256"]["norm"]
            or sha256(run / "joint/dataset.json") != preflight["manifest_sha256"]["joint"]):
        raise ValueError("Wrong training inputs.")
    config = _config(read_json(run / "control.json"))
    policy = parse_policy(config["physical_policy"])
    direct = _config(read_json(run / "direct.json"))
    for key, value in config.items():
        if key not in ("experiment_id", "direct_wind_momentum") and direct[key] != value:
            raise ValueError(f"Unmatched configurations: {key}")
    result = normalization(data, norm)
    result.update(scientific_acceptance=False, preflight_sha256=sha256(run / "preflight.json"))
    for split in ("train", "validation"):
        dates = supported_issues(data, split, config[f"max_{split}_issues"], 72)
        if dates != [utc(x["utc"]) for x in preflight["selected"][split]]:
            raise ValueError("Changed issue selection.")
        totals = Counter()
        rows = []
        for issue in dates:
            report = {}
            _, m, _, ym, inputs, targets = data.sample(
                issue, config["max_records_per_window"], target_limit=config["max_profile_targets_per_window"],
                policy=policy, report=report)
            if any(utc(r["available_at"]) > issue or not issue-timedelta(hours=12) < utc(r["observed_at"]) <= issue
                   for r in inputs):
                raise ValueError("Noncausal profile selection.")
            if not m.any() or not ym.any() or not inputs or not targets:
                raise ValueError("An entire measured branch is missing.")
            for source, group in (("history", inputs), ("target", targets)):
                counts = Counter(row["variable"] for row in group)
                report[source].pop("examples")
                report[source]["counts"] = dict(counts)
                totals.update({source + "_" + key: value for key, value in counts.items()})
                totals.update({source + "_" + key: value for key, value in report[source]["reasons"].items()})
            rows.append(dict(issue=issue.isoformat(), profile=report, native_history=m.sum((0, 1)).tolist(),
                             native_targets=ym.sum((0, 1)).tolist()))
        result[split] = {"totals": dict(totals), "issues": rows}
        print(split, totals, flush=True)
    data.verify()
    norm.verify_sources()
    atomic_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "norms", "output"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
