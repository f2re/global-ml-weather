"""Create disjoint development windows for the WE-20261215 readouts."""
import argparse
from datetime import timedelta
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.joint_observation_data import _validate_issue
from global_weather.joint_observation_training import load_frozen
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.profile_physics import _collocation
from global_weather.station_extreme_heads import features
from global_weather.wind_readout import trajectory, wind_examples, STEP
from scripts.prepare_qc_retraining import pinned

PLAN = Path("experiments/measured-profile-scale/wind-extremes.json")
GAP = timedelta(hours=84)


def select(dates, prior, cap):
    eligible = []
    for issue in sorted(dates):
        if (not eligible or issue - eligible[-1] >= GAP) and all(abs(issue - t) >= GAP for t in prior):
            eligible.append(issue)
    if len(eligible) < 2:
        raise ValueError("No disjoint calendar.")
    return [eligible[i] for i in np.linspace(0, len(eligible)-1, min(cap, len(eligible)), dtype=int)]


def load(run):
    plan = read_json(PLAN)
    pinned(run / "joint/dataset.json", plan["data_manifest_sha256"])
    pinned(run / "direct.json", plan["config_sha256"])
    ref = read_json(run / "direct/best.json")
    if ref["epoch"] != 10 or ref["sha256"] != plan["checkpoint_sha256"]:
        raise ValueError("Different frozen direct trajectory.")
    model, data = load_frozen(run / "joint", run / "direct")
    identity = model.frozen_metadata["identity"]
    if (identity["commit"] != plan["git_sha"] or identity["norm_sha256"] != plan["graphcast_sha256"]
            or identity["station_climatology_sha256"] != plan["normalization_sha256"]):
        raise ValueError("Different joint source or normalization.")
    return model, data


def admit(data, dates, policy):
    """Availability is decided solely on the original issue-time information."""
    accepted, absent = [], []
    for issue in dates:
        _, mask, profiles = data.forecast_history(issue, limit=2000, policy=policy)
        if mask.any() and profiles:
            accepted.append(issue)
        else:
            absent.append(dict(issue=issue.isoformat(), station_scalars=int(mask.sum()), profiles=len(profiles)))
    if not accepted:
        raise ValueError("No complete joint histories in split.")
    return accepted, absent


def measure(x):
    x = np.asarray(x, dtype=np.float64)
    return np.stack((x[..., 0], x[..., 0], np.hypot(x[..., 2], x[..., 3])), -1)


def valid_events(mask):
    return np.stack((mask[..., 0], mask[..., 0], mask[..., 2] & mask[..., 3]), -1)


def triggers(x, limits):
    return measure(x) * [-1, 1, 1] > limits * [-1, 1, 1]


def reference(data):
    """Per station-month p05, p95, p95 and actual train prevalence, with strict ties."""
    first, stop = data.station_climatology_provenance()["native_rows"]
    months = np.array([(data.surface_start + timedelta(hours=i)).month for i in range(first, stop)])
    shape = (12, len(data.surface.latlon), 3)
    limits, rate = np.full(shape, np.nan), np.full(shape, np.nan)
    for month in range(12):
        inds = np.flatnonzero(months == month + 1) + first
        values, valid = measure(data.surface.values[inds]), valid_events(data.surface.mask[inds])
        for station in range(shape[1]):
            for j, q in enumerate((5, 95, 95)):
                series = values[:, station, j][valid[:, station, j]]
                if len(series) >= 100:
                    cutoff = limits[month, station, j] = np.percentile(series, q)
                    rate[month, station, j] = np.mean(series < cutoff if not j else series > cutoff)
    return limits, rate


def months(issue):
    return np.array([(issue + i * STEP).month - 1 for i in range(1, 25)])


def station_examples(model, data, issue, raw, mask, frames, target, valid, limits):
    base = np.stack([f.native_physical.cpu().numpy() for f, *_ in frames[1:]])
    x = features(raw, mask, base, data.surface.latlon, model.surface_monthly.cpu().numpy(),
                 model.surface_scales.cpu().numpy(), issue)
    cutoff = limits[months(issue)]
    y = np.where(valid, target, 0.)
    return dict(x=x, base=base, y=y, valid=valid, event=triggers(y, cutoff),
                support=valid_events(valid) & np.isfinite(cutoff), limits=cutoff)


def save_split(root, kind, split, records):
    if not records:
        raise ValueError("No support.")
    result = {k: np.concatenate([row[k] for row in records]) for k in records[0]}
    if kind == "station":
        result = {k: x.reshape(-1, x.shape[-1]) for k, x in result.items()}
    for k, values in result.items():
        if k != "limits" and not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {kind} {k}.")
    print(split, kind, len(result["x"]), flush=True)
    np.savez(root / f"{kind}-{split}.npz", **result)


def prepare(run, output):
    torch.set_num_threads(4)
    output.mkdir(exist_ok=False)
    plan = read_json(PLAN)
    old = pinned(run / "preflight.json", plan["calendar_sha256"])
    model, data = load(run)
    limits, rate = reference(data)
    np.savez(output / "reference.npz", limits=limits, rate=rate, scales=model.surface_scales.cpu().numpy())
    calendar, missing = {}, {}
    for split in ("train", "validation"):
        prior = [utc(row["utc"]) for row in old["selected"][split]]
        dates = select(data.issues(split), prior, plan["caps"][split])
        dates, missing[split] = admit(data, dates, model.physical_policy)
        print("unavailable", split, missing[split], flush=True)
        calendar[split] = [t.isoformat() for t in dates]
        station, wind = [], []
        for i, issue in enumerate(dates):
            if _validate_issue(issue, 72, boundaries=data.boundaries)[1] != split:
                raise ValueError("Wrong split.")
            raw, mask, target, valid, inputs, targets = data.sample(
                issue, limit=2000, target_limit=4000, policy=model.physical_policy)
            if any(not issue < utc(t["observed_at"]) <= issue + 24 * STEP for t in targets):
                raise ValueError("Wrong target window.")
            frames = list(trajectory(model, issue, raw, mask, inputs))
            station.append(station_examples(model, data, issue, raw, mask, frames, target, valid, limits))
            example = wind_examples(model, frames, targets, issue)
            if example:
                phi = {_collocation(r): r["value"] for r in targets
                       if r["variable"] == "geopotential" and _collocation(r) is not None}
                example["high"] = np.array([phi.get(_collocation(r), 0.) > 25000 * 9.80665
                                            for r in targets if r["variable"] in ("u", "v")])
                wind.append(example)
            del frames
            print(split, i+1, len(dates), issue, len(inputs), len(targets), flush=True)
        save_split(output, "station", split, station)
        save_split(output, "wind", split, wind)
        del station, wind
    data.verify()
    model.normalization.verify_sources()
    model.climatology.verify_sources()
    atomic_json(output / "manifest.json", dict(
        issues=calendar, unavailable=missing, plan=sha256(PLAN),
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        files={p.name: sha256(p) for p in output.glob("*.npz")},
        modules={p: sha256(Path(p)) for p in ("global_weather/station_extreme_heads.py",
                "global_weather/wind_readout.py", "scripts/prepare_wind_extremes.py")},
        parent=model.frozen_metadata["identity"], scientific_acceptance=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    prepare(**vars(parser.parse_args()))
