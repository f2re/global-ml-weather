"""AV20U. Stream verified annual IGRA archives into sparse pressure columns."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess

import numpy as np

from global_weather.pipeline.dataset import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256, write_arrays
from global_weather.profile_graphcast_normalization import _reference
from global_weather.profile_physics import EPSILON, saturation_pressure_water
from global_weather.providers import igra
from global_weather.providers.upper_air import G0, wind_components
from global_weather.vertical import PRESSURE_HPA
from scripts.aviation_archive import FORMAT, HOUR, SPLITS, _blocks, checked, split_for

PLAN = Path("experiments/measured-profile-scale/aviation-profile-history.json")
AXIS = np.array(PRESSURE_HPA) * 100
INDEX = {int(p): i for i, p in enumerate(AXIS)}


def values(row, report):
    """Use the provider conversions and the same permissive gross RH screen as WP."""
    t = row.get("temperature_k", np.nan)
    p = row["pressure_pa"]
    q = row.get("specific_humidity", np.nan)
    if np.isfinite(q):
        if p < 30000:
            report["q_pressure_excluded"] += 1
            q = np.nan
        elif not 123 < t < 332 or p*q/(EPSILON+(1-EPSILON)*q) > 2*saturation_pressure_water(t):
            report["q_gross_error"] += 1
            q = np.nan
    if "wind_speed_ms" in row:
        u, v = wind_components(row["wind_speed_ms"], row["wind_direction_deg"])
    else:
        u, v = row.get("u_ms", np.nan), row.get("v_ms", np.nan)
    return t, q, u, v, G0*row.get("geopotential_height_m", np.nan)


def column(block, acquired, report):
    lines = block.splitlines()
    head, _ = igra._header(lines[0].decode("ascii"))
    if not head["nominal_time"]:
        report["unknown_nominal"] += 1
        return None
    nominal = utc(head["nominal_time"])
    lat, lon = head["launch_latitude"], head["launch_longitude"]
    if nominal.hour not in (0, 12) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        report["off_cycle_or_unlocated"] += 1
        return None
    launch = utc(head["launch_time"]) if head["launch_time"] else nominal
    report["actual_launch" if head["launch_time"] else "nominal_fallback"] += 1
    surface = set()
    chosen = {}
    for line in lines[1:]:
        if len(line) < 51:
            raise ValueError("Truncated IGRA level")
        p = int(line[9:15])
        if p not in INDEX and line[1:2] != b"1":
            continue
        row = igra._level(line.decode("ascii"), bool(head["launch_time"]))
        if row is None:
            report["provider_omitted"] += 1
            continue
        observed = int(launch.timestamp()) + row.get("elapsed_seconds", 0)
        if observed > acquired:
            report["after_acquisition"] += 1
            continue
        offset = observed - int(nominal.timestamp())
        if line[1:2] == b"1" and abs(offset) <= 2*3600 and 40000 <= p <= 112000:
            surface.add(p)
        if p not in INDEX:
            continue
        # Never choose among duplicate mandatory levels by value or by target error.
        mandatory = line[0:1] == b"1"
        if p in chosen:
            report["repeated_level"] += 1
            if mandatory == chosen[p][0]:
                chosen[p] = (mandatory, None, None)
                continue
            if not mandatory:
                continue
        chosen[p] = (mandatory, row, offset)
    ps = next(iter(surface)) if len(surface) == 1 else 0
    if not ps:
        report["missing_or_ambiguous_target_ps"] += 1
    x = np.full((37, 5), np.nan, dtype=np.float32)
    dt = np.zeros(37, dtype=np.int32)
    for p, (_, row, offset) in chosen.items():
        if row is not None:
            x[INDEX[p]] = values(row, report)
            dt[INDEX[p]] = offset
    return nominal, (lat, lon), x, dt, ps


def separate(x, dt, ps):
    """Input ages at nominal +11h and target offset at nominal −1h, in seconds."""
    age = 11*3600 - dt
    offset = 3600 + dt
    causal = (age >= 2*3600) & (age < 12*3600)
    target = (np.abs(offset) <= 2*3600) & (AXIS <= ps[:, None])
    return np.where(causal[..., None], x, np.nan), np.where(target[..., None], x, np.nan)


def station(task):
    root, source, output = task
    code = source["station"]
    if not igra.ID.fullmatch(code):
        raise ValueError("Invalid IGRA station")
    acquired = utc(source["source"]["acquired_at"]).timestamp()
    report = Counter()
    columns = {}
    for part in source["shards"]:
        path = checked(local_path(root, part["path"]), part["sha256"])
        count = 0
        with igra._stream(path) as stream:
            for year, block in _blocks(stream, code):
                if year != part["year"]:
                    raise ValueError("Wrong IGRA year")
                count += 1
                item = column(block, acquired, report)
                if item:
                    stamp = item[0]
                    if stamp in columns:
                        report["duplicate_nominal"] += 1
                        item = None
                    columns[stamp] = item
        if count != part["raw_profiles"]:
            raise ValueError("Incomplete annual shard")
        checked(path, part["sha256"])
        report["raw"] += count
    files = {}
    for split in SPLITS:
        # Both uses of a profile stay in the same guarded split.
        seq = [columns[t] for t in sorted(columns) if columns[t] and split_for(t-3*HOUR, t+9*HOUR) == split]
        if not seq:
            continue
        times, coords, x, dt, ps = map(np.asarray, zip(*seq))
        x, y = separate(x, dt, ps)
        ok = np.array([split_for(t-HOUR, t+85*HOUR) == split for t in times])
        keep = ok & np.isfinite(x).any((1, 2))
        common = dict(time=np.array([int(t.timestamp()) for t in times]), coord=coords, offset=dt)
        files[split] = {}
        for role, payload in (("inputs", dict(x=x[keep], **{k: v[keep] for k, v in common.items()})),
                              ("targets", dict(y=y, ps=ps, **common))):
            path = output/f"{code}-{split}-{role}.npz"
            write_arrays(path, **payload)
            files[split][role] = dict(path=path.name, sha256=sha256(path), rows=len(payload["time"]))
    return dict(station=code, qc=dict(report), files=files)


def prepare(annual, output, workers):
    plan = read_json(PLAN)
    source = read_json(checked(annual/"manifest.json", plan["data_manifest_sha256"]))
    if source["schema"] != "aviation-archive-v1" or source["igra_format"]["sha256"] != FORMAT:
        raise ValueError("Changed annual archive")
    checked(Path("assets/normalization/graphcast/SOURCES.json"), plan["normalization_sha256"])
    norm = _reference()
    if not 1 <= workers <= 8 or len(set(s["station"] for s in source["igra"])) != len(source["igra"]):
        raise ValueError("Wrong pool size or repeated station")
    output.mkdir(exist_ok=False)
    meta = dict(schema="av20u-columns-v1", plan=sha256(PLAN), graphcast=norm,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                annual=plan["data_manifest_sha256"], stations=[])
    tasks = [(annual, s, output) for s in source["igra"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for receipt in pool.map(station, tasks):
            meta["stations"].append(receipt)
            print(receipt["station"], receipt["qc"], flush=True)
    atomic_json(output/"manifest.json", meta)
    print("prepared", sha256(output/"manifest.json"), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("annual", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    prepare(**vars(parser.parse_args()))
