"""AV20: read one guarded year of joint station measurements, without copies."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from global_weather import aviation_observations as aviation
from global_weather import station_pressure_qc, station_variable_qc
from global_weather.observation_data import VARIABLES, UNITS
from global_weather.pipeline.dataset import utc
from global_weather.providers import ghcnh
from scripts.aviation_archive import HOUR, YEARS
from scripts.aviation_archive_decode import annual_sources

CHANNELS = VARIABLES + aviation.CHANNELS
CHANNEL_UNITS = UNITS + aviation.UNITS
QC_POLICY = dict(pressure=station_pressure_qc.POLICY["version"],
                 native=station_variable_qc.POLICY["version"],
                 aviation="aviation_observations.decode",
                 sampling="native hourly mean, aviation latest, (hour-1h,hour]",
                 duplicates="conflicts masked per timestamp, U/V paired",
                 assumed_latency_minutes=60, annual_reset=True)
NATIVE = len(VARIABLES)
_FIELDS = (*ghcnh.FIELDS, "wind_speed", "wind_direction")


def _lines(path, ref):
    """Hash decompressed PSV bytes in the same pass as the bounded CSV reader."""
    size = ref["bytes"]
    if not 0 < size <= 100_000_000 or path.is_symlink():
        raise ValueError("Invalid annual source")
    total = 0
    digest = sha256()
    read = gzip.open if path.suffix == ".gz" else open
    with read(path, "rb") as stream:
        for block in iter(lambda: stream.readline(1024**2), b""):
            total += len(block)
            if total > size or len(block) >= 1024**2:
                raise ValueError("Oversized GHCNh file or row")
            digest.update(block)
            yield block.decode("utf-8-sig" if total == len(block) else "utf-8")
    if total != size or digest.hexdigest() != ref["sha256"]:
        raise ValueError("GHCNh source hash mismatch")


def _native_positions(header):
    fields = {}
    for key in _FIELDS:
        if key in header:
            fields[key] = tuple(header.index(key + suffix) for suffix in
                                ("", "_Measurement_Code", "_Quality_Code", "_Source_Code"))
    return fields


def _native(row, positions, qc):
    """Same provider units, flags, calm and meteorological direction as ghcnh.read_records."""
    obs = {}
    for key, (i, m, q, s) in positions.items():
        if not row[i]:
            continue
        if row[m].strip() in {"E", "D", "I"} or not ghcnh.qc_good(row[q], row[s]):
            qc["native_provider_rejected"] += 1
            continue
        try:
            val = float(row[i])
        except ValueError:
            qc["native_invalid"] += 1
            continue
        if not math.isfinite(val):
            qc["native_invalid"] += 1
            continue
        if key in ghcnh.FIELDS:
            name, _, factor, offset = ghcnh.FIELDS[key]
            physical = val * factor + offset
            if not math.isfinite(physical):
                qc["native_invalid"] += 1
                continue
            obs[name] = physical
        elif (key == "wind_speed" and 0 <= val <= 150) or (key == "wind_direction" and 0 <= val <= 360):
            obs[key] = val
        else:
            qc["native_invalid"] += 1
    speed = obs.pop("wind_speed", None)
    direction = obs.pop("wind_direction", None)
    if speed == 0 or (speed is not None and direction is not None):
        theta = math.radians(direction or 0)
        obs["u10"], obs["v10"] = -speed * math.sin(theta), -speed * math.cos(theta)
    return obs


def _put_aviation(row, pos, qc, x, ready, seconds, hour):
    # Most recent eligible observation in (hour-1, hour]. Conflicts stay masked.
    for i, value in aviation.decode(row, pos, qc).items():
        if seconds < aviation.DURATIONS[i] * 3600:
            continue
        col, at = NATIVE + i, seconds + 3600
        old = ready[hour, col]
        if at > abs(old):
            x[hour, col], ready[hour, col] = value, at
        elif at == old and np.float32(value) != x[hour, col]:
            x[hour, col], ready[hour, col] = 0., -at
            qc["duplicate_conflict"] += 1


def _aggregate(rows, qc, x, ready):
    # The two screens use only simultaneous fields and earlier available values.
    excluded = set()
    for mod in (station_pressure_qc, station_variable_qc):
        for entry in mod.screen_station(rows.values(), qc):
            excluded.add(entry["record"]["observation_id"])
    sums = np.zeros((len(x), NATIVE), np.float64)
    counts = np.zeros(sums.shape, np.int32)
    for (seconds, name), row in rows.items():
        if row["observation_id"] in excluded:
            continue
        h, j = (seconds + 3599) // 3600, VARIABLES.index(name)
        sums[h, j] += row["value"]
        counts[h, j] += 1
        ready[h, j] = max(ready[h, j], seconds + 3600)
    np.divide(sums, counts, out=x[:, :NATIVE], where=counts > 0)


def _station(task):
    station, year, src, start, hours = task
    shape = (hours, len(CHANNELS))
    x, ready = np.zeros(shape, np.float32), np.zeros(shape, np.int32)
    qc = Counter()
    sid = station["id"]
    name = f"GHCNh_{sid}_{year}.psv"
    annual_sources(sid, {name: src}, year)
    acquired = utc(src["acquired_at"])
    reader = csv.reader(_lines(Path(src["path"]), src), delimiter="|")
    header = next(reader)
    if len(set(header)) != len(header):
        raise ValueError("Ambiguous GHCNh header")
    pos = aviation.indices(header) if set(header).intersection(aviation.FIELDS) else {}
    fields = _native_positions(header)
    station_id, date, lat, lon = (header.index(k) for k in ("STATION", "DATE", "LATITUDE", "LONGITUDE"))
    elev = header.index("ELEVATION") if "ELEVATION" in header else None
    rows, conflicts = {}, set()
    for row in reader:
        if len(row) != len(header):
            qc["wrong_width"] += 1
            continue
        try:
            stamp = datetime.fromisoformat(row[date].replace("Z", "+00:00"))
            stamp = (stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None
                     else stamp.astimezone(timezone.utc))
            same = (row[station_id] == sid and float(row[lat]) == station["latitude"]
                    and float(row[lon]) == station["longitude"])
        except ValueError:
            qc["malformed"] += 1
            continue
        if not same or stamp.year != year or stamp > acquired or stamp.microsecond:
            qc["invalid_time_or_geometry"] += 1
            continue
        sec = int((stamp - start).total_seconds())
        h = (sec + 3599) // 3600
        if not 0 < h < hours:
            continue
        qc["reports"] += 1
        _put_aviation(row, pos, qc, x, ready, sec, h)
        try:
            z = float(row[elev]) if elev is not None else None
            if z is not None and (not math.isfinite(z) or z == -999.9):
                z = None
        except ValueError:
            z = None
        when, available = stamp.isoformat(), (stamp + HOUR).isoformat()
        for var, value in _native(row, fields, qc).items():
            key = (sec, var)
            if key in conflicts:
                continue
            rec = dict(variable=var, value=value, units=UNITS[VARIABLES.index(var)],
                       latitude=station["latitude"], longitude=station["longitude"],
                       observed_at=when, available_at=available, elevation_m=z,
                       observation_id=f"GHCNh/{sid}/{when}/{var}")
            if key in rows and rows[key] != rec:
                for v in (("u10", "v10") if var in ("u10", "v10") else (var,)):
                    conflicts.add((sec, v))
                    rows.pop((sec, v), None)
                qc["native_conflict"] += 1
                continue
            rows[key] = rec
    _aggregate(rows, qc, x, ready)
    ready[ready < 0] = 0
    return x, ready, qc


def decode_year(stations, sources, year, workers=4):
    """Return values, mask, ready seconds since Jan 1 UTC, counts, on [hour, station, 22].

    Pass ordered frozen station dictionaries and the verified surface.json 'surface'
    mapping. Read only this calendar year. Do not use issues crossing its boundaries.
    The caller applies the 12 h window, receipt test, 72 h targets and split guards.
    """
    if year not in YEARS or not 1 <= workers <= 16 or not 1 <= len(stations) <= 241:
        raise ValueError("Expected 2005–2026, 1–16 workers and 1–241 station rows")
    if len({s["id"] for s in stations}) != len(stations):
        raise ValueError("Duplicate station")
    start = utc(f"{year}-01-01T00:00:00Z")
    end = min(utc(f"{year+1}-01-01T00:00:00Z"), utc("2026-10-01T00:00:00Z"))
    hours = (end - start) // HOUR
    shape = (hours, len(stations), len(CHANNELS))
    values, ready = np.zeros(shape, np.float32), np.zeros(shape, np.int32)
    jobs, ids = [], []
    qc = Counter()
    for j, s in enumerate(stations):
        ref = sources.get(f"GHCNh_{s['id']}_{year}.psv")
        if ref is None:
            qc["missing_station_year"] += 1
            continue
        ids.append(j)
        jobs.append((s, year, ref, start, hours))

    def collect(results):
        for j, (x, r, counts) in zip(ids, results, strict=True):
            values[:, j], ready[:, j] = x, r
            qc.update(counts)

    if workers == 1 or len(jobs) <= 1:
        collect(map(_station, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(_station, jobs))
    return values, ready > 0, ready, dict(qc)
