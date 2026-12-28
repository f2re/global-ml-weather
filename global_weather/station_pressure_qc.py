"""Causal, research-only screening of native GHCNh pressures, before binning."""
from bisect import bisect_right
from collections import Counter, deque
from datetime import timedelta
from itertools import groupby
import json
import math

from .pipeline.dataset import utc
from .pipeline.io import digest

PS = "surface_pressure"
MSLP = "mslp"
POLICY = {
    "version": "ghcnh-pressure-qc-1",
    "range_pa": {PS: [10000, 120000], MSLP: [85000, 110000]},
    "jump_hours_pa": [[3, 3000], [12, 5000]],
    "unpaired_sea_envelope_pa": [92000, 108000],
    "layer_virtual_temperature_k": [220, 330],
    "pair_tolerance_pa": 1500,
    "height_range_m": [-500, 9000],
    "gravity_m_s2": 9.80665,
    "dry_air_gas_constant_j_kg_k": 287.05,
}


def _height(row):
    if row.get("instrument_height_verified") is True and row.get("pressure_reference_elevation_m") is not None:
        return row["pressure_reference_elevation_m"], "pressure_reference_elevation_m"
    z = row.get("elevation_m")
    return (None, "missing") if z in (None, -999.9) else (z, "station_proxy")


def _check_height(row, sea, details, reasons, counts):
    z, source = _height(row)
    counts["height_" + source] += 1
    details["height_source"] = source
    if z is None:
        return
    low, high = POLICY["height_range_m"]
    if type(z) not in (float, int) or not low <= z <= high:
        reasons.append("invalid_height")
        return
    # Hydrostatic envelope only. Do not convert, fill or adjust either measurement.
    exponent = -POLICY["gravity_m_s2"] * z / POLICY["dry_air_gas_constant_j_kg_k"]
    lower, upper = sorted(math.exp(exponent / t) for t in POLICY["layer_virtual_temperature_k"])
    details["height_m"] = z
    if sea is None:
        counts["height_only"] += 1
        p_min, p_max = POLICY["unpaired_sea_envelope_pa"]
        lo, hi = p_min * lower, p_max * upper
        reason = "height_envelope"
    else:
        counts["paired"] += 1
        details["mslp_id"] = sea["observation_id"]
        details["mslp_pa"] = sea["value"]
        tolerance = POLICY["pair_tolerance_pa"]
        lo, hi = sea["value"] * lower - tolerance, sea["value"] * upper + tolerance
        reason = "mslp_inconsistent"
    details["expected_pa"] = [lo, hi]
    if not lo <= row["value"] <= hi:
        reasons.append(reason)


def screen_station(rows, counts, boundaries=()):
    """Yield quarantined scalars from one station, using only ready earlier references."""
    ordered = sorted(((utc(r["observed_at"]), r) for r in rows if r["variable"] in (PS, MSLP)),
                     key=lambda entry: (entry[0], entry[1]["variable"]))  # MSLP first at equal time.
    station = None
    previous_split = None
    max_age = timedelta(hours=POLICY["jump_hours_pa"][-1][0])
    for stamp, group in groupby(ordered, key=lambda entry: entry[0]):
        split = bisect_right(boundaries, stamp)
        if split != previous_split:
            history = {PS: deque(), MSLP: deque()}
            previous_split = split
        seen = set()
        sea = None
        for _, row in group:
            var, value, ready = row["variable"], row["value"], utc(row["available_at"])
            identity = row["observation_id"].split("/")
            if len(identity) != 4 or identity[0] != "GHCNh" or not identity[1] or identity[3] != var:
                raise ValueError("Invalid native pressure identity.")
            if station is not None and identity[1] != station:
                raise ValueError("Pressure QC requires one station at a time.")
            station = identity[1]
            if var in seen or ready < stamp or row["units"] != "Pa" or not math.isfinite(value):
                raise ValueError("Invalid or duplicate native pressure.")
            seen.add(var)
            counts["checked_" + var] += 1
            reasons, details = [], {}
            lo, hi = POLICY["range_pa"][var]
            if not lo <= value <= hi:
                reasons.append("pressure_range")
            location = (row["latitude"], row["longitude"])
            past = history[var]
            while past and stamp - past[0][0] > max_age:
                past.popleft()
            for when, available, coords, reference in reversed(past):
                if available > ready or coords != location:
                    continue
                elapsed = (stamp - when).total_seconds() / 3600
                limit = next(pa for hours, pa in POLICY["jump_hours_pa"] if elapsed <= hours)
                counts["jump_checked_" + var] += 1
                if abs(value - reference["value"]) > limit:
                    reasons.append("pressure_jump")
                    details.update(previous_id=reference["observation_id"], previous_pa=reference["value"],
                                   elapsed_hours=elapsed, jump_limit_pa=limit)
                break
            if var == PS:
                match = sea[2] if sea and sea[0] <= ready and sea[1] == location else None
                _check_height(row, match, details, reasons, counts)
            if reasons:
                counts["quarantined_" + var] += 1
                counts.update(reasons)
                yield {"record": row, "record_sha256": digest(row), "reasons": reasons, "details": details,
                       "policy": POLICY["version"]}
            else:
                past.append((stamp, ready, location, row))
                if var == MSLP:
                    sea = ready, location, row


class PressureQuarantine:
    """Keep the original scalar and its diagnostics in the same sealed database."""

    def __init__(self, db, boundaries=()):
        self.db = db
        self.boundaries = boundaries
        self.counts = Counter()
        db.execute("CREATE TABLE pressure_quarantine (id TEXT PRIMARY KEY, entry TEXT NOT NULL)")

    def screen(self, rows):
        rejected = set()
        for entry in screen_station(rows, self.counts, self.boundaries):
            key = entry["record"]["observation_id"]
            self.db.execute("INSERT INTO pressure_quarantine VALUES (?, ?)",
                            (key, json.dumps(entry, allow_nan=False)))
            rejected.add(key)
        return rejected

    def report(self):
        return {"policy": POLICY, "counts": dict(self.counts)}


def screen_database(db, boundaries=()):
    """Partition a new staging database. Never open or modify the raw cache."""
    quarantine = PressureQuarantine(db, boundaries)
    # Canonical GHCNh keys group years together. Sort by actual UTC within each station.
    records = db.execute("""SELECT id, record FROM observations
                            WHERE id GLOB 'GHCNh/*/surface_pressure' OR id GLOB 'GHCNh/*/mslp'
                            ORDER BY id""")
    for _, group in groupby(records, key=lambda pair: pair[0].split("/")[1]):
        rows = (json.loads(record) for _, record in group)
        quarantine.screen(rows)
    db.execute("DELETE FROM observations WHERE id IN (SELECT id FROM pressure_quarantine)")
    return quarantine.report()


def export_quarantine(db, path):
    with path.open("x", encoding="utf-8") as stream:
        for (entry,) in db.execute("SELECT entry FROM pressure_quarantine ORDER BY id"):
            stream.write(entry + "\n")
