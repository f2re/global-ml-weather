"""Causal GHCNh checks on unbinned temperature, dew point and wind scalars."""
from collections import Counter
from itertools import groupby
import json
import math

from .pipeline.dataset import utc
from .pipeline.io import digest


POLICY = {
    "version": "ghcnh-station-variable-qc-1",
    "temperature_range_k": [173.15, 338.15],
    "max_dew_point_excess_k": 2.0,
    "max_speed_m_s": 150.0,
    "speed_roundoff_m_s": 1e-10,
}
UNITS = {"t2m": "K", "td2m": "K", "u10": "m s-1", "v10": "m s-1"}


def _entry(row, reason, counts, **details):
    counts["quarantined_" + row["variable"]] += 1
    counts[reason] += 1
    return {"record": row, "record_sha256": digest(row), "reasons": [reason],
            "details": details, "policy": POLICY["version"]}


def _screen_group(rows, counts):
    """Check only co-located simultaneous scalars already ready at decision time."""
    low, high = POLICY["temperature_range_k"]
    limit = POLICY["max_speed_m_s"] + POLICY["speed_roundoff_m_s"]
    usable = {}
    seen = set()
    for stamp, row in rows:
        var = row["variable"]
        value = row["value"]
        ready = utc(row["available_at"])
        if (var in seen or row["units"] != UNITS[var] or ready < stamp
                or type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError("Invalid or duplicate native station scalar.")
        seen.add(var)
        counts["checked_" + var] += 1
        if var in ("t2m", "td2m") and not low <= value <= high:
            yield _entry(row, "temperature_range", counts, expected_k=[low, high])
        elif var in ("u10", "v10") and abs(value) > limit:
            yield _entry(row, "wind_component_range", counts, max_abs_m_s=POLICY["max_speed_m_s"])
        else:
            usable[var] = (ready, row)

    for var, ref in (("td2m", "t2m"), ("u10", "v10"), ("v10", "u10")):
        if var not in usable or ref not in usable:
            continue
        ready, row = usable[var]
        ref_ready, reference = usable[ref]
        if ref_ready > ready or any(row[key] != reference[key] for key in ("latitude", "longitude")):
            continue
        counts["paired_" + var] += 1
        if var == "td2m":
            ceiling = reference["value"] + POLICY["max_dew_point_excess_k"]
            if row["value"] > ceiling:
                yield _entry(row, "dew_point_above_air", counts, max_dew_point_k=ceiling,
                             reference_id=reference["observation_id"], temperature_k=reference["value"])
        else:
            speed = math.hypot(row["value"], reference["value"])
            if speed > limit:
                yield _entry(row, "wind_speed_range", counts, speed_m_s=speed,
                             reference_id=reference["observation_id"], other_component_m_s=reference["value"])


def screen_station(rows, counts, boundaries=()):
    """Yield excluded records for one station. No history crosses any split."""
    # Only exact UTC matches participate, so boundaries cannot separate paired scalars.
    ordered = []
    station = None
    for row in rows:
        var = row["variable"]
        if var not in UNITS:
            continue
        identity = row["observation_id"].split("/")
        if len(identity) != 4 or identity[0] != "GHCNh" or not identity[1] or identity[3] != var:
            raise ValueError("Invalid native station identity.")
        if station is not None and station != identity[1]:
            raise ValueError("Station QC requires one station at a time.")
        station = identity[1]
        ordered.append((utc(row["observed_at"]), row))
    ordered.sort(key=lambda item: (item[0], item[1]["variable"]))
    for _, group in groupby(ordered, key=lambda item: item[0]):
        yield from _screen_group(group, counts)


class StationQuarantine:
    """Preserve excluded records separately from data used for fitting."""

    def __init__(self, db, boundaries=()):
        self.db = db
        self.boundaries = boundaries
        self.counts = Counter()
        db.execute("CREATE TABLE station_quarantine (id TEXT PRIMARY KEY, entry TEXT NOT NULL)")

    def screen(self, rows):
        rejected = set()
        for entry in screen_station(rows, self.counts, self.boundaries):
            key = entry["record"]["observation_id"]
            self.db.execute("INSERT INTO station_quarantine VALUES (?, ?)",
                            (key, json.dumps(entry, allow_nan=False)))
            rejected.add(key)
        return rejected

    def report(self):
        return {"policy": POLICY, "counts": dict(self.counts)}


def screen_database(db, boundaries=()):
    """Partition a newly staged, identity-checked database without modifying the source."""
    quarantine = StationQuarantine(db, boundaries)
    records = db.execute("""SELECT id, record FROM observations
                            WHERE id GLOB 'GHCNh/*/t2m' OR id GLOB 'GHCNh/*/td2m'
                               OR id GLOB 'GHCNh/*/u10' OR id GLOB 'GHCNh/*/v10'
                            ORDER BY id""")
    for _, group in groupby(records, key=lambda pair: pair[0].split("/")[1]):
        quarantine.screen(json.loads(record) for _, record in group)
    db.execute("DELETE FROM observations WHERE id IN (SELECT id FROM station_quarantine)")
    return quarantine.report()


def export_quarantine(db, path):
    with path.open("x", encoding="utf-8") as stream:
        for (entry,) in db.execute("SELECT entry FROM station_quarantine ORDER BY id"):
            stream.write(entry + "\n")
