"""AV20 station-only research labels. Read immutable local GHCNh archives without downloads."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from global_weather.aviation_observations import CHANNELS, DURATIONS, UNITS, decode, indices
from global_weather.pipeline.dataset import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.prepare_qc_retraining import ARCHIVE, END, FROZEN, HOUR, START, TRAIN_END, VALID_END, pinned


def file_hash(path):
    if path.suffix != ".gz":
        return sha256(path)
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for block in iter(lambda:f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def station_hourly(task):
    station, sources, start, end = task
    shape = ((end-start)//HOUR, len(CHANNELS))
    values = np.zeros(shape, dtype=np.float32)
    ready = np.zeros(shape, dtype=np.int64)
    counts = Counter()
    for year, source in sources:
        path = Path(source["path"])
        if path.is_symlink() or file_hash(path) != source["sha256"]:
            raise ValueError(f"Changed station data {path}")
        receipt = read_json(Path(str(path)+".receipt.json"))
        if receipt["sha256"] != source["sha256"]:
            raise ValueError("Wrong acquisition receipt")
        acquired = utc(receipt["acquired_at"])
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter="|")
            header = next(reader)
            pos = indices(header)
            station_id, date, lat, lon = [header.index(k) for k in ("STATION","DATE","LATITUDE","LONGITUDE")]
            for row in reader:
                if len(row) != len(header):
                    counts["wrong_width"] += 1
                    continue
                try:
                    t = datetime.fromisoformat(row[date].replace("Z","+00:00"))
                    t = t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)
                    same = (row[station_id] == station["id"] and float(row[lat]) == station["latitude"]
                            and float(row[lon]) == station["longitude"])
                except ValueError:
                    counts["malformed"] += 1
                    continue
                if not same or t.year != year or t > acquired or t.microsecond:
                    counts["invalid_time_or_geometry"] += 1
                    continue
                seconds = int((t-start).total_seconds())
                hour = (seconds+3599)//3600
                if not 0 < hour < shape[0] or (start+hour*HOUR in (TRAIN_END,VALID_END)
                                             and t < start+hour*HOUR):
                    continue
                counts["reports"] += 1
                for i, value in decode(row,pos,counts).items():
                    # Never mix partial accumulations across the development boundaries.
                    if DURATIONS[i] and any(t-DURATIONS[i]*HOUR < edge <= t
                                            for edge in (start, TRAIN_END, VALID_END)):
                        continue
                    at = seconds+3600
                    old = ready[hour,i]
                    if at > abs(old):
                        values[hour,i], ready[hour,i] = value, at
                    elif at == old and np.float32(value) != values[hour,i]:
                        counts["duplicate_conflict"] += 1
                        values[hour,i], ready[hour,i] = 0., -at
        if file_hash(path) != source["sha256"]:
            raise ValueError("Station file changed during parsing")
    ready[ready < 0] = 0
    return values, ready, counts


def prepare(parent, archive, output, workers=12):
    frozen = pinned(parent/"dataset.json", FROZEN)
    later = pinned(archive/"dataset.json", ARCHIVE)
    if output.exists() or output.is_symlink() or not 1 <= workers <= 24:
        raise ValueError("Require new output and 1..24 workers")
    files = []
    for manifest in (frozen, later):
        indexed = {Path(s["path"]).name:s for s in manifest["sources"]}
        if len(indexed) != len(manifest["sources"]):
            raise ValueError("Ambiguous station-year archive")
        files.append(indexed)
    stations = frozen["stations"]
    jobs = []
    selected = []
    for station in stations:
        group = []
        for year in range(START.year, END.year+1):
            source = files[int(year>=VALID_END.year)].get(f"GHCNh_{station['id']}_{year}.psv")
            if source:
                group.append((year,source))
                selected.append(source)
            elif year < TRAIN_END.year:
                raise ValueError("Missing training year")
        jobs.append((station,group,START,END))
    shape = ((END-START)//HOUR, len(stations), len(CHANNELS))
    values = np.zeros(shape, dtype=np.float32)
    ready = np.zeros(shape, dtype=np.int64)
    counts = Counter()
    with ProcessPoolExecutor(workers) as pool:
        for j, (x,r,c) in enumerate(pool.map(station_hourly,jobs)):
            values[:,j], ready[:,j] = x,r
            counts.update(c)
            if j%20 == 0:
                print("stations", j+1, "reports",counts["reports"], flush=True)
    mask = ready > 0
    coverage = {}
    for split,a,b in (("train",START,TRAIN_END),("validation",TRAIN_END,VALID_END),("test",VALID_END,END)):
        s = slice((a-START)//HOUR,(b-START)//HOUR)
        coverage[split] = dict(valid=mask[s].sum((0,1)).tolist(), positive=(values[s]>0).sum((0,1)).tolist())
    if not any(coverage["train"]["valid"]):
        raise ValueError("No admissible observations")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)/"aviation"
        folder.mkdir()
        np.savez_compressed(folder/"hourly.npz", values=values, mask=mask, available_seconds=ready)
        manifest = dict(schema="aviation-station-1", provider="NOAA_GHCNh", sources=selected,
                        stations=stations, channels=CHANNELS, units=UNITS, duration_hours=DURATIONS,
                        start=START.isoformat(), hours=shape[0], end=END.isoformat(),
                        axis_sha256=FROZEN, archive_sha256=ARCHIVE, actual_latency_known=False,
                        assumed_latency_minutes=60, time_basis="seconds since start UTC",
                        sampling="latest eligible per channel in (hour-1, hour], not hourly averages",
                        negatives="explicit CAVOK or manual 00-03 only, other unreported events masked",
                        qc=dict(counts), coverage=coverage, scientific_acceptance=False,
                        hourly_sha256=sha256(folder/"hourly.npz"))
        atomic_json(folder/"dataset.json",manifest)
        folder.rename(output)
    print(sha256(output/"dataset.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent","archive","output"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers",type=int,default=12)
    prepare(**vars(p.parse_args()))
