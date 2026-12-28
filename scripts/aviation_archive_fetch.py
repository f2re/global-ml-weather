"""AV20. Optional NOAA GHCNh train-only acquisition, never run from training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fcntl import LOCK_EX, LOCK_NB, flock
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from global_weather.pipeline.io import atomic_json, parse_json, read_json, sha256
from global_weather.providers.ghcnh import station_url
from global_weather.providers.http import NoRedirect
from scripts.aviation_archive import AXIS, checked, coverage

GIB = 1024**3
MAX_SOURCE = 100_000_000
MAX_BYTES = 25 * GIB
MAX_DISK = 5 * GIB
YEARS = range(2005, 2023)


def stream_year(response, path, limit):
    """Read at most the reserved payload. Keep the original bytes losslessly."""
    size = response.headers.get("Content-Length")
    if response.status != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
        raise ValueError("Unexpected NOAA response")
    if size is not None and not 0 < int(size) <= limit:
        raise ValueError("Annual object exceeds the reserved transfer")
    checksum = hashlib.sha256()
    used = 0
    with path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                                               compresslevel=3, mtime=0) as out:
        header = response.readline(min(65536, limit))
        columns = header.decode("utf-8-sig").rstrip("\r\n").split("|")
        if not {"STATION", "DATE", "LATITUDE", "LONGITUDE", "temperature"} <= set(columns):
            raise ValueError("Unknown GHCNh header")
        block = header
        while block:
            used += len(block)
            checksum.update(block)
            out.write(block)
            if used == limit and size is None:
                raise ValueError("Unconfirmed end of NOAA response")
            block = response.read(min(256 * 1024, limit - used))
    if used <= len(header) or (size is not None and used != int(size)):
        raise ValueError("Empty or truncated annual object")
    return dict(sha256=checksum.hexdigest(), bytes=used, gzip_sha256=sha256(path),
                compressed_bytes=path.stat().st_size, acquired_at=datetime.now(timezone.utc).isoformat(),
                content_verified=False)


def account(log, event):
    log.write(json.dumps(event, allow_nan=False) + "\n")
    log.flush()
    os.fsync(log.fileno())


def balance(log):
    """Interrupted requests retain the entire reservation across invocations."""
    spent = 0
    absent = set()
    log.seek(0)
    for line in log:
        event = parse_json(line)
        spent += event["charge"]
        if event.get("status") == 404:
            absent.add(event["object"])
    if not 0 <= spent <= MAX_BYTES:
        raise ValueError("Invalid transfer budget record")
    return spent, absent


def cached(path, url):
    receipt = read_json(Path(str(path) + ".receipt.json"))
    if receipt["url"] != url or path.stat().st_size != receipt["compressed_bytes"]:
        raise ValueError("Annual object changed")
    checked(path, receipt["gzip_sha256"])
    return receipt


def acquire(cache, name, url, log, quota):
    account(log, dict(object=name, charge=quota, status="reserved"))
    target = cache / (name + ".gz")
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        tmp = Path(folder) / "year.gz"
        try:
            request = Request(url, headers={"User-Agent": "global-ml-weather/0.7", "Accept-Encoding": "identity"})
            with build_opener(NoRedirect()).open(request, timeout=45) as response:
                receipt = stream_year(response, tmp, quota)
        except HTTPError as exc:
            exc.close()
            if exc.code != 404:
                raise
            account(log, dict(object=name, charge=-quota, status=404))
            return None
        receipt["url"] = url
        os.link(tmp, target)
        atomic_json(Path(str(target) + ".receipt.json"), receipt)
        account(log, dict(object=name, charge=receipt["bytes"] - quota, status=200,
                          gzip_sha256=receipt["gzip_sha256"]))
    return receipt


def fetch(root, manifest_sha, cache, network=False, max_bytes=MAX_BYTES, max_files=4338):
    parent = read_json(checked(root / "manifest.json", manifest_sha))
    if parent["station_axis_sha256"] != AXIS or len(set(parent["stations"])) != 241:
        raise ValueError("Changed 241 station axis")
    if not 0 < max_bytes <= MAX_BYTES or not 1 <= max_files <= 4338:
        raise ValueError("Invalid archive budget")
    if any(p.is_symlink() for p in (cache, *cache.parents)):
        raise ValueError("Archive links not allowed")
    cache.mkdir(exist_ok=True)
    events = cache / "requests.jsonl"
    if any(p.is_symlink() for p in cache.iterdir()):
        raise ValueError("Unexpected archive link")
    if not events.exists() and any(cache.iterdir()):
        raise ValueError("Existing archive without transfer journal")
    available = parent["surface"].copy()
    with events.open("a+", encoding="utf-8") as log:
        flock(log, LOCK_EX | LOCK_NB)
        spent, absent = balance(log)
        disk = sum(p.stat().st_size for p in cache.iterdir())
        requests = 0
        # Traverse the full time range for each station before moving to the next.
        for station in parent["stations"]:
            for year in YEARS:
                url = station_url(station, year)
                name = f"GHCNh_{station}_{year}.psv"
                path = cache / (name + ".gz")
                if name in available or name in absent:
                    continue
                if path.exists():
                    receipt = cached(path, url)
                elif network and requests < max_files:
                    # Leave room for gzip overhead, receipts and the bounded journal.
                    quota = min(MAX_SOURCE, max_bytes - spent, MAX_DISK - disk - 32 * 1024**2)
                    if quota < MAX_SOURCE or shutil.disk_usage(cache).free < 2 * GIB:
                        continue
                    requests += 1
                    receipt = acquire(cache, name, url, log, quota)
                    if receipt is None:
                        absent.add(name)
                        continue
                    spent += receipt["bytes"]
                    disk += receipt["compressed_bytes"] + 4096
                else:
                    continue
                available[name] = dict(receipt, path=str(path.absolute()), year=year, station=station)
                if requests and requests % 25 == 0:
                    print("requests", requests, "body bytes", spent, flush=True)
        yearly = coverage(available, parent["igra"])
        summary = dict(schema="aviation-surface-cache-v1", parent_sha256=manifest_sha,
                       station_axis_sha256=AXIS, surface=available, coverage=yearly,
                       missing_train_years=[y for y in range(2005, 2025)
                                            if not yearly[y]["surface_files"] or not yearly[y]["igra_raw_profiles"]],
                       unavailable=sorted(absent), network=network, requests_this_run=requests,
                       charged_payload_bytes=spent, limit_payload_bytes=max_bytes,
                       transfer_ledger_sha256=sha256(events), coverage_before_qc=True,
                       scientific_acceptance=False)
        atomic_json(cache / "surface.json", summary)
        print(yearly, flush=True)
        print("charged bytes", spent, "surface", sha256(cache / "surface.json"), flush=True)
        return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("manifest_sha")
    cli.add_argument("cache", type=Path)
    cli.add_argument("--network", action="store_true")
    cli.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    cli.add_argument("--max-files", type=int, default=4338)
    fetch(**vars(cli.parse_args()))
