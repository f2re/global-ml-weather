"""Rebuild FLOW72 input windows directly from pinned 2026 GHCNh station files."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np

from global_weather import observation_data as native
from global_weather import station_pressure_qc as pressure
from global_weather import station_variable_qc as other
from global_weather.pipeline.dataset import utc
from global_weather.pipeline.io import atomic_json, digest, local_path, sha256, write_arrays
from scripts.prepare_qc_retraining import pinned

MANIFEST = '667f2989ca26ef0150167ec4edc044d4c5ed21df4e71e6678261723f4ce6cee7'
HOUR = timedelta(hours=1)
WARMUP = 24  # Pressure QC only. The forecast encoder receives exactly 12 hourly bins.


def history(station, records, issue):
    """Apply native and physical QC before averaging distinct observations in (h−1,h]."""
    lower = issue - (12+WARMUP)*HOUR
    unique = {}
    counts = Counter()
    for row in records:
        if utc(row['observed_at']) > issue or utc(row['available_at']) > issue:
            counts['late'] += 1
            continue
        checked = native._checked(row, lower, 12+WARMUP+1)
        if checked is None:
            counts['native_rejected'] += 1
            continue
        site, hour, channel, ready, observed = checked
        if site != station['id'] or any(row[k] != station[k] for k in ('latitude', 'longitude')):
            raise ValueError('Station identity or geometry changed')
        if (row.get('revision') != 0 or ready-observed != HOUR
                or observed.year != 2026 or observed < lower):
            raise ValueError('Unexpected GHCNh revision, time or latency')
        key = row['observation_id']
        if key in unique:
            if unique[key][0] != row:
                raise ValueError('Conflicting GHCNh observation')
            counts['duplicate'] += 1
            continue
        unique[key] = row, hour-WARMUP-1, channel
    rows = [entry[0] for entry in unique.values()]
    quarantine = []
    for policy in (pressure, other):
        quarantine.extend(policy.screen_station(rows, counts))
    rejected = {x['record']['observation_id'] for x in quarantine}
    sums = np.zeros((12, 6), dtype=np.float64)
    n = np.zeros_like(sums, dtype=np.int32)
    for key, (row, index, channel) in unique.items():
        if index < 0:
            counts['qc_only'] += 1
        elif key not in rejected:
            sums[index, channel] += row['value']
            n[index, channel] += 1
    mask = n > 0
    counts['input_scalars'] += int(n.sum())
    counts['input_bins'] += int(mask.sum())
    np.divide(sums, n, out=sums, where=mask)
    return sums.astype(np.float32), mask, counts, quarantine


def _station(job):
    column, station, ref, dates = job
    path = Path(ref['path'])
    if path.is_symlink() or sha256(path) != ref['sha256']:
        raise ValueError('Changed GHCNh source')
    receipt = path.with_suffix('.psv.receipt.json')
    if receipt.is_symlink():
        raise ValueError('Unexpected source receipt link')
    fingerprint = sha256(receipt)
    samples = []
    for issue in dates:
        # The archive's configured latency is 60 min, not a historical receipt.
        rows = native._records(path, issue-(12+WARMUP)*HOUR, issue-HOUR)
        samples.append(history(station, rows, issue))
    if sha256(path) != ref['sha256'] or sha256(receipt) != fingerprint:
        raise ValueError('Changed GHCNh source or receipt during extraction')
    return column, fingerprint, samples


def build(add: Path, out: Path, dates: list[datetime], *, refresh=None):
    """Read the frozen station axis. Missing sources keep all six input masks false."""
    manifest = local_path(add, 'surface/dataset.json')
    parent = pinned(manifest, MANIFEST)
    stations = parent['stations']
    ids = [s['id'] for s in stations]
    if (len(ids) != 241 or len(set(ids)) != 241 or tuple(parent['variables']) != native.NATIVE_VARIABLES
            or tuple(parent['units']) != native.UNITS or parent['pressure_qc']['policy'] != pressure.POLICY
            or parent['station_qc']['policy'] != other.POLICY):
        raise ValueError('Changed station schema, axis or QC policy')
    if (not dates or any(t.utcoffset() != timedelta(0) or t.year != 2026 or
                         t.minute or t.second or t.microsecond for t in dates)
            or any(b-a < 12*HOUR for a, b in zip(dates, dates[1:]))):
        raise ValueError('Expected distinct, ordered 2026 UTC analysis windows')
    sources = {Path(r['path']).name: r for r in parent['sources']}
    if (len(sources) != len(parent['sources']) or not set(sources) <= {f'GHCNh_{s}_2026.psv' for s in ids}
            or any(x['role'] != 'observations' for x in sources.values())):
        raise ValueError('Unexpected GHCNh sources')
    if refresh is not None:
        directory, receipt = refresh
        if set(receipt['sources']) != set(sources):
            raise ValueError('Refreshed archive roster changed')
        for name, ref in receipt['sources'].items():
            path = local_path(directory, name)
            site = name.split('_')[1]
            if (sha256(path.with_suffix('.psv.receipt.json')) != receipt['receipt_sha256'][site]
                    or path.stat().st_size != ref['bytes']):
                raise ValueError('Changed refreshed source')
            sources[name] = dict(path=str(path), sha256=ref['sha256'])
    jobs = [(i, station, sources[name], dates) for i, station in enumerate(stations)
            if (name := f"GHCNh_{station['id']}_2026.psv") in sources]
    if not jobs:
        raise ValueError('No GHCNh sources')
    out.mkdir(parents=True)
    values = np.zeros((len(dates), 12, len(ids), 6), dtype=np.float32)
    mask = np.zeros_like(values, dtype=bool)
    stats = [Counter() for t in dates]
    receipts = {}
    journal = out/'quarantine.ndjson'
    with journal.open('x', encoding='utf-8') as stream, ProcessPoolExecutor(max_workers=6) as pool:
        for col, receipt, samples in pool.map(_station, jobs):
            receipts[ids[col]] = receipt
            for i, (x, m, counts, entries) in enumerate(samples):
                values[i, :, col] = x
                mask[i, :, col] = m
                stats[i].update(counts)
                for entry in entries:
                    stream.write(json.dumps(dict(issue=dates[i].isoformat(), **entry), allow_nan=False)+'\n')
    pinned(manifest, MANIFEST)
    files, coverage = {}, {}
    for i, t in enumerate(dates):
        key = t.strftime('%Y%m%dT%H.npz')
        if not mask[i].any() or not np.isfinite(values[i][mask[i]]).all():
            raise ValueError('Empty or invalid station history '+key)
        write_arrays(out/key, values=values[i], mask=mask[i])
        files[key] = sha256(out/key)
        coverage[key] = dict(issue=t.isoformat(), counts=dict(stats[i]),
                             sites=int(mask[i].any(axis=(0, 2)).sum()),
                             channels=mask[i].sum(axis=(0, 1)).tolist())
    atomic_json(out/'index.json', dict(files=files, parent=MANIFEST, ordered_ids=ids,
                geometry_sha256=digest(stations), sources={k: r['sha256'] for k, r in sources.items()},
                receipt_sha256=receipts, missing_sources=sorted(set(ids)-set(receipts)),
                variables=native.NATIVE_VARIABLES, units=native.UNITS, coverage=coverage,
                pressure_qc=pressure.POLICY, station_qc=other.POLICY, quarantine_sha256=sha256(journal),
                historical_receipts=False, assumed_latency_minutes=60, qc_warmup_hours=WARMUP,
                role='forecast_inputs_only', scientific_acceptance=False))
    print('Surface', sha256(out/'index.json'), flush=True)


if __name__ == '__main__':
    from argparse import ArgumentParser

    from global_weather.pipeline.io import read_json
    from scripts.flow72_calendar import PLAN, schedule

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('add', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    build(args.add, args.out, schedule(read_json(PLAN))[0])
