"""Offline positive-lead GFS control on the frozen 2026 IGRA wind queries."""
from argparse import ArgumentParser
from datetime import timedelta
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, local_path, sha256
from scripts import alert_gfs as grib
from scripts.energy_issuance import stamp
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import calendar

MATCHED = '3413496c4bd6315154c12d252374500c636830c624e6f2cb4a6db80c9091446e'
LEADS = tuple(range(3, 73, 3))
LEVELS_PA = tuple(h * 100 for h in (
    10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 250, 300, 350, 400,
    450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 925, 950, 975, 1000,
))


def _surface(ec, h, issue, lead, size, corners):
    """Only instantaneous PRES at the surface, Pa. Never substitute MSLP."""
    valid = issue + timedelta(hours=lead)
    checks = dict(discipline=0, parameterCategory=3, parameterNumber=0, typeOfFirstFixedSurface=1,
                  typeOfSecondFixedSurface=255, centre=7, subCentre=0, generatingProcessIdentifier=96,
                  typeOfGeneratingProcess=2, productionStatusOfProcessedData=0,
                  significanceOfReferenceTime=1, productDefinitionTemplateNumber=0,
                  indicatorOfUnitOfTimeRange=1, forecastTime=lead, second=0,
                  dataDate=int(issue.strftime('%Y%m%d')), dataTime=issue.hour*100,
                  validityDate=int(valid.strftime('%Y%m%d')), validityTime=valid.hour*100)
    for name, value in checks.items():
        if ec.codes_get_long(h, name) != value:
            raise ValueError('Unexpected GFS surface pressure metadata: '+name)
    if ec.codes_get(h, 'units') != 'Pa':
        raise ValueError('Surface pressure must use Pa')
    indices, weights, _ = corners
    values = np.asarray(ec.codes_get_values(h), float)
    if values.shape != (size,):
        raise ValueError('Wrong surface pressure field size')
    missing = ec.codes_get_long(h, 'numberOfMissing')
    if ec.codes_get_long(h, 'bitmapPresent'):
        bits = np.asarray(ec.codes_get_array(h, 'bitmap'))
        if bits.shape != values.shape or not np.isin(bits, [0, 1]).all() or (bits == 0).sum() != missing:
            raise ValueError('Invalid GFS pressure mask')
        values[bits == 0] = np.nan
    elif missing:
        raise ValueError('Unmapped GFS pressure missing values')
    values[(values <= 0) | (values > 120000)] = np.nan
    return (weights * np.where(weights > 0, values[indices], 0.)).sum(axis=1)


def _frame(ec, path, issue, lead, coords):
    """Read once, validating every U/V pair even at levels not used by the queries."""
    fields, pressure, grid = {}, None, None
    with path.open('rb') as stream:
        try:
            while (h := ec.codes_grib_new_from_file(stream)) is not None:
                try:
                    shape = grib._grid(ec, h)
                    if grid is None:
                        grid = shape
                        corners = grib._corners(coords, *shape)
                    elif shape != grid:
                        raise ValueError('Mixed pressure/wind grids')
                    size = shape[0] * shape[1]
                    key = grib._key(ec, h, issue, lead)
                    if key is None:
                        if pressure is not None:
                            raise ValueError('Unexpected field or duplicate surface pressure')
                        pressure = _surface(ec, h, issue, lead, size, corners)
                    else:
                        if key in fields or key[0] not in LEVELS_PA:
                            raise ValueError('Unexpected or duplicate GFS wind level')
                        fields[key] = grib._component(ec, h, size, corners, key[1])
                finally:
                    ec.codes_release(h)
        finally:
            ec.codes_grib_multi_support_reset_file(stream)
    if pressure is None or len(fields) != 2*len(LEVELS_PA):
        raise ValueError(f'Incomplete GFS pressure/wind inventory at {path}')
    vectors = np.stack([fields[p, 0] + fields[p, 1] for p in LEVELS_PA])
    uv = grib._interpolate(np.log(LEVELS_PA), vectors, np.log(coords[:, 2]))
    return np.column_stack((uv, pressure)), grid


def _inventory(spec, issue):
    if (spec['product'] != 'GFS' or grib.timestamp(spec['issue']) != issue
            or len(spec['files']) != len(LEADS)):
        raise ValueError('Incomplete or mismatched GFS cycle')
    inventory = {}
    for row in spec['files']:
        h = row['lead_hours']
        if type(h) is not int or h not in LEADS or h in inventory:
            raise ValueError('Invalid or duplicate GFS forecast lead')
        inventory[h] = row
    return inventory


def _cycle(ec, path, digest, issue, coords):
    files = _inventory(pinned(grib.local_file(path), digest), issue)
    values = np.full((len(LEADS), len(coords), 3), np.nan)
    grid = None
    hours = coords[:, 3]
    for i, lead in enumerate(LEADS):
        entry = files[lead]
        source = grib.local_file(local_path(path.parent, entry['path']))
        if sha256(source) != entry['sha256']:
            raise ValueError(f'Changed GFS file {source}')
        # Exact steps require one field. Fractional hours require their two brackets.
        use = np.abs(hours - lead) < 3
        sample, shape = _frame(ec, source, issue, lead, coords[use])
        if grid is not None and grid != shape:
            raise ValueError('GFS cycle changes grid')
        grid = shape
        values[i, use] = sample
    result = grib._interpolate(np.asarray(LEADS), values, hours, max_gap=3)
    underground = coords[:, 2] > result[:, 2]
    result[underground, :2] = np.nan
    return result[:, :2], underground, grid


def _coverage(mask, valid, underground, hours):
    return dict(n=int(mask.sum()), valid=int((mask & valid).sum()),
                before_first=int((mask & (hours < LEADS[0])).sum()),
                underground=int((mask & underground).sum()))


def run(previous, root, index_sha256):
    import eccodes as ec
    dest, receipt = root/'gfs-wind.npz', root/'gfs-match.json'
    if any(p.exists() or p.is_symlink() for p in (dest, receipt)):
        raise FileExistsError('GFS match output already exists')
    archive = root/'gfs'
    index = pinned(grib.local_file(archive/'index.json'), index_sha256)
    matched = pinned(grib.local_file(previous/'test/matched.json'), MATCHED)
    pairs = grib.local_file(previous/'test/pairs.npz')
    if sha256(pairs) != matched['pairs']:
        raise ValueError('Changed IGRA pairs')
    with np.load(pairs, allow_pickle=False) as data:
        issues, coords, bins = data['issue'], data['coords'], data['lead']
    cycles = {stamp(t, 'both'): t for t in calendar()}
    expected = {Path(r['path']).stem: r['pairs'] for r in matched['windows']}
    if set(cycles) != set(index) or set(cycles) != set(issues) or set(cycles) != set(expected):
        raise ValueError('Incomplete GFS/IGRA cycle list')
    if (coords.shape != (len(issues), 4) or not np.isfinite(coords).all() or
            (np.abs(coords[:, 0]) > 90).any() or (coords[:, 2:] <= 0).any() or
            (coords[:, 3] > 72).any() or not np.array_equal(bins, 3*np.ceil(coords[:, 3]/3))):
        raise ValueError('Invalid IGRA sampling coordinates or lead bins')
    uv = np.full((len(issues), 2), np.nan)
    underground = np.zeros(len(issues), bool)
    report = {}
    ec.codes_grib_multi_support_on()
    try:
        for key, issue in cycles.items():
            mask = issues == key
            if int(mask.sum()) != expected[key]:
                raise ValueError('Wrong IGRA pair count')
            entry = index[key]
            path = local_path(archive, entry['path'])
            uv[mask], underground[mask], grid = _cycle(ec, path, entry['sha256'], issue, coords[mask])
            valid = np.isfinite(uv).all(1)
            report[key] = dict(grid=grid, **_coverage(mask, valid, underground, coords[:, 3]))
            print(key, report[key], flush=True)
    finally:
        ec.codes_grib_multi_support_off()
    if not valid.any():
        raise ValueError('No common GFS pairs')
    with dest.open('xb') as stream:
        np.savez(stream, uv=uv)
    by_lead = {str(h): _coverage(bins == h, valid, underground, coords[:, 3]) for h in LEADS}
    totals = _coverage(np.ones(len(issues), bool), valid, underground, coords[:, 3])
    atomic_json(receipt, dict(sha256=sha256(dest), pairs=matched['pairs'], matched=MATCHED,
                              index_sha256=index_sha256, by_issue=report, by_lead=by_lead,
                              units='m s-1', levels_pa=LEVELS_PA, scientific_acceptance=False, **totals))
    print('GFS', sha256(receipt), totals, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('previous', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('index_sha256')
    run(**vars(parser.parse_args()))
