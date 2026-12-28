"""Offline sampling of an externally pinned NCEP GFS forecast, one UTC cycle.

Manifest example (SHA256 covers raw bytes of each file):
{"product":"GFS","issue":"2026-01-05T00:00:00Z",
 "files":[{"path":"f003.grib2","sha256":"...","lead_hours":3}]}
One file per supplied positive lead (1..72 h). Each contains both components
at the same pressure levels; unrelated messages are ignored. Use only in a
dedicated offline reader process (ecCodes multi-field switch is process-wide).
Never import a GFS field into model inputs, training or threshold selection.
"""
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from global_weather.joint_monthly_grib_check import digest, local_file, timestamp


def _grid(ec, handle):
    get = lambda k: ec.codes_get_long(handle, k)  # noqa: E731
    ni, nj = get('Ni'), get('Nj')
    if (ni < 4 or nj < 3 or ni*nj != get('numberOfPoints')
            or ec.codes_get(handle, 'gridType') != 'regular_ll'
            or any(get(k) != 0 for k in ('gridDefinitionTemplateNumber', 'uvRelativeToGrid',
                                         'iScansNegatively', 'jScansPositively',
                                         'jPointsAreConsecutive', 'alternativeRowScanning'))):
        raise ValueError('Unsupported GFS grid, vector basis or scan')
    for name, value in [('latitudeOfFirstGridPoint', 90), ('latitudeOfLastGridPoint', -90),
                        ('longitudeOfFirstGridPoint', 0), ('longitudeOfLastGridPoint', 360-360/ni),
                        ('iDirectionIncrement', 360/ni), ('jDirectionIncrement', 180/(nj-1))]:
        field = ec.codes_get_double(handle, name+'InDegrees')
        if not np.isclose(field, value, atol=1e-6, rtol=0):
            raise ValueError('Grid extent or spacing mismatch')
    return ni, nj


def _key(ec, handle, issue, lead):
    def get(k):
        return ec.codes_get_long(handle, k)

    if get('edition') != 2:
        raise ValueError('Expected GRIB2')
    if (get('discipline') != 0 or get('parameterCategory') != 2
            or get('parameterNumber') not in (2, 3) or get('typeOfFirstFixedSurface') != 100):
        return None
    valid = issue+timedelta(hours=lead)
    checks = dict(centre=7, subCentre=0, generatingProcessIdentifier=96, typeOfGeneratingProcess=2,
                  productionStatusOfProcessedData=0, significanceOfReferenceTime=1,
                  productDefinitionTemplateNumber=0, typeOfSecondFixedSurface=255,
                  indicatorOfUnitOfTimeRange=1, forecastTime=lead,
                  dataDate=int(issue.strftime('%Y%m%d')), dataTime=issue.hour*100, second=0,
                  validityDate=int(valid.strftime('%Y%m%d')), validityTime=valid.hour*100)
    for key, expected in checks.items():
        if get(key) != expected:
            raise ValueError('Unexpected GFS metadata: '+key)
    if ec.codes_get(handle, 'units') not in ('m s**-1', 'm/s', 'm s-1'):
        raise ValueError('Unexpected wind units')
    if get('scaleFactorOfFirstFixedSurface') not in range(-6, 7):
        raise ValueError('Invalid pressure scale')
    pressure = get('scaledValueOfFirstFixedSurface')*10.**(-get('scaleFactorOfFirstFixedSurface'))
    if not 0 < pressure <= 110000:
        raise ValueError('Invalid pressure')
    return pressure, get('parameterNumber')-2


def _basis(lat, lon):
    a, b = np.deg2rad(lat), np.deg2rad(lon)
    east = np.stack((-np.sin(b), np.cos(b), np.zeros_like(a)), -1)
    north = np.stack((-np.sin(a)*np.cos(b), -np.sin(a)*np.sin(b), np.cos(a)), -1)
    return np.stack((east, north), -2)


def _corners(coords, ni, nj):
    lat, lon = coords[:, :2].T
    x = (lon % 360)*ni/360
    y = (90-lat)*(nj-1)/180
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x-i, y-j
    ix = (i[:, None]+[0, 1, 0, 1]) % ni
    iy = np.minimum(j[:, None]+[0, 0, 1, 1], nj-1)
    w = np.column_stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy))
    # Interpolate Cartesian tangents before projecting onto the target EN basis.
    source = _basis(90-iy*180/(nj-1), ix*360/ni)
    rotation = np.einsum('nksd,ntd->nkst', source, _basis(lat, lon))
    return iy*ni+ix, w, rotation


def _component(ec, handle, size, corners, component):
    indices, weights, rotation = corners
    values = np.asarray(ec.codes_get_values(handle), float)
    if values.shape != (size,):
        raise ValueError('Invalid GFS field length')
    if ec.codes_get_long(handle, 'bitmapPresent'):
        bitmap = np.asarray(ec.codes_get_array(handle, 'bitmap'))
        if (bitmap.shape != values.shape or not np.isin(bitmap, [0, 1]).all()
                or (bitmap == 0).sum() != ec.codes_get_long(handle, 'numberOfMissing')):
            raise ValueError('Invalid GFS mask')
        values[bitmap == 0] = np.nan
    elif ec.codes_get_long(handle, 'numberOfMissing'):
        raise ValueError('Unmapped GFS missing values')
    sample = np.where(weights > 0, values[indices], 0)
    sample[~np.isfinite(sample)] = np.nan
    return np.einsum('nk,nk,nkt->nt', sample, weights, rotation[:, :, component])


def _at_lead(ec, path, issue, lead, coords):
    fields, grid = {}, None
    with path.open('rb') as stream:
        try:
            while (h := ec.codes_grib_new_from_file(stream)) is not None:
                try:
                    key = _key(ec, h, issue, lead)
                    if key is None:
                        continue
                    if key in fields:
                        raise ValueError('Duplicate GFS wind component')
                    if grid is None:
                        grid = _grid(ec, h)
                        corners = _corners(coords, *grid)
                    elif grid != _grid(ec, h):
                        raise ValueError('Mixed GFS grids')
                    fields[key] = _component(ec, h, grid[0]*grid[1], corners, key[1])
                finally:
                    ec.codes_release(h)
        finally:
            ec.codes_grib_multi_support_reset_file(stream)
    levels = sorted({p for p, _ in fields})
    if not levels or len(fields) != 2*len(levels):
        raise ValueError('Incomplete GFS U/V pair')
    stacked = np.stack([fields[p, 0]+fields[p, 1] for p in levels])
    return _interpolate(np.log(levels), stacked, np.log(coords[:, 2])), grid, levels


def _interpolate(axis, values, target, max_gap=np.inf):
    left = np.clip(np.searchsorted(axis, target, side='right')-1, 0, len(axis)-1)
    right = np.clip(np.searchsorted(axis, target), 0, len(axis)-1)
    gap = axis[right]-axis[left]
    fraction = (target-axis[left])/np.where(gap > 0, gap, 1)
    rows = np.arange(len(target))
    result = values[left, rows]*(1-fraction[:, None])+values[right, rows]*fraction[:, None]
    result[(target < axis[0]) | (target > axis[-1]) | (gap > max_gap)] = np.nan
    result[~np.isfinite(result).all(1)] = np.nan
    return result


def predict(manifest_path, expected_sha256, issue_datetime_utc, coords):
    """Return [N,2] east/north m/s for lat°, lon°, Pa, hours. Unsupported pairs are NaN."""
    manifest = local_file(Path(manifest_path).absolute())
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('GFS manifest digest mismatch')
    spec = json.loads(raw)
    issue = issue_datetime_utc
    if (not isinstance(issue, datetime) or issue.utcoffset() != timedelta(0)
            or issue.hour % 6 or issue.minute or issue.second or issue.microsecond
            or spec['product'] != 'GFS' or timestamp(spec['issue']) != issue or not spec['files']):
        raise ValueError('Unexpected GFS cycle')
    coords = np.asarray(coords, float)
    if (coords.ndim != 2 or coords.shape[1] != 4 or not np.isfinite(coords).all()
            or (abs(coords[:, 0]) > 90).any() or (coords[:, 2] <= 0).any()):
        raise ValueError('Invalid GFS query')
    import eccodes as ec
    samples = {}
    support = None
    ec.codes_grib_multi_support_on()
    try:
        for item in spec['files']:
            lead, name = item['lead_hours'], Path(item['path'])
            if (type(lead) is not int or not 1 <= lead <= 72 or lead in samples
                    or name.is_absolute() or '..' in name.parts):
                raise ValueError('Invalid GFS lead or path')
            path = local_file(manifest.parent/name)
            if digest(path) != item['sha256']:
                raise ValueError('GFS file digest mismatch')
            values, grid, levels = _at_lead(ec, path, issue, lead, coords)
            if support is not None and support != (grid, levels):
                raise ValueError('Inconsistent GFS cycle inventory')
            support = grid, levels
            samples[lead] = values
    finally:
        ec.codes_grib_multi_support_off()
    hours = np.array(sorted(samples))
    return _interpolate(hours, np.stack([samples[h] for h in hours]), coords[:, 3], 3)
