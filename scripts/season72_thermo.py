"""Paired GFS thermodynamic check. Run offline in a dedicated ecCodes process."""
import argparse
import csv
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from global_weather.grid import build_grid
from global_weather.joint_forecast_physics import G0
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.profile_physics import parse_policy
from scripts import alert_gfs as grib
from scripts import gfs_match as gm
from scripts import season72_verify as sv
from scripts.alert_metrics import SEASONS
from scripts.energy_issuance import PRESSURE, stamp
from scripts.gfs_subset import ORIGIN
from scripts.meteo_profile_metrics import ProfileMetrics
from scripts.meteo_verify import sample
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.season72_fetch import PLAN, calendar

# GRIB2 discipline 0. Index in the profile tensor, accepted physical units.
FIELDS = {(0, 0): (0, ('K',)), (1, 0): (1, ('kg kg**-1', 'kg kg-1', 'kg/kg')),
          (3, 5): (4, ('gpm', 'm'))}
COLUMNS = (0, 1, 4)
MODELS = ('base', 'new', 'noaa')
GRID = (360, 181)


def _levels(column):
    return tuple(p for p in gm.LEVELS_PA if column != 1 or p >= 30000)


def _key(ec, h, issue, lead):
    def get(k):
        return ec.codes_get_long(h, k)

    valid = issue + timedelta(hours=lead)
    checks = dict(edition=2, discipline=0, typeOfFirstFixedSurface=100, typeOfSecondFixedSurface=255,
                  centre=7, subCentre=0, generatingProcessIdentifier=96, typeOfGeneratingProcess=2,
                  productionStatusOfProcessedData=0, significanceOfReferenceTime=1,
                  productDefinitionTemplateNumber=0, indicatorOfUnitOfTimeRange=1, forecastTime=lead,
                  dataDate=int(issue.strftime('%Y%m%d')), dataTime=issue.hour*100, second=0,
                  validityDate=int(valid.strftime('%Y%m%d')), validityTime=valid.hour*100)
    for k, expected in checks.items():
        if get(k) != expected:
            raise ValueError('Unexpected GFS metadata: '+k)
    key = get('parameterCategory'), get('parameterNumber')
    if key not in FIELDS:
        raise ValueError('Expected TMP, SPFH or HGT')
    col, units = FIELDS[key]
    if ec.codes_get(h, 'units') not in units:
        raise ValueError('Unexpected GFS units for '+str(key))
    scale = get('scaleFactorOfFirstFixedSurface')
    if scale not in range(-6, 7):
        raise ValueError('Invalid pressure scale')
    p = get('scaledValueOfFirstFixedSurface') * 10.**(-scale)
    if p not in _levels(col):
        raise ValueError('Unexpected pressure level')
    return col, int(p)


def _scalar(ec, h, col, corners):
    values = np.asarray(ec.codes_get_values(h), float)
    if values.shape != (GRID[0]*GRID[1],):
        raise ValueError('Invalid GFS field length')
    missing = ec.codes_get_long(h, 'numberOfMissing')
    if ec.codes_get_long(h, 'bitmapPresent'):
        bitmap = np.asarray(ec.codes_get_array(h, 'bitmap'))
        if (bitmap.shape != values.shape or not np.isin(bitmap, [0, 1]).all()
                or (bitmap == 0).sum() != missing):
            raise ValueError('Invalid GFS bitmap')
        values[bitmap == 0] = np.nan
    elif missing:
        raise ValueError('Unmapped GFS missing values')
    if np.isinf(values).any():
        raise ValueError('Nonfinite GFS value')
    if col == 0:
        values[values <= 0] = np.nan
    elif col == 1:
        values[(values < 0) | (values >= 1)] = np.nan
    elif col == 4:
        # GFS HGT is geopotential height in gpm. IGRA profile operators use Phi.
        values = values * G0
    indices, weights, _ = corners
    return (weights * np.where(weights > 0, values[indices], 0.)).sum(axis=1)


def _frame(ec, path, wind_path, issue, lead, coords):
    corners = grib._corners(coords, *GRID)
    fields, winds = {}, set()
    surface = None
    for source in (wind_path, path):
        with source.open('rb') as stream:
            try:
                while (h := ec.codes_grib_new_from_file(stream)) is not None:
                    try:
                        if grib._grid(ec, h) != GRID:
                            raise ValueError('Wrong GFS grid')
                        if source == wind_path:
                            k = grib._key(ec, h, issue, lead)
                            if k is None:
                                if surface is not None:
                                    raise ValueError('Duplicate surface pressure')
                                surface = gm._surface(ec, h, issue, lead, GRID[0]*GRID[1], corners)
                            elif k[0] not in gm.LEVELS_PA or k in winds:
                                raise ValueError('Unexpected wind level')
                            else:
                                winds.add(k)
                        else:
                            k = _key(ec, h, issue, lead)
                            if k in fields:
                                raise ValueError('Duplicate GFS scalar')
                            fields[k] = _scalar(ec, h, k[0], corners)
                    finally:
                        ec.codes_release(h)
            finally:
                ec.codes_grib_multi_support_reset_file(stream)
    if (surface is None or len(winds) != 2*len(gm.LEVELS_PA)
            or set(fields) != {(c, p) for c in COLUMNS for p in _levels(c)}):
        raise ValueError('Incomplete GFS inventory')
    columns = []
    for col in COLUMNS:
        levels = _levels(col)
        x = np.stack([fields[col, p] for p in levels])
        columns.append(grib._interpolate(np.log(levels), x[..., None], np.log(coords[:, 2]))[:, 0])
    return np.column_stack([*columns, surface])


def _inventory(folder, ref, issue):
    manifest = grib.local_file(local_path(folder, ref['path']))
    files = gm._inventory(pinned(manifest, ref['sha256']), issue)
    return manifest.parent, files


def _pair(folder, entry, wind_folder, wind, issue, lead):
    url = ORIGIN + issue.strftime('/gfs.%Y%m%d/%H/atmos/gfs.t%Hz.pgrb2.1p00') + f'.f{lead:03d}'
    if (entry['url'] != url or not entry['etag'] or not entry['index_sha256']
            or any(entry[k] != wind[k] for k in ('url', 'etag', 'index_sha256', 'last_modified'))):
        raise ValueError('Different GFS generations or unexpected origin')
    return tuple(verified(grib.local_file(local_path(directory, r['path'])), r['sha256'])
                 for directory, r in ((folder, entry), (wind_folder, wind)))


def _cycle(ec, root, thermo, wind, issue, coords):
    folder, entries = _inventory(root/'thermo', thermo, issue)
    wind_folder, wind_entries = _inventory(root/'gfs', wind, issue)
    values = np.full((len(gm.LEADS), len(coords), 4), np.nan)
    hours = coords[:, 3]
    for i, lead in enumerate(gm.LEADS):
        paths = _pair(folder, entries[lead], wind_folder, wind_entries[lead], issue, lead)
        use = np.abs(hours - lead) < 3
        values[i, use] = _frame(ec, *paths, issue, lead, coords[use])
    # Independent time support. Missing humidity must not censor stratospheric T or Phi.
    interpolated = [grib._interpolate(np.asarray(gm.LEADS), values[..., i:i+1], hours, max_gap=3)[:, 0]
                    for i in range(4)]
    ps = interpolated[-1]
    below = coords[:, 2] > ps
    out = np.full((len(coords), 5), np.nan)
    out[:, COLUMNS] = np.column_stack(interpolated[:3])
    out[below | ~np.isfinite(ps)] = np.nan
    return out, dict(below_gfs_surface=int(below.sum()), missing_surface=int((~np.isfinite(ps)).sum()))


def _queries(coords, truth, pos, rows):
    # Retain the original co-location key. Never borrow T, q, Phi from a different sounding.
    eligible = np.isfinite(truth[:, COLUMNS]).any(1)
    keep = eligible & (coords[:, 3] >= 3)
    observed = truth[keep].copy()
    observed[:, 2:4] = np.nan
    if not rows:
        return coords[keep], observed, None, [], 0
    i, j = pos
    mask = keep[i] & np.isin(j, COLUMNS)
    remap = np.cumsum(keep) - 1
    return (coords[keep], observed, (remap[i[mask]], j[mask]), [rows[k] for k in np.flatnonzero(mask)],
            int((eligible & ~keep).sum()))


def _metrics(metrics):
    out = metrics.summary()
    omit = ('u', 'v', 'wind_speed', 'wind_direction')
    for key in omit:
        del out['units'][key]
    out['derived'] = [k for k in out['derived'] if k not in omit]
    for key in ('events_30ms', 'direction_error', 'omega'):
        del out[key]
    for axis in ('total', 'by_lead', 'exact_hpa', 'nearest_hpa', 'by_height_m'):
        rows = [out[axis]] if axis == 'total' else out[axis].values()
        for row in rows:
            for k in omit:
                del row[k]
    out['lead_basis'] = 'UTC hours since issue, (h-3,h] intersect [3,72]'
    return out


def _score(ec, root, key, issue, folder, grid, receipt, policy, holds, wind, thermo, reports, models=MODELS,
           *, target_filter=None):
    coords, truth, pos, rows, coverage = sv._read(folder, issue, holds, policy, target_filter=target_filter)
    coords, truth, pos, rows, early = _queries(coords, truth, pos, rows)
    fields = sv._fields(root/'issued'/key, receipt['cases'][key], grid, models)
    preds = {}
    for k in models:
        preds[k] = np.full_like(truth, np.nan)
        if rows:
            preds[k][pos] = sample(grid, issue, {k: fields[k]}, rows)[k]
    del fields
    preds['gfs'], detail = _cycle(ec, root, thermo, wind, issue, coords)
    season = next(s for s, months in SEASONS.items() if issue.month in months)
    by_issue = ProfileMetrics(PRESSURE)
    for report in (reports['all'], reports[season], by_issue):
        report.add(coords, truth, np.isfinite(truth), preds)
    coverage.update(before_3h=early, rows=len(coords), **detail, total=_metrics(by_issue)['total'])
    return coverage


def _save(output, reports, models=MODELS):
    with (output/'thermo.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['season', 'axis', 'end', 'channel', 'unit', 'observed', 'pairs', *models, 'gfs'])
        for season, metrics in reports.items():
            out = _metrics(metrics)
            name = 'thermo' if season == 'all' else 'thermo_'+season
            atomic_json(output/(name+'.json'), out)
            for axis in ('total', 'by_lead', 'by_height_m', 'exact_hpa', 'nearest_hpa'):
                rows = {'all': out[axis]} if axis == 'total' else out[axis]
                for end, group in rows.items():
                    for k, v in group.items():
                        writer.writerow([season, axis, end, k, out['units'][k], v['observed'], v['n'],
                                         *[v['rmse'][m] for m in (*models, 'gfs')]])


def verify(root, issued_sha, holdout_sha, gfs_index_sha, train, output, thermo_sha):
    import eccodes as ec

    plan = read_json(PLAN)
    dates = calendar(plan)
    grid = build_grid(4)
    sealed = pinned(root/'issued/issued.json', issued_sha)
    holds = pinned(root/'holdout/index.json', holdout_sha)
    wind = pinned(root/'gfs/index.json', gfs_index_sha)
    thermo = pinned(root/'thermo/index.json', thermo_sha)
    sv._validate(plan, sealed, grid, holds, wind, dates)
    if set(thermo) != set(wind):
        raise ValueError('Different GFS thermodynamic cycles')
    config = read_json(sv.POLICY_PLAN)['config_sha256']
    policy = parse_policy(pinned(train/'direct.json', config)['physical_policy'])
    output.mkdir(exist_ok=False)
    reports = {k: ProfileMetrics(PRESSURE) for k in ('all', *SEASONS)}
    used = {}
    with TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        sv._stage(root/'holdout', holds, dates, work)
        ec.codes_grib_multi_support_on()
        try:
            for t in dates:
                key = stamp(t, 'both')
                used[key] = _score(ec, root, key, t, work/key, grid, sealed, policy, holds,
                                   wind[key], thermo[key], reports)
                print(key, used[key]['rows'], used[key]['total']['temperature']['n'], sv._memory(), flush=True)
        finally:
            ec.codes_grib_multi_support_off()
    _save(output, reports)
    for part, digest in [('issued/issued.json', issued_sha), ('holdout/index.json', holdout_sha),
                         ('gfs/index.json', gfs_index_sha), ('thermo/index.json', thermo_sha)]:
        verified(root/part, digest)
    files = {p.name: sha256(p) for p in sorted(output.iterdir())}
    atomic_json(output/'summary.json', dict(
        plan=sealed['plan'], policy=config, issued=issued_sha, holdout=holdout_sha, gfs=gfs_index_sha,
        thermo=thermo_sha, coverage=used, absent=holds['absent'], files=files, max_rss_kib=sv._memory(),
        scientific_acceptance=False, g0=G0, humidity_min_pa=30000, exploratory=True,
        limitations='Retrospective. IGRA header positions. GFS delivery time not certified.'))
    print('Verified', sha256(output/'summary.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'issued_sha', 'holdout_sha', 'gfs_index_sha', 'train', 'output', 'thermo_sha'):
        parser.add_argument(arg, type=Path if arg in ('root', 'train', 'output') else str)
    verify(**vars(parser.parse_args()))
