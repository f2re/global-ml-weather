"""Verify STABLE72 replay against archived HIGH72 controls and measurements with physical and probability forecasts on disjoint IGRA panels."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.grid import build_grid
from global_weather.pipeline.io import read_json, sha256
from scripts.aviation_archive import FORMAT
from scripts.bal72_verify import score_fields
from scripts.energy_issuance import stamp
from scripts.exchange72_panel import validate_sites as fresh_sites
from scripts.flow72_issue import check_inputs
from scripts.flow72_verify import check_sites
from scripts.high72_calendar import PLAN as HIGH, schedule
from scripts.high72_verify import PANEL_HASHES, SCALARS, VECTORS, recovered_sites
from scripts.stable72_issue import METHODS, REPLAY, reference, risk_receipt
from scripts.stable72_train import PLAN, selected_epochs
from scripts.net72_external import PANEL, validate_sites
from scripts.net72_verify import measured, timed_targets
from scripts.prepare_qc_retraining import pinned
from scripts.season72_fetch import PLAN as PRIMARY
from scripts.strata72_panel import validate_sites as previous_sites


def risk_models(root, seal):
    prob = risk_receipt(root, seal['probability'], seal['choice'])
    diag = prob['diagnostic']
    if (prob['plan'] != seal['plan'] or prob['risk_model'] != seal['risk_model']
            or prob['model']['threshold'] != seal['threshold']
            or diag['model']['threshold'] != seal['diagnostic_threshold']
            or diag['risk_model'] != seal['diagnostic_model']):
        raise ValueError('Inconsistent STABLE72 probability model or threshold')
    return prob['model'], diag['model']


def map_sampler(root, issued, seal, grid, model, netcdf):
    from scripts.high72_map_check import _paired, _read_map, _summary
    index = pinned(root/'netcdf/index.json', netcdf)
    if index['issued'] != issued or set(index['files']) != {k+'.nc' for k in seal['cases']}:
        raise ValueError('Incomplete NetCDF release')
    rows = {}

    def sample(data, cycles, keep, primary):
        key = stamp(cycles[0], 'both')
        if key not in seal['cases'] or key in rows:
            raise ValueError('Unexpected map issue')
        field = _read_map(root/'netcdf'/(key+'.nc'), index['files'][key+'.nc'], grid, cycles[0], seal)
        rows[key] = _paired(data, cycles, keep, model, primary, grid, field)

    def finish():
        if set(rows) != set(seal['cases']):
            raise ValueError('Missing map comparison')
        return dict(**_summary(rows, seal['threshold']), issued=issued, netcdf=netcdf,
                    model=seal['risk_model'], threshold=seal['threshold'], scientific_acceptance=False)

    return sample, finish


def verify(root, net, old, train, strata, exchange, high, issued, panel, field, netcdf=None):
    cfg = read_json(PLAN)
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    prev = reference(high, cfg)
    if (seal['initial'] != cfg['high_initial'] or seal['high_issued'] != cfg['high_issued']
            or any(case['files'][k] != prev['cases'][key]['files'][v]
                   for key, case in seal['cases'].items() for k, v in REPLAY.items())):
        raise ValueError('Different historical controls')
    initial = pinned(high/'initial/index.json', seal['initial'])
    surface = pinned(high/'surface/index.json', initial['surface'])
    extension = pinned(high/'stations/index.json', initial['supplemental'])
    fit = pinned(root/'fit/selected.json', seal['choice'])
    selected_epochs(fit, cfg)
    model, diagnostic = risk_models(root, seal)
    extra = pinned(exchange/'extra/index.json', fit['extra'])
    roster = pinned(exchange/'extra/roster.json', extra['roster'])
    cache = pinned(net/'cache/manifest.json', cfg['cache'])
    dates = check_inputs(cfg, initial, cache, plan=HIGH, calendar=schedule)
    gfs = pinned(root/'gfs/index.json', VECTORS)
    scalar = pinned(root/'thermo/index.json', SCALARS)
    keys = {stamp(t, 'both') for t in dates}
    if (any(set(x) != keys for x in (gfs, scalar, seal['cases']))
            or seal['test_read'] is not False or cache['test_read'] is not False
            or seal['grid'] != grid.fingerprint or seal['plan'] != sha256(PLAN)
            or seal['selection'] != seal['choice'] or seal['control'] != cfg['flow_choice']
            or seal['cache'] != cfg['cache'] or seal['best'] != 'new'
            or seal['energy'] != sha256(root/'issued/energy.json')):
        raise ValueError('Changed forecasts, selection or calendar')
    primary, secondary = read_json(PRIMARY)['holdout'], validate_sites(net)
    previous = previous_sites(strata, net, recovered=True)
    exchange_sites = fresh_sites(exchange, net, cfg['exchange_holdout'])
    fresh = recovered_sites(high, net, read_json(HIGH))
    others = [*secondary, *previous, *exchange_sites, *fresh]
    stations = surface['ordered_ids'] + [s['id'] for s in extension['stations']]
    if (extra['test_read'] is not False or extra['use'] != 'train_targets_only'
            or set(extra['sources']) | set(extra['absent']) != set(roster['ids'])
            or set(roster['ids']).intersection([*primary, *others])
            or extension['plan'] != cfg['high_plan'] or extension['test_targets_read'] is not False
            or len(stations) != len(set(stations))):
        raise ValueError('Changed station inputs or training supplements overlap verification')
    check_sites(primary, others, cache, stations, initial, seal, methods=METHODS)
    store, plan, sites, panel_sha, name = {
        'main': (old, PRIMARY, primary, cfg['panel'], 'index.json'),
        'external': (net/'external', PANEL, secondary, cfg['external'], 'index.json'),
        'previous': (strata/'fresh', PLAN.with_name('strata72.json'), previous, cfg['strata_holdout'], 'recovered.json'),
        'exchange': (exchange/'fresh', PLAN.with_name('exchange72.json'), exchange_sites,
                     cfg['exchange_holdout'], 'index.json'),
        'fresh': (high/'fresh', HIGH, fresh, PANEL_HASHES['fresh'], 'recovered.json'),
    }[panel]
    holds = pinned(store/'holdout'/name, panel_sha)
    if (panel_sha != PANEL_HASHES[panel] or holds['plan'] != sha256(plan) or holds['format']['sha256'] != FORMAT
            or not holds['sources'] or set(holds['sources']).intersection(holds['absent'])
            or set(holds['sources']) | set(holds['absent']) != set(sites)):
        raise ValueError('Invalid IGRA panel')
    dest = root/panel
    dest.mkdir(exist_ok=True)
    timed = field == 'wind_timed'
    if (netcdf is None) != (field != 'wind'):
        raise ValueError('Require the NetCDF index for the primary wind score only')
    map_check = map_sampler(root, issued, seal, grid, model, netcdf) if netcdf else None
    score_fields(root, store, train, issued, VECTORS, SCALARS, 'wind' if timed else field,
                 dict(cfg, holdout=sites, holdout_sha=panel_sha), grid, dates, seal, holds, gfs, scalar,
                 METHODS, seal['choice'], target_filter=timed_targets if timed else measured,
                 output_root=dest, timed=timed, risk_model=model if field != 'scalars' else None,
                 diagnostic_model=diagnostic if field != 'scalars' else None, map_check=map_check)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'old', 'train', 'strata', 'exchange', 'high'):
        parser.add_argument(name, type=Path)
    parser.add_argument('issued')
    parser.add_argument('panel', choices=tuple(PANEL_HASHES))
    parser.add_argument('field', choices=('wind', 'scalars', 'wind_timed'))
    parser.add_argument('--netcdf')
    verify(**vars(parser.parse_args()))
