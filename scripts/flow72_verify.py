"""Score sealed FLOW72 forecasts on either IGRA panel, using matched GFS frames."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.grid import build_grid
from global_weather.pipeline.io import read_json, sha256
from scripts.aviation_archive import FORMAT
from scripts.bal72_verify import score_fields
from scripts.energy_issuance import stamp
from scripts.flow72_calendar import PLAN
from scripts.flow72_issue import METHODS, check_inputs
from scripts.flow72_validate import read_choice
from scripts.net72_external import PANEL, validate_sites
from scripts.net72_verify import measured, timed_targets
from scripts.prepare_qc_retraining import pinned
from scripts.season72_fetch import PLAN as PRIMARY

VECTORS = '9a83ca2a4741b11e1e878edf5a552da7fdbd8668cd258cfd1687b0223018e4d4'
SCALARS = 'e2f891f736b0820e26daaeded50b6ccde3fb401d8c9a3ab6176d7f75a8b4649a'


def check_sites(primary, external, cache, stations, initial, seal, *, methods=METHODS):
    held = set(primary) | set(external)
    if (len(held) != len(primary)+len(external) or held.intersection(stations)
            or any(held.intersection(w['input_sites']+w['target_sites']) for w in cache['windows'])):
        raise ValueError('Overlapping development or evaluation cohorts')
    for key, case in seal['cases'].items():
        item = initial['cases'][key]
        if (set(case['files']) != set(methods) or case['input_sites'] != item['sites']
                or case['files']['noaa'] != item['noaa']
                or held.intersection(case['input_sites'])):
            raise ValueError('Incomplete forecast or held-out input')


def verify(root, net, old, train, issued, field, external=False):
    cfg = read_json(PLAN)
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    initial = pinned(root/'initial/index.json', seal['initial'])
    surface = pinned(root/'surface/index.json', initial['surface'])
    choice = read_choice(root, seal['choice'], cfg)
    cache = pinned(net/'cache/manifest.json', cfg['cache'])
    dates = check_inputs(cfg, initial, cache)
    gfs = pinned(root/'gfs/index.json', VECTORS)
    scalar = pinned(root/'thermo/index.json', SCALARS)
    keys = {stamp(t, 'both') for t in dates}
    if (any(set(x) != keys for x in (gfs, scalar, seal['cases']))
            or seal['test_read'] is not False or cache['test_read'] is not False
            or seal['grid'] != grid.fingerprint or seal['plan'] != sha256(PLAN)
            or seal['selection'] != cfg['selection']
            or seal['cache'] != cfg['cache'] or seal['best'] != choice['best']
            or seal['energy'] != sha256(root/'issued/energy.json')):
        raise ValueError('Changed forecasts, selection or calendar')
    primary, secondary = read_json(PRIMARY)['holdout'], validate_sites(net)
    check_sites(primary, secondary, cache, surface['ordered_ids'], initial, seal)
    if external:
        store, dest, panel, sites = net/'external', root/'external', PANEL, secondary
    else:
        store, dest, panel, sites = old, root, PRIMARY, primary
    digest = cfg['external' if external else 'panel']
    holds = pinned(store/'holdout/index.json', digest)
    if (holds['plan'] != sha256(panel) or holds['format']['sha256'] != FORMAT
            or not holds['sources'] or set(holds['sources']).intersection(holds['absent'])
            or set(holds['sources']) | set(holds['absent']) != set(sites)):
        raise ValueError('Invalid IGRA panel')
    dest.mkdir(exist_ok=True)
    timed = field == 'wind_timed'
    score_fields(root, store, train, issued, VECTORS, SCALARS, 'wind' if timed else field,
                 dict(cfg, holdout=sites, holdout_sha=digest), grid, dates, seal, holds, gfs, scalar,
                 METHODS, seal['choice'], target_filter=timed_targets if timed else measured,
                 output_root=dest, timed=timed)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'old', 'train'):
        parser.add_argument(name, type=Path)
    parser.add_argument('issued')
    parser.add_argument('field', choices=('wind', 'scalars', 'wind_timed'))
    parser.add_argument('--external', action='store_true')
    verify(**vars(parser.parse_args()))
