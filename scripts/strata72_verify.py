"""Score sealed STRATA72 forecasts on each IGRA panel, using matched GFS frames."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.grid import build_grid
from global_weather.pipeline.io import read_json, sha256
from scripts.aviation_archive import FORMAT
from scripts.bal72_verify import score_fields
from scripts.energy_issuance import stamp
from scripts.flow72_issue import check_inputs
from scripts.flow72_verify import check_sites
from scripts.net72_external import PANEL, validate_sites
from scripts.net72_verify import measured, timed_targets
from scripts.prepare_qc_retraining import pinned
from scripts.season72_fetch import PLAN as PRIMARY
from scripts.strata72_calendar import PLAN, schedule
from scripts.strata72_issue import METHODS
from scripts.strata72_panel import validate_sites as fresh_sites
from scripts.strata72_plots import selected_epochs

FRESH = '368d14ac7fb0a087785c5b4ea06e52b497c5cb82259badfc159c36a256cf9c4b'
VECTORS = '4f3be600022ab86ec0c8d1ca4f251f8e4e2b5d3e362159c678aa923ffedb77f2'
SCALARS = '86076013ce7dcf014e18a9edcc6cde5b8cc2e3296c274a5815eec9a0aed6a6af'


def verify(root, net, old, train, issued, panel, field):
    cfg = read_json(PLAN)
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    initial = pinned(root/'initial/index.json', seal['initial'])
    surface = pinned(root/'surface/index.json', initial['surface'])
    selected_epochs(pinned(root/'fit/selected.json', seal['choice']), cfg)
    cache = pinned(net/'cache/manifest.json', cfg['cache'])
    dates = check_inputs(cfg, initial, cache, plan=PLAN, calendar=schedule)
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
    fresh = fresh_sites(root, net, recovered=True)
    check_sites(primary, [*secondary, *fresh], cache, surface['ordered_ids'], initial, seal, methods=METHODS)
    dest = root/panel
    store, plan, sites, digest, name = {
        'main': (old, PRIMARY, primary, cfg['panel'], 'index.json'),
        'external': (net/'external', PANEL, secondary, cfg['external'], 'index.json'),
        'fresh': (root/'fresh', PLAN, fresh, FRESH, 'recovered.json'),
    }[panel]
    holds = pinned(store/'holdout'/name, digest)
    if (holds['plan'] != sha256(plan) or holds['format']['sha256'] != FORMAT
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
    parser.add_argument('panel', choices=('main', 'external', 'fresh'))
    parser.add_argument('field', choices=('wind', 'scalars', 'wind_timed'))
    verify(**vars(parser.parse_args()))
