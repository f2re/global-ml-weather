"""Score sealed EXCHANGE72 forecasts on each IGRA panel, using matched GFS frames."""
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
from scripts.exchange72_calendar import PLAN, schedule
from scripts.exchange72_issue import METHODS
from scripts.strata72_panel import validate_sites as previous_sites
from scripts.exchange72_panel import validate_sites as fresh_sites
from scripts.exchange72_train import selected_epochs

PANEL_HASHES = {
    'main': 'da4ffda6ec5814eb756872991f0e56d5c9e16a307960576c6e92b3a68f7f554a',
    'external': '437233d48380ed50182aaf03ac71e9630a568800cf210d76184403e83b9cfaa2',
    'previous': '368d14ac7fb0a087785c5b4ea06e52b497c5cb82259badfc159c36a256cf9c4b',
    'fresh': 'c36831b73d2bc9e1be6d708f1fb1138678a29f42338b78e31e1491f9b0b5a8d1',
}
VECTORS = '27ccb6d9667d0f7c2844b301886814245d12da7e6c8dd3dcfcc04efcf29805c1'
SCALARS = '7e1f45fb07bb442c1ee2d9fd3ca11fbd6e88fac8ed2d9272420a5228ed9fe5a7'


def verify(root, net, old, train, strata, issued, panel, field):
    cfg = read_json(PLAN)
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    initial = pinned(root/'initial/index.json', seal['initial'])
    surface = pinned(root/'surface/index.json', initial['surface'])
    fit = pinned(root/'fit/selected.json', seal['choice'])
    selected_epochs(fit, cfg)
    extra = pinned(root/'extra/index.json', fit['extra'])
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
    previous = previous_sites(strata, net, recovered=True)
    fresh = fresh_sites(root, net, PANEL_HASHES['fresh'])
    if set(extra['sources']).intersection([*primary, *secondary, *previous, *fresh]):
        raise ValueError('Training supplement touches evaluation station')
    check_sites(primary, [*secondary, *previous, *fresh], cache, surface['ordered_ids'], initial, seal, methods=METHODS)
    dest = root/panel
    store, plan, sites, digest, name = {
        'main': (old, PRIMARY, primary, cfg['panel'], 'index.json'),
        'external': (net/'external', PANEL, secondary, cfg['external'], 'index.json'),
        'previous': (strata/'fresh', PLAN.with_name('strata72.json'), previous, cfg['strata_holdout'], 'recovered.json'),
        'fresh': (root/'fresh', PLAN, fresh, PANEL_HASHES['fresh'], 'index.json'),
    }[panel]
    holds = pinned(store/'holdout'/name, digest)
    if (digest != PANEL_HASHES[panel] or holds['plan'] != sha256(plan) or holds['format']['sha256'] != FORMAT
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
    for name in ('root', 'net', 'old', 'train', 'strata'):
        parser.add_argument(name, type=Path)
    parser.add_argument('issued')
    parser.add_argument('panel', choices=tuple(PANEL_HASHES))
    parser.add_argument('field', choices=('wind', 'scalars', 'wind_timed'))
    verify(**vars(parser.parse_args()))
