"""Verify sealed HIGH72 physical and probability forecasts on disjoint IGRA panels."""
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
from scripts.high72_calendar import PLAN, schedule
from scripts.high72_issue import METHODS, risk_receipt
from scripts.high72_train import selected_epochs
from scripts.net72_external import PANEL, validate_sites
from scripts.net72_verify import measured, timed_targets
from scripts.prepare_qc_retraining import pinned
from scripts.season72_fetch import PLAN as PRIMARY
from scripts.strata72_panel import _recovered, _retry_identity, validate_sites as previous_sites

PANEL_HASHES = {
    'main': 'da4ffda6ec5814eb756872991f0e56d5c9e16a307960576c6e92b3a68f7f554a',
    'external': '437233d48380ed50182aaf03ac71e9630a568800cf210d76184403e83b9cfaa2',
    'previous': '368d14ac7fb0a087785c5b4ea06e52b497c5cb82259badfc159c36a256cf9c4b',
    'exchange': 'c36831b73d2bc9e1be6d708f1fb1138678a29f42338b78e31e1491f9b0b5a8d1',
    'fresh': '74624e1f748d4e8392c98e0558a4b77e460818cb861937ce86730fe970ea61c0',
}
FRESH_PARENT = '280da4a4cbf96afa92f5f5d505e7dfabddc81c154b8f89a8e0d6a478df983128'
VECTORS = '534aa9972380b68424d0fbbdc3e4760995d562b33826dcda4b97c4b360715710'
SCALARS = '29a3ef6ffca9c7fe8e7bcfecec56511db175c635657afa30623033d03e5fc168'


def recovered_sites(root, net, cfg):
    """Reproduce the HIGH72 recovery receipt from both ledgers, without a new request."""
    parent = root/'fresh'
    sites = fresh_sites(root, net, FRESH_PARENT, PLAN)
    original = pinned(parent/'holdout/index.json', FRESH_PARENT)
    identity = _retry_identity(parent, original, FRESH_PARENT)
    retry = read_json(parent/'retry-ledger.json')
    recovered = pinned(parent/'holdout/recovered.json', PANEL_HASHES['fresh'])
    if (len(sites) != 16 or identity['base_charged'] + identity['limit'] != cfg['budget']['igra_bytes']
            or recovered != _recovered(parent, original, retry, identity)):
        raise ValueError('Invalid HIGH72 panel recovery')
    return sites


def risk_model(root, seal):
    prob = risk_receipt(root, seal['probability'], seal['choice'])
    if (prob['plan'] != seal['plan'] or prob['risk_model'] != seal['risk_model']
            or prob['model']['threshold'] != seal['threshold']):
        raise ValueError('Inconsistent HIGH72 probability model or threshold')
    return prob['model']


def verify(root, net, old, train, strata, exchange, issued, panel, field):
    cfg = read_json(PLAN)
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    initial = pinned(root/'initial/index.json', seal['initial'])
    surface = pinned(root/'surface/index.json', initial['surface'])
    extension = pinned(root/'stations/index.json', initial['supplemental'])
    fit = pinned(root/'fit/selected.json', seal['choice'])
    selected_epochs(fit, cfg)
    model = risk_model(root, seal)
    extra = pinned(exchange/'extra/index.json', fit['extra'])
    roster = pinned(exchange/'extra/roster.json', extra['roster'])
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
    exchange_sites = fresh_sites(exchange, net, cfg['exchange_holdout'])
    fresh = recovered_sites(root, net, cfg)
    others = [*secondary, *previous, *exchange_sites, *fresh]
    stations = surface['ordered_ids'] + [s['id'] for s in extension['stations']]
    if (extra['test_read'] is not False or extra['use'] != 'train_targets_only'
            or set(extra['sources']) | set(extra['absent']) != set(roster['ids'])
            or set(roster['ids']).intersection([*primary, *others])
            or extension['plan'] != seal['plan'] or extension['test_targets_read'] is not False
            or len(stations) != len(set(stations))):
        raise ValueError('Changed station inputs or training supplements overlap verification')
    check_sites(primary, others, cache, stations, initial, seal, methods=METHODS)
    store, plan, sites, panel_sha, name = {
        'main': (old, PRIMARY, primary, cfg['panel'], 'index.json'),
        'external': (net/'external', PANEL, secondary, cfg['external'], 'index.json'),
        'previous': (strata/'fresh', PLAN.with_name('strata72.json'), previous, cfg['strata_holdout'], 'recovered.json'),
        'exchange': (exchange/'fresh', PLAN.with_name('exchange72.json'), exchange_sites,
                     cfg['exchange_holdout'], 'index.json'),
        'fresh': (root/'fresh', PLAN, fresh, PANEL_HASHES['fresh'], 'recovered.json'),
    }[panel]
    holds = pinned(store/'holdout'/name, panel_sha)
    if (panel_sha != PANEL_HASHES[panel] or holds['plan'] != sha256(plan) or holds['format']['sha256'] != FORMAT
            or not holds['sources'] or set(holds['sources']).intersection(holds['absent'])
            or set(holds['sources']) | set(holds['absent']) != set(sites)):
        raise ValueError('Invalid IGRA panel')
    dest = root/panel
    dest.mkdir(exist_ok=True)
    timed = field == 'wind_timed'
    score_fields(root, store, train, issued, VECTORS, SCALARS, 'wind' if timed else field,
                 dict(cfg, holdout=sites, holdout_sha=panel_sha), grid, dates, seal, holds, gfs, scalar,
                 METHODS, seal['choice'], target_filter=timed_targets if timed else measured,
                 output_root=dest, timed=timed, risk_model=model if field in ('wind', 'wind_timed') else None)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'net', 'old', 'train', 'strata', 'exchange'):
        parser.add_argument(name, type=Path)
    parser.add_argument('issued')
    parser.add_argument('panel', choices=tuple(PANEL_HASHES))
    parser.add_argument('field', choices=('wind', 'scalars', 'wind_timed'))
    verify(**vars(parser.parse_args()))
