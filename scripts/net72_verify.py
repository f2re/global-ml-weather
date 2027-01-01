"""NET72 U/V and thermodynamic skill over matched, surface-qualified IGRA targets."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.grid import build_grid
from global_weather.pipeline.io import read_json, sha256
from global_weather.providers import igra
from scripts.aviation_archive import _blocks
from scripts.bal72_verify import score_fields
from scripts.energy_issuance import stamp
from scripts.net72_calendar import PLAN, calendar
from scripts.net72_initial import cohort
from scripts.net72_issue import INITIAL, METHODS, check_dates
from scripts.net72_pressure import _surface, filter_targets
from scripts.prepare_qc_retraining import pinned

VECTORS = 'fbb957e782e94f8b0bc8a9bd4170ab47bcdfa4b22bdbdf0ceeb4ff409fadd6ba'
SCALARS = 'd710c535d7894f0e3b5bae6e2f4f814995ef19efaf423a761a2078ab7ee570dc'


def measured(folder, holdout, rows):
    ps = {}
    for site in holdout['sources']:
        with igra._stream(folder/(site+'.txt')) as stream:
            for _, block in _blocks(stream, site):
                header, _ = igra._header(block.partition(b'\n')[0].decode('ascii'))
                key = header['provider_message_id']
                values = set(_surface(block))
                if key in ps:
                    values.add(ps[key])
                if values:
                    ps[key] = next(iter(values)) if len(values) == 1 else None
    kept, stats = filter_targets(rows, ps)
    filtered = [r for r in kept if r['variable'] != 'specific_humidity' or r['pressure_pa'] >= 30000]
    return filtered, dict(measured_ps=stats, humidity_excluded=len(kept)-len(filtered))


def timed_targets(folder, holdout, rows):
    kept, audit = measured(folder, holdout, rows)
    subset = [r for r in kept if r['time_basis'] in ('reported_level_time', 'launch_plus_elapsed_seconds')]
    return subset, dict(**audit, unknown_level_time=len(kept)-len(subset))


def verify(root, old, train, issued, field, external=None):
    cfg = read_json(PLAN)
    dates = calendar(cfg)
    grid = build_grid(4)
    seal = pinned(root/'issued/issued.json', issued)
    initial = pinned(root/'initial/index.json', INITIAL)
    check_dates(cfg, initial, grid)
    fit = pinned(root/'fit/selected.json', seal['selection'])
    if (seal['initial'] != INITIAL or seal['control'] != cfg['selection']
            or fit['identity']['plan'] != sha256(PLAN) or fit['identity']['manifest'] != seal['cache']
            or fit['test_targets_read'] is not False):
        raise ValueError('Selection or initial state changed')
    cfg, holds, old, dest = cohort(root, old, cfg, dates, seal, grid, external)
    gfs = pinned(root/'gfs/index.json', VECTORS)
    scalar = pinned(root/'thermo/index.json', SCALARS)
    keys = {stamp(t, 'both') for t in dates}
    if set(gfs) != keys or set(scalar) != keys or any(set(c['files']) != set(METHODS)
                                                     for c in seal['cases'].values()):
        raise ValueError('Incomplete experiment')
    timed = field == 'wind_timed'
    score_fields(root, old, train, issued, VECTORS, SCALARS, 'wind' if timed else field,
                 cfg, grid, dates, seal, holds, gfs, scalar, METHODS, seal['selection'],
                 target_filter=timed_targets if timed else measured, output_root=dest, timed=timed)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'old', 'train'):
        parser.add_argument(name, type=Path)
    parser.add_argument('issued')
    parser.add_argument('field', choices=('wind', 'scalars', 'wind_timed'))
    parser.add_argument('--external')
    verify(**vars(parser.parse_args()))
