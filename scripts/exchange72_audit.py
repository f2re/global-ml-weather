"""Reconcile EXCHANGE72 scores, paired contrasts and per-season alert counts."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.alert_metrics import SEASONS
from scripts.exchange72_calendar import PLAN, schedule
from scripts.exchange72_report import EXCHANGE, LABELS, verify_panels
from scripts.exchange72_verify import PANEL_HASHES
from scripts.prepare_qc_retraining import pinned
from scripts.strata72_audit import LEADS, audit, check_alerts
from scripts.strata72_report import issuance


def check_seasons(data, entry):
    """Recompute each status with integer counts and exact rational arithmetic."""
    checked = {}
    for season in SEASONS:
        rows = data['seasons'][season]['by_lead']
        if set(rows) != set(LEADS):
            raise ValueError('Missing seasonal lead')
        status = {key: [] for key in ('pass', 'fail', 'undefined')}
        for h in LEADS:
            status[check_alerts(rows[h], models=(*EXCHANGE.methods, 'gfs'))].append(int(h))
        losses = {h: {k: row[k]['hits'] for k in ('base', 'new')} for h, row in rows.items()
                  if row['base']['hits'] > row['new']['hits']}
        checked[season] = dict(alerts=status, lost_hits=losses)
    if checked != entry['seasonal_alerts']:
        raise ValueError('Changed seasonal warning counts or decisions')


def coverage_sites(folder, digest):
    """Reconstruct stations contributing an admitted profile before the GFS mask."""
    report = pinned(folder/'report/decision.json', digest)
    source = pinned(folder/'wind/summary.json', report['receipts']['verification']['wind'])
    wind = pinned(folder/'wind/wind.json', source['files']['wind.json'])
    fields = ('sites', 'launches', 'unique', 'wind_common')
    coverage = {t: {k: row[k] for k in fields} for t, row in source['coverage'].items()}
    sites = {site for row in coverage.values() for site in row['sites']}
    if (coverage != report['coverage'] or sorted(sites) != report['sites']
            or sum(row['launches'] for row in coverage.values()) != report['launches']
            or wind['excluded_observations'] != report['excluded_wind']):
        raise ValueError('Incorrect station coverage or exclusions')
    return sites


def run(root, issued):
    out = root/'audit.json'
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    cfg = read_json(PLAN)
    verify_panels(cfg)
    dates, gaps = schedule(cfg)
    seal, _ = issuance(root, issued, cfg, dates, gaps, spec=EXCHANGE)
    energy = sha256(root/'issued/energy.json')
    if seal['energy'] != energy:
        raise ValueError('Changed energy diagnostics')
    panels = {k: audit(root/k, issued, seal, dates, PANEL_HASHES[k],
                       spec=EXCHANGE, season_check=check_seasons) for k in LABELS}
    seen = {site for case in seal['cases'].values() for site in case['input_sites']}
    for panel, summary in panels.items():
        sites = coverage_sites(root/panel, summary['decision'])
        if seen & sites:
            raise ValueError('Overlapping observed station identities')
        summary['stations'] = len(sites)
        seen.update(sites)
    atomic_json(out, dict(issued=issued, plan=seal['plan'], panels=panels, scientific_acceptance=False,
                          energy_sha256=energy, posthoc=True, selection_changed=False))
    print('Audit', sha256(out))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    run(**vars(parser.parse_args()))
