"""Publish aggregate evidence only, after checking paired counts and source receipts."""
import argparse
import csv
import json
from pathlib import Path

from global_weather.pipeline.io import sha256
from scripts.prepare_qc_retraining import pinned
from scripts.season72_fetch import PLAN

SEASONS = ('DJF', 'MAM', 'JJA', 'SON')


def annual(root, out):
    manifest = pinned(root/'cache/manifest.json', load(root/'issued/issued.json')['cache'])
    windows = manifest['windows']
    with (out/'years.csv').open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        keys = ['inputs', 'targets', 'new_targets', 'stations']
        writer.writerow(['year', 'split', 'windows', 'profile_inputs', 'profile_targets',
                         'extra_profile_scalars_prefilter', 'valid_surface_scalars', 'wind_station_issues'])
        for year in range(2005, 2026):
            split = 'validation' if year == 2025 else 'train'
            rows = [w for w in windows if w['issue'][:4] == str(year) and w['split'] == split]
            if not rows:
                raise ValueError('Missing training or validation year')
            writer.writerow([year, split, len(rows), *(sum(r[k] for r in rows) for k in keys),
                             sum(r['assimilation']['stations'] for r in rows)])


def load(path):
    return json.loads(path.read_text())


def hazards(root, out):
    with (out/'events.csv').open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        fields = ['tp', 'fp', 'fn', 'far', 'pod', 'csi', 'brier', 'threshold']
        writer.writerow(['archive', 'variable', 'season', 'lead', 'method', 'issues', 'pairs', 'events', *fields])
        for folder in ['hazards', 'context', 'aircheck']:
            path = root/folder
            data = load(path/'summary.json')
            receipt = pinned(path/'issued.json', data['issued'])
            source = root/'context' if folder == 'aircheck' else path
            pinned(source/'selection.json', receipt['selection'])
            if (receipt['future_targets_read'] is not False
                    or data.get('selection', receipt['selection']) != receipt['selection']):
                raise ValueError('Invalid event selection')
            if receipt['predictions'] != sha256(path/'predictions.npz'):
                raise ValueError('Changed hazard forecasts')
            for variable, groups in data['channels'].items():
                if folder == 'aircheck' and set(groups['seasons']) != set(SEASONS):
                    raise ValueError('Missing event season')
                for season, block in [('all', groups), *groups.get('seasons', {}).items()]:
                    for lead, row in block.items():
                        if lead == 'seasons':
                            continue
                        for name, metrics in row.items():
                            if not isinstance(metrics, dict) or 'tp' not in metrics:
                                continue
                            if metrics['tp']+metrics['fn'] != row['events'] or metrics['n'] != row['n']:
                                raise ValueError('Unpaired event counts')
                            if season == 'all' and 'seasons' in groups:
                                for key in ['n', 'tp', 'fp', 'fn']:
                                    if sum(s[lead][name][key] for s in groups['seasons'].values()) != metrics[key]:
                                        raise ValueError('Event season mismatch')
                            writer.writerow([folder, variable, season, lead, name, row['issues'], row['n'],
                                             row['events'], *(metrics[f] for f in fields)])


def plot(out, wind, thermo, *, labels=('Новое ядро', 'Прежнее ядро')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    combinations = [('new', labels[0], '#007869'), ('base', labels[1], '#df742e'),
                    ('noaa', 'NOAA 1991–2020', '#777189'), ('gfs', 'GFS', '#2664b4')]
    for ax, field, label in zip(axes.flat, ('u', 'v', 'temperature', 'height'),
                                ('U, м/с', 'V, м/с', 'Температура, К', 'Геопотенциальная высота, м'), strict=True):
        def metrics(s):
            return wind['seasons'][s]['total'] if field in ('u', 'v') else thermo[s]['total'][field]
        for i, (k, name, color) in enumerate(combinations):
            values = [metrics(s)[k]['rmse_'+field] if field in ('u', 'v')
                      else metrics(s)['rmse'][k] for s in SEASONS]
            bars = [float('nan') if x is None else x for x in values]
            ax.bar([x+.19*(i-1.5) for x in range(4)], bars, .18, color=color, label=name)
        ax.set_xticks(range(4), [f"{s}\nn={metrics(s)['n']}" for s in SEASONS], fontsize=9)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e1e5e7')
        ax.set_title(label, loc='left', fontsize=11)
    fig.suptitle('RMSE на отложенных станциях IGRA, +3…+72 ч', fontsize=15, x=.07, ha='left')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, frameon=False, loc='upper left',
               bbox_to_anchor=(.06,.94))
    fig.text(.07,.025,'Два выпуска на сезон 2026 года. n — число пар, сезон определён по месяцу выпуска UTC.', fontsize=9)
    fig.subplots_adjust(left=.07, right=.98, bottom=.13, top=.82, hspace=.48)
    fig.savefig(out/'season.png', dpi=160)
    plt.close(fig)


def run(root, out):
    out.mkdir(exist_ok=False)
    receipt = load(root/'issued/issued.json')
    pinned(root/'fit/selected.json', receipt['selection'])
    ref = load(root/'verify/summary.json')
    for folder in ('verify', 'thermo-score'):
        meta = load(root/folder/'summary.json')
        if any(meta[k] != ref[k] for k in ('holdout', 'gfs', 'policy')):
            raise ValueError('Mismatched verification sources')
        for archive in ('holdout', 'gfs') + (('thermo',) if folder == 'thermo-score' else ()):
            pinned(root/archive/'index.json', meta[archive])
        if meta['issued'] != sha256(root/'issued/issued.json') or meta['plan'] != sha256(PLAN):
            raise ValueError('Inconsistent issuance')
        for name, digest in meta['files'].items():
            if Path(name).name != name or sha256(root/folder/name) != digest:
                raise ValueError('Changed aggregate')
    wind = load(root/'verify/wind.json')
    thermo = {k: load(root/'thermo-score'/('thermo_'+k+'.json')) for k in SEASONS}
    if sum(wind['seasons'][k]['total']['n'] for k in SEASONS) != wind['total']['n']:
        raise ValueError('Season mismatch')
    totals = load(root/'thermo-score/thermo.json')['total']
    for key, total in totals.items():
        if sum(t['total'][key]['n'] for t in thermo.values()) != total['n']:
            raise ValueError('Thermodynamic season mismatch')
    annual(root, out)
    hazards(root, out)
    plot(out, wind, thermo)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))
