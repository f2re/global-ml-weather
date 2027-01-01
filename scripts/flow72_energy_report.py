"""Aggregate the sealed FLOW72 wind anomaly budgets on the forecast calendar."""
from argparse import ArgumentParser
import csv
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import median

from global_weather.flow_energy import HOURS, NORM_RTOL
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.vertical import PRESSURE_HPA
from scripts.energy_issuance import stamp
from scripts.flow72_calendar import PLAN, schedule
from scripts.flow72_issue import METHODS, VARIANTS
from scripts.prepare_qc_retraining import pinned


def aggregate(values, initial, alignments):
    """Pool E(t)/E(0) by initial energy. Each defined cosine gets one vote."""
    supported = []
    for value, origin, cosine in zip(values, initial, alignments, strict=True):
        if not all(isfinite(x) and x >= 0 for x in (value, origin)):
            raise ValueError('Invalid anomaly energy')
        if value == 0 or origin == 0:
            if cosine is not None or value > 0:
                raise ValueError('Invalid zero-energy diagnostic')
        elif cosine is None or not -1 <= cosine <= 1:
            raise ValueError('Invalid wind alignment')
        else:
            supported.append(cosine)
    total, start = fsum(values), fsum(initial)
    return (total, total/start if start else None,
            median(supported) if supported else None, len(supported))


def check_case(case, variants=VARIANTS):
    if set(case) != set(variants):
        raise ValueError('Unexpected energy variants')
    base = case['base']
    for row in case.values():
        if (row['hours'] != list(HOURS) or row['pressure_hpa'] != list(PRESSURE_HPA)
                or row['checked_steps'] != 24 or row['supported_cells'] != base['supported_cells']
                or len(row['supported_cells']) != len(PRESSURE_HPA)
                or row['level_j'][0] != base['level_j'][0]):
            raise ValueError('Unmatched analysis or incomplete budget')
        prior = row['level_j'][0]
        for i, (hour, values, cosines, total, _) in enumerate(zip(
                HOURS, row['level_j'], row['alignment_to_initial'], row['total_j'],
                row['total_alignment'], strict=True)):
            if (len(values) != len(PRESSURE_HPA) or len(cosines) != len(PRESSURE_HPA)
                    or not isclose(fsum(values), total, rel_tol=1e-12)):
                raise ValueError('Inconsistent level energy total')
            steps = (hour-HOURS[i-1])//3 if i else 0
            for e, previous, count in zip(values, prior, row['supported_cells'], strict=True):
                if count < 0 or (not count and e) or e > previous * (1+NORM_RTOL)**(2*steps):
                    raise ValueError('Unsupported or growing level energy')
            prior = values


def summarize(cases, variants=VARIANTS):
    for case in cases.values():
        check_case(case, variants)
    totals, levels = {}, []
    for name in variants:
        rows = [case[name] for case in cases.values()]
        columns = ('total_j', 'total_fraction', 'median_alignment', 'alignment_n')
        totals[name] = {k: [] for k in columns}
        for i, hour in enumerate(HOURS):
            result = aggregate([r['total_j'][i] for r in rows], [r['total_j'][0] for r in rows],
                               [r['total_alignment'][i] for r in rows])
            for column, value in zip(columns, result, strict=True):
                totals[name][column].append(value)
            for k, pressure in enumerate(PRESSURE_HPA):
                result = aggregate([r['level_j'][i][k] for r in rows], [r['level_j'][0][k] for r in rows],
                                   [r['alignment_to_initial'][i][k] for r in rows])
                levels.append([name, hour, pressure, *result])
    return totals, levels


def plot(path, totals, best):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    styles = {
        'base': ('NET72', '#3d5377', 'o', '-'),
        'fixed': ('Фиксированная аномалия', '#768494', 's', ':'),
        'decay': ('Затухание', '#bc551c', 'v', '--'),
        'tendency': ('Тенденция', '#845ca6', '^', '--'),
        'transport': ('Перенос', '#1376b8', 'D', '-.'),
        'full': ('Все три механизма', '#a64567', 'x', ':'),
        'new': (f'Выбор по валидации ({best})', '#007364', 'o', '-'),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, metric, title in zip(axes, ('total_fraction', 'median_alignment'),
                                 ('Доля начальной энергии, %', 'Сходство с начальным полем U и V'),
                                 strict=True):
        for name, (label, color, marker, line) in styles.items():
            scale = 100 if metric == 'total_fraction' else 1
            values = [v*scale if v is not None else float('nan') for v in totals[name][metric]]
            ax.plot(HOURS, values, color=color, label=label, marker=marker, linestyle=line,
                    lw=2.6 if name == 'new' else 1.6, ms=5, markerfacecolor='white')
        ax.set_title(title, loc='left', fontsize=12, pad=10)
        ax.set_xticks(HOURS)
        ax.set_xlabel('Срок прогноза, ч')
        if metric == 'total_fraction':
            ax.set_ylim(-3, 105)
        else:
            ax.set_ylim(min(-.03, ax.get_ylim()[0]), 1.05)
        ax.grid(axis='y', color='#dce4ec')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    fig.subplots_adjust(left=.065, right=.97, top=.80, bottom=.34, wspace=.22)
    fig.suptitle('FLOW72   ·   Эволюция аномалий ветра в девяти выпусках',
                 fontsize=16, x=.055, ha='left', y=.97)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc='lower center',
               bbox_to_anchor=(.5, .115), fontsize=9)
    fig.text(.055, .045, 'Слева показано отношение сумм энергий. Справа — медиана взвешенного косинуса '
             'по выпускам с ненулевой энергией.', fontsize=9)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def run(root, issued):
    cfg = read_json(PLAN)
    dates, _ = schedule(cfg)
    keys = {stamp(t, 'both') for t in dates}
    seal = pinned(local_path(root, 'issued/issued.json'), issued)
    if (seal['plan'] != sha256(PLAN) or seal['test_read'] is not False
            or seal['best'] not in cfg['eligible'] or seal['selection'] != cfg['selection']
            or seal['cache'] != cfg['cache'] or set(seal['cases']) != keys
            or any(set(c['files']) != set(METHODS) for c in seal['cases'].values())):
        raise ValueError('Incorrect FLOW72 forecast receipt')
    cases = pinned(local_path(root, 'issued/energy.json'), seal['energy'])
    if set(cases) != keys:
        raise ValueError('Incorrect FLOW72 energy calendar')
    totals, levels = summarize(cases)
    out = root/'budget'
    out.mkdir()
    with (out/'levels.csv').open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['variant', 'hour', 'pressure_hpa', 'energy_j', 'fraction',
                         'median_alignment', 'alignment_n'])
        writer.writerows(levels)
    plot(out/'energy.png', totals, seal['best'])
    atomic_json(out/'energy.json', dict(issued=issued, energy=seal['energy'], plan=seal['plan'],
                best=seal['best'], issues=sorted(keys), hours=list(HOURS), pressure_hpa=list(PRESSURE_HPA),
                variants=totals, aggregation='sum E(t) / sum E(0), median cosine over defined issues',
                checked_steps_per_issue=24, scientific_acceptance=False,
                files={name: sha256(out/name) for name in ('levels.csv', 'energy.png')}))
    print('Budget', sha256(out/'energy.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    run(**vars(parser.parse_args()))
