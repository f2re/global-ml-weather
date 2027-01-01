"""Reconcile and plot EXCHANGE72 specialist losses and free-forecast energy."""
from argparse import ArgumentParser
import csv
from itertools import accumulate
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import median

from global_weather.flow_energy import HOURS, NORM_RTOL
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.vertical import PRESSURE_HPA
from scripts.energy_issuance import stamp
from scripts.exchange72_calendar import PLAN, schedule
from scripts.exchange72_issue import METHODS, PAIR, VARIANTS
from scripts.exchange72_train import ARMS, selected_epochs
from scripts.prepare_qc_retraining import pinned
from scripts.strata72_plots import _axes

STEPS = tuple(range(3, 73, 3))
TOP = {str(p): k for k, p in enumerate(PRESSURE_HPA) if p <= 5}
STYLES = {
    'base': ('FLOW72', '#42566c', 's', '--'),
    'flux': ('Обмен', '#8d61a7', '^', ':'),
    'wind': ('Ветер', '#bc7615', 'v', ':'),
    'thermal': ('Термодинамика', '#397ca5', 'D', '-.'),
    'standard': ('Обе ветви', '#bc4c27', 's', '--'),
    'new': ('Больше зондов', '#007366', 'o', '-'),
}
ERRORS = ('max_relative_impulse_error', 'max_relative_column_momentum_error',
          'max_relative_work_error', 'max_relative_column_growth')


def _check_samples(row, base, fraction):
    if (row['hours'] != list(HOURS) or row['pressure_hpa'] != list(PRESSURE_HPA)
            or row['checked_steps'] != 24 or row['supported_cells'] != base['supported_cells']
            or row['level_j'][0] != base['level_j'][0] or not any(row['supported_cells'])):
        raise ValueError('Changed initial fields, support or horizon')
    previous = row['level_j'][0]
    for i, (hour, levels, total) in enumerate(zip(HOURS, row['level_j'], row['total_j'], strict=True)):
        if not isclose(fsum(levels), total, rel_tol=1e-12):
            raise ValueError('Inconsistent total energy')
        steps = (hour-HOURS[i-1])//3 if i else 0
        for _, n, value, old in zip(PRESSURE_HPA, row['supported_cells'], levels, previous, strict=True):
            if (type(n) is not int or n < 0 or not isfinite(value) or value < 0 or (not n and value)
                    or (not fraction and value > old*(1+NORM_RTOL)**(2*steps))):
                raise ValueError('Unsupported energy or growth without exchange')
        previous = levels
    active = row['exchange']['first_active_h']
    if set(active) != set(TOP):
        raise ValueError('Missing upper pressure level')
    for p, k in TOP.items():
        first = active[p]
        initial = row['level_j'][0]
        if first is not None:
            nearest = min((abs(j-k) for j, value in enumerate(initial) if value), default=37)
            if (type(first) is not int or first not in (0, *STEPS) or not row['supported_cells'][k]
                    or (not fraction and first) or first < 3*nearest):
                raise ValueError('Unreachable first activation')
        for hour, values in zip(HOURS, row['level_j'], strict=True):
            if ((first == hour and not values[k])
                    or (values[k] and (first is None or hour < first))):
                raise ValueError('Inconsistent first activation')


def _check_budget(row, fraction):
    x = row['exchange']
    if (x['fraction'] != fraction or x['hours'] != list(STEPS)
            or any(not 0 <= x[k] <= tol*NORM_RTOL for k, tol in zip(ERRORS, (1, 1, 2, 2), strict=True))):
        raise ValueError('Incorrect exchange scheme or residuals')
    previous = row['total_j'][0]
    for hour, before, work, correction, loss in zip(
            STEPS, x['regulated_j'], x['work_j'], x['increment_energy_j'], x['dissipation_j'], strict=True):
        after = before - loss
        if (not all(map(isfinite, (before, work, correction, loss, after)))
                or min(before, work, correction, after) < 0
                or max(before, after) > previous*(1+NORM_RTOL)**2
                or loss < -2*NORM_RTOL*before or abs(work-correction-loss) > 2*NORM_RTOL*before
                or (not fraction and (work or correction or loss))):
            raise ValueError('Inconsistent exchange budget')
        if hour in HOURS and not isclose(after, row['total_j'][HOURS.index(hour)], rel_tol=1e-12):
            raise ValueError('Unmatched energy endpoint')
        previous = after
    # The two float64 reductions divide by gravity on opposite sides of
    # the sum. A no-flux trajectory can therefore have roundoff in this
    # difference, scaled by the level's energy (exactly zero for calm air).
    change = x['net_level_change_j']
    if (len(change) != len(PRESSURE_HPA) or not all(map(isfinite, change))
            or (not fraction and any(abs(d) > e*1e-11 for d, e in zip(change, row['level_j'][0], strict=True)))
            or abs(fsum(change)+fsum(x['dissipation_j'])) > row['total_j'][0]*1e-11):
        raise ValueError('Unbalanced level transfers')


def _aggregate(rows, i, level=None):
    def value(row, name, t):
        return row['total_'+name][t] if level is None else row['level_'+name][t][level]

    angles = []
    for r in rows:
        origin, now = value(r, 'j', 0), value(r, 'j', i)
        cosine = r['total_alignment'][i] if level is None else r['alignment_to_initial'][i][level]
        ratio = value(r, 'fraction', i)
        # A newly moving level has positive energy but no baseline for a ratio or cosine.
        if ((origin and (ratio is None or not isclose(ratio, now/origin, rel_tol=1e-12)))
                or (not origin and ratio is not None)):
            raise ValueError('Invalid energy ratio')
        if now and origin:
            if cosine is None or not -1 <= cosine <= 1:
                raise ValueError('Invalid alignment')
            angles.append(cosine)
        elif cosine is not None:
            raise ValueError('Undefined alignment must be null')
    start = fsum(value(r, 'j', 0) for r in rows)
    total = fsum(value(r, 'j', i) for r in rows)
    return total, total/start if start else None, median(angles) if angles else None, len(angles)


def summarize(cases, transfer):
    if not cases or not 0 < transfer <= .5 or any(set(case) != set(VARIANTS) for case in cases.values()):
        raise ValueError('Missing variants or invalid exchange coefficient')
    totals, levels = {}, []
    for name in VARIANTS:
        fraction = 0. if name in ('base', 'thermal') else transfer
        rows = [case[name] for case in cases.values()]
        for r, case in zip(rows, cases.values(), strict=True):
            _check_samples(r, case['base'], fraction)
            _check_budget(r, fraction)
        columns = ('total_j', 'total_fraction', 'median_alignment', 'alignment_n')
        values = [_aggregate(rows, i) for i in range(len(HOURS))]
        result = dict(zip(columns, map(list, zip(*values, strict=True)), strict=True))
        for i, hour in enumerate(HOURS):
            for k, p in enumerate(PRESSURE_HPA):
                calm = [r for r in rows if r['supported_cells'][k] and not r['level_j'][0][k]]
                levels.append([name, hour, p, *_aggregate(rows, i, k), len(calm),
                               sum(r['level_j'][i][k] > 0 for r in calm), fsum(r['level_j'][i][k] for r in calm)])
        upper = {}
        for p, k in TOP.items():
            calm = {key: c[name] for key, c in cases.items()
                    if c[name]['supported_cells'][k] and not c[name]['level_j'][0][k]}
            first = {key: r['exchange']['first_active_h'][p] for key, r in calm.items()}
            times = [t for t in first.values() if t is not None]
            upper[p] = dict(initially_calm=len(calm), first_active_h=first, activated=len(times),
                            median_first_h=median(times) if times else None,
                            energy_j=[fsum(r['level_j'][i][k] for r in calm.values()) for i in range(len(HOURS))])
        loss = [fsum(r['exchange']['dissipation_j'][i] for r in rows) for i in range(24)]
        start = result['total_j'][0]
        result.update(transfer=fraction, initially_calm=upper, dissipation_j=loss,
                      cumulative_dissipation_fraction=[x/start if start else None for x in accumulate(loss, initial=0.)],
                      **{key: max(r['exchange'][key] for r in rows) for key in ERRORS})
        totals[name] = result
    for a, b in [('thermal', 'base'), ('standard', 'wind')]:
        if any(any(case[a][k] != case[b][k] for k in ('level_j', 'exchange', 'total_alignment'))
               for case in cases.values()):
            raise ValueError('Wind changed during thermal fusion')
    return totals, levels


def plot_training(path, history, selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.7))
    names = ('Термодинамика', 'Ветер', 'Ветер с добавочными зондами')
    for j, (arm, title) in enumerate(zip(ARMS, names, strict=True)):
        ticks = [r['epoch'] for r in history[arm]]
        for i, (split, label, color) in enumerate([('train', 'Обучение', '#52687f'),
                                                  ('validation', 'Валидация', '#007366')]):
            ax = axes[i, j]
            values = [r[split]['objective'] for r in history[arm]]
            ax.plot(ticks, values, 'o-', color=color, linewidth=2, markerfacecolor='white')
            if i:
                k = selected[arm]
                ax.scatter(k, values[k-1], s=180, edgecolors=color, facecolors='none', linewidths=1.6)
            _axes(ax, title if not i else f'Выбор эпохи {selected[arm]}', ticks, 'Эпоха')
            if not j:
                ax.set_ylabel(label, labelpad=12)
    fig.suptitle('EXCHANGE72   ·   Обучение ветвей на окнах 2005–2024 годов и проверка по данным 2025 года',
                 fontsize=15, x=.055, ha='left', y=.97)
    fig.text(.055, .89, 'Значение функции потерь безразмерно. Кольцом отмечен первый минимум на валидации.',
             fontsize=10)
    fig.text(.055, .035, 'Ветровые ветви используют общую валидационную выборку. '
             'У термодинамики другая функция потерь. Шкалы по вертикали различаются.', fontsize=9)
    fig.subplots_adjust(left=.11, right=.98, top=.80, bottom=.15, wspace=.38, hspace=.63)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _percent(value):
    return '—' if value is None else f'{100*value:.3f}%'.replace('.', ',')


def plot_energy(path, totals, issues):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 8))
    _axes(axes[0], 'Остаток энергии, %', HOURS, 'Срок прогноза, ч')
    _axes(axes[1], 'Потери при обмене, %', HOURS, 'Срок прогноза, ч')
    top = axes[2]
    top.set_title('Изначально спокойные слои на +72 ч, Дж', loc='left', pad=10, fontsize=11, color='#142c40')
    top.set_xticks(range(len(TOP)), list(TOP))
    top.set_xlabel('Давление, гПа')
    top.spines[['top', 'right', 'left']].set_visible(False)
    top.grid(axis='y', color='#e1e6eb')
    top.tick_params(axis='y', labelsize=9)
    # Only four distinct wind trajectories are used by the six products.
    drawn = False
    for j, name in enumerate(('base', 'flux', 'wind', 'new')):
        label, color, marker, style = STYLES[name]
        r = totals[name]
        for ax, times, values in ((axes[0], HOURS, r['total_fraction']),
                                  (axes[1], (0, *STEPS), r['cumulative_dissipation_fraction'])):
            ax.plot(times, [100*v if v is not None else float('nan') for v in values],
                    marker=marker, linestyle=style, label=label, color=color,
                    markersize=5, markerfacecolor='white', markevery=1 if ax is axes[0] else 4)
        for k, p in enumerate(TOP):
            value = r['initially_calm'][p]['energy_j'][-1]
            if value > 0:
                drawn = True
                top.scatter(k + (j-2)*.16, value, marker=marker, color=color, s=36, zorder=3)
    if drawn:
        top.set_yscale('log')
    else:
        top.text(.5, .5, 'Нет активации', transform=top.transAxes, ha='center')
    fig.suptitle(f'EXCHANGE72   ·   Энергия аномалий ветра за 2026 год   ·   Выпусков — {issues}',
                 x=.055, ha='left', y=.98, fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(.048, .937),
               ncol=4, frameon=False)
    fig.subplots_adjust(left=.07, right=.98, bottom=.55, top=.825, wspace=.33)
    labels = ('Вариант', 'Остаток к +72 ч', 'Рассеяно обменом', *(p+' гПа' for p in TOP))
    positions = (.055, .315, .49, .602, .712, .822, .932)
    for j, (label, x) in enumerate(zip(labels, positions, strict=True)):
        fig.text(x, .425, label, ha='left' if not j else 'right', fontsize=10, weight='bold')
    for i, name in enumerate(VARIANTS):
        r = totals[name]
        cells = [STYLES[name][0], _percent(r['total_fraction'][-1]), _percent(r['cumulative_dissipation_fraction'][-1])]
        for p in TOP:
            a = r['initially_calm'][p]
            hour = a['median_first_h']
            text = '—' if hour is None else f'+{hour:g} ч'.replace('.', ',')
            cells.append(f"{a['activated']}/{a['initially_calm']}   {text}" if a['initially_calm'] else '—')
        for j, (text, x) in enumerate(zip(cells, positions, strict=True)):
            fig.text(x, .38-.043*i, text, ha='left' if not j else 'right', fontsize=9.5,
                     color='#007366' if name == 'new' else '#142c40')
    fig.text(.055, .105, 'Справа показаны ненулевые суммы энергий изначально спокойных слоёв. '
             'В таблице указаны число активаций, число таких выпусков и медиана первого срока.', fontsize=9)
    fig.text(.055, .068, 'Доли рассчитаны от суммы начальных энергий на исходной маске. '
             'Потери при обмене накоплены за все шаги. Рассеяние не возвращается в виде тепла.', fontsize=9)
    fig.text(.055, .031, 'В варианте «Термодинамика» ветер взят из FLOW72. У вариантов «Обе ветви» и «Ветер» он совпадает. '
             'Активация не подтверждает точность прогноза.', fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(root, issued):
    cfg = read_json(PLAN)
    dates, _ = schedule(cfg)
    keys = {stamp(t, 'both') for t in dates}
    seal = pinned(local_path(root, 'issued/issued.json'), issued)
    if (seal['plan'] != sha256(PLAN) or seal['test_read'] is not False or seal['best'] != 'new'
            or seal['choice'] != seal['selection'] or seal['control'] != cfg['flow_choice']
            or seal['components'] != {k: list(v) for k, v in PAIR.items()} or seal['cache'] != cfg['cache']
            or tuple(cfg['variants']) != METHODS or set(seal['cases']) != keys
            or any(set(c['files']) != set(METHODS) for c in seal['cases'].values())):
        raise ValueError('Incorrect EXCHANGE72 forecast receipt')
    cases = pinned(local_path(root, 'issued/energy.json'), seal['energy'])
    if set(cases) != keys:
        raise ValueError('Incorrect EXCHANGE72 energy calendar')
    choice = pinned(local_path(root, 'fit/selected.json'), seal['choice'])
    selected = selected_epochs(choice, cfg)
    for arm, rows in choice['history'].items():
        for r in rows:
            if (r['fraction'] != (0. if arm == 'thermal' else cfg['transfer'])
                    or any(not isfinite(r[s][k]) or r[s][k] < 0 for s in ('train', 'validation')
                           for k in ('objective', 'profile', 'station', 'tail', 'extra'))):
                raise ValueError('Incorrect training settings or metrics')
    totals, levels = summarize(cases, cfg['transfer'])
    out = root/'plots'
    out.mkdir()
    with (out/'levels.csv').open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['variant', 'hour', 'pressure_hpa', 'energy_j', 'fraction', 'median_alignment',
                         'alignment_n', 'initially_calm_n', 'calm_now_active_n', 'initially_calm_energy_j'])
        writer.writerows(levels)
    plot_training(out/'training.png', choice['history'], selected)
    plot_energy(out/'energy.png', totals, len(keys))
    atomic_json(out/'energy.json', dict(issued=issued, energy=seal['energy'], plan=seal['plan'],
                choice=seal['choice'], selected_epochs=selected, issues=sorted(keys), hours=list(HOURS),
                pressure_hpa=list(PRESSURE_HPA), variants=totals, checked_steps_per_issue=24,
                dissipation_hours=list(STEPS), cumulative_hours=[0, *STEPS],
                aggregation='sum E(t) / sum E(0), median cosine over defined issues. No frictional heating.',
                scientific_acceptance=False,
                files={name: sha256(out/name) for name in ('levels.csv', 'energy.png', 'training.png')}))
    print('Plots', sha256(out/'energy.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    run(**vars(parser.parse_args()))
