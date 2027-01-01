"""Plot the sealed STRATA72 training and free-forecast wind budgets."""
from argparse import ArgumentParser
import csv
from math import isclose, isfinite
from pathlib import Path

from global_weather.flow_energy import HOURS
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from global_weather.vertical import PRESSURE_HPA
from scripts.energy_issuance import stamp
from scripts.flow72_energy_report import summarize
from scripts.prepare_qc_retraining import pinned
from scripts.strata72_calendar import PLAN, schedule
from scripts.strata72_train import ARMS, choose

STYLES = {
    'base': ('FLOW72', '#536677', 's', '--'),
    'height': ('Коэффициенты по давлению', '#8661a1', '^', ':'),
    'moving': ('Обновляемый ветер', '#b47916', 'v', ':'),
    'joint': ('Оба изменения', '#3764ad', 'D', '-.'),
    'standard': ('Дообучение по прежней функции', '#be501e', 's', '--'),
    'new': ('Дообучение с новым штрафом', '#007366', 'o', '-'),
}
VARIANTS = tuple(STYLES)


def selected_epochs(choice, cfg):
    """Check both arms against the same validation formula, including the extra term."""
    history, selected = choice['history'], choice['selected']
    identity = choice['identity']
    if (identity['plan'] != sha256(PLAN) or identity['manifest'] != cfg['cache']
            or identity['checkpoint'] != cfg['checkpoint'] or identity['selection'] != cfg['selection']
            or choice['test_targets_read'] is not False
            or set(history) != set(ARMS) or set(selected) != set(ARMS)):
        raise ValueError('Unverified training receipt')
    epochs = {}
    for arm, rows in history.items():
        best = choose(rows, cfg['epochs'])
        for row in rows:
            for split in ('train', 'validation'):
                x = row[split]
                extra = 0. if arm == 'standard' and split == 'train' else cfg['extra']
                expected = x['profile']+.5*x['station']+cfg['tail']*x['tail']+extra*x['extra']
                if (any(not isfinite(x[k]) or x[k] < 0 for k in ('objective', 'profile', 'station', 'tail', 'extra'))
                        or not isclose(x['objective'], expected, rel_tol=2e-6, abs_tol=2e-7)):
                    raise ValueError('Inconsistent training or validation objective')
        if selected[arm] != best:
            raise ValueError('Selected epoch differs from the earliest validation minimum')
        epochs[arm] = best['epoch']
    for a, b in zip(history['standard'], history['new'], strict=True):
        if any(a[k]['by_lead'] != b[k]['by_lead'] for k in ('train', 'validation')):
            raise ValueError('Different optimization support')
    return epochs


def _axes(ax, title, ticks, xlabel):
    from matplotlib.ticker import MaxNLocator

    ax.set_title(title, loc='left', pad=10, fontsize=12, color='#142c40')
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.margins(x=.12, y=.15)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(lambda value, _: f'{value:.8g}'.replace('.', ','))
    ax.grid(axis='y', color='#e1e6eb')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', labelsize=9, length=0)


def _series(ax, arm, ticks, values):
    label, color, marker, line = STYLES[arm]
    ax.plot(ticks, values, label=label, color=color, marker=marker, linestyle=line,
            linewidth=2.4 if arm == 'new' else 1.7, markersize=6, markerfacecolor='white')


def plot_training(path, history, selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ticks = [r['epoch'] for r in history['new']]
    for ax, arm in zip(axes[0], ARMS, strict=True):
        _series(ax, arm, ticks, [r['train']['objective'] for r in history[arm]])
        _axes(ax, STYLES[arm][0], ticks, 'Эпоха')
    for ax, metric, title in zip(axes[1], ('objective', 'extra'),
                                 ('Валидация по общей функции', 'Новый штраф на валидации без веса 0,05'),
                                 strict=True):
        for arm in ARMS:
            values = [r['validation'][metric] for r in history[arm]]
            _series(ax, arm, ticks, values)
            if metric == 'objective':
                k = selected[arm]
                ax.scatter(k, values[k-1], s=180, facecolors='none', linewidths=1.5,
                           edgecolors=STYLES[arm][1], zorder=4)
        _axes(ax, title, ticks, 'Эпоха')
    fig.suptitle('STRATA72   ·   Обучение на окнах 2005–2024 годов и выбор эпохи по 2025 году',
                 x=.055, y=.97, ha='left', fontsize=15)
    fig.text(.055, .895, 'Потери безразмерны. Верхние графики показывают разные функции обучения. '
             'Сопоставимы значения на нижних графиках.', fontsize=10)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), ncol=2, frameon=False,
               loc='lower center', bbox_to_anchor=(.5, .075))
    fig.text(.055, .035, 'Кольцом отмечен первый минимум общей функции. Выбранные эпохи для прежней '
             f'функции и нового штрафа — {selected["standard"]} и {selected["new"]}.', fontsize=10)
    fig.subplots_adjust(left=.095, right=.97, top=.81, bottom=.21, wspace=.30, hspace=.65)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def plot_energy(path, totals, issues):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    for ax, metric, scale, title in zip(axes, ('total_fraction', 'median_alignment'), (100., 1.),
                                        ('Доля начальной энергии, %', 'Сходство с начальным полем U и V'),
                                        strict=True):
        for arm in VARIANTS:
            values = [float('nan') if x is None else x*scale for x in totals[arm][metric]]
            _series(ax, arm, HOURS, values)
        _axes(ax, title, HOURS, 'Срок прогноза, ч')
    fig.suptitle(f'STRATA72   ·   Аномалии ветра за 2026 год   ·   Выпусков — {issues}',
                 fontsize=16, x=.06, ha='left', y=.97)
    fig.subplots_adjust(left=.085, right=.97, top=.82, bottom=.49, wspace=.25)
    # The six trajectories can nearly coincide. Tabulate their endpoints.
    for i, arm in enumerate(VARIANTS):
        x, y = .06+.47*(i//3), .30-.073*(i % 3)
        label, color, marker, line = STYLES[arm]
        fig.add_artist(plt.Line2D([x, x+.03], [y, y], color=color, linestyle=line,
                                  marker=marker, markersize=5, markerfacecolor='white'))
        fig.text(x+.045, y, label, va='center', fontsize=9.5)
        for j, metric in enumerate(('total_fraction', 'median_alignment')):
            value = totals[arm][metric][-1]
            text = '—' if value is None else (f'{value*100:.2f}%' if j == 0 else f'{value:.4f}')
            fig.text(x+.35+.08*j, y, text.replace('.', ','), va='center', ha='right', fontsize=9.5)
    for x in (.06, .53):
        fig.text(x, .36, 'Вариант на +72 ч', fontsize=9.5, weight='bold')
        fig.text(x+.35, .36, 'Энергия', ha='right', fontsize=9.5, weight='bold')
        fig.text(x+.43, .36, 'Косинус', ha='right', fontsize=9.5, weight='bold')
    fig.text(.06, .048, 'Маска начального анализа. Доля — отношение сумм энергий. '
             'Сходство — медиана взвешенного косинуса по выпускам с ненулевой энергией.', fontsize=9)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def run(root, issued):
    cfg = read_json(PLAN)
    dates, _ = schedule(cfg)
    keys = {stamp(t, 'both') for t in dates}
    seal = pinned(local_path(root, 'issued/issued.json'), issued)
    if (seal['plan'] != sha256(PLAN) or seal['test_read'] is not False or set(seal['cases']) != keys
            or any(set(c['files']) != set(cfg['variants']) for c in seal['cases'].values())):
        raise ValueError('Incorrect STRATA72 forecast receipt')
    cases = pinned(local_path(root, 'issued/energy.json'), seal['energy'])
    if set(cases) != keys:
        raise ValueError('Incorrect STRATA72 energy calendar')
    choice = pinned(local_path(root, 'fit/selected.json'), seal['choice'])
    selected = selected_epochs(choice, cfg)
    totals, levels = summarize(cases, variants=VARIANTS)
    out = root/'plots'
    out.mkdir()
    with (out/'levels.csv').open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['variant', 'hour', 'pressure_hpa', 'energy_j', 'fraction',
                         'median_alignment', 'alignment_n'])
        writer.writerows(levels)
    plot_training(out/'training.png', choice['history'], selected)
    plot_energy(out/'energy.png', totals, len(keys))
    atomic_json(out/'energy.json', dict(issued=issued, energy=seal['energy'], plan=seal['plan'],
                choice=seal['choice'], selected_epochs=selected, issues=sorted(keys), hours=list(HOURS),
                pressure_hpa=list(PRESSURE_HPA), variants=totals, checked_steps_per_issue=24,
                aggregation='sum E(t) / sum E(0), median cosine over defined issues',
                scientific_acceptance=False,
                files={name: sha256(out/name) for name in ('levels.csv', 'energy.png', 'training.png')}))
    print('Plots', sha256(out/'energy.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('issued')
    run(**vars(parser.parse_args()))
