"""Plot frozen RANK72 scores, without reading individual observations."""
import csv
import json
from pathlib import Path
from sys import argv


def plot(root):
    for dest in (root/'alerts.png', root/'tables/momentum.csv'):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
    rows = json.loads((root/'momentum.json').read_text())['summaries']
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    with (root/'tables/metrics.csv').open(newline='') as stream:
        metrics = [r for r in csv.DictReader(stream) if r['cohort'] == 'fresh' and r['axis'] == 'lead']
    leads = list(range(3, 73, 3))
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.8), sharex=True)
    for ax, field, title, target in zip(
        axes, ('reduction', 'change'),
        ('Снижение доли ложных тревог, п.п.', 'Изменение полноты, п.п.'), (5, 0), strict=True
    ):
        for k, label, color in [('point_bce', 'Базовые', '#496080'),
                                ('physical_bce', 'Физика', '#00826e'),
                                ('point_rank', 'Базовые и ранжирование', '#8462ac'),
                                ('physical_rank', 'Физика и ранжирование', '#be472e')]:
            subset = [r for r in metrics if r['model'] == k]
            if [int(r['label']) for r in subset] != leads:
                raise ValueError('Expected 24 ordered lead bins')
            ax.plot(leads, [float(r[field] or 'nan') for r in subset], 'o-', ms=4, label=label, color=color)
        ax.axhline(target, color='#373c43', linestyle='--', linewidth=1.2, label='Порог приёмки')
        ax.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=8)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.set_xticks(leads)
        ax.set_xlim(2, 73)
        ax.tick_params(length=0, pad=6)
    axes[-1].set_xlabel('Верхняя граница интервала прогноза, ч', labelpad=9)
    fig.suptitle('Ветер от 30 м/с   /   72 выпуска IGRA   /   сравнение с порогом скорости ядра',
                 x=.06, ha='left', y=.97, fontsize=14, fontweight='bold')
    axes[0].legend(loc='lower left', bbox_to_anchor=(-.01, 1.15), ncol=5, fontsize=9, frameon=False)
    fig.subplots_adjust(hspace=.34, top=.78, bottom=.12, left=.065, right=.98)
    with (root/'alerts.png').open('xb') as handle:
        fig.savefig(handle, format='png', dpi=130)
    plt.close(fig)
    fields = ('cohort', 'slice', 'lead', 'n', 'missing_z')
    with (root/'tables/momentum.csv').open('x', newline='') as stream:
        out = csv.writer(stream, lineterminator='\n')
        out.writerow([*fields, 'method', 'bias_v', 'rmse_v'])
        for row in rows:
            for method, value in row.items():
                if method not in fields:
                    out.writerow([*(row[k] for k in fields), method, value['bias_v'], value['rmse_v']])


if __name__ == '__main__':
    plot(Path(argv[1]))
