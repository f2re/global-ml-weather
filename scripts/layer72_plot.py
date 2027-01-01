"""Visualize two disjoint LAYER72 evaluations from their sealed tables."""
import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import read_json
from scripts.rank72_loss import LAYERS, LEADS
from scripts.score_wind_extremes import verified


def table(root, split, stem, model, axis):
    files = read_json(root/'decision.json')['files']
    path = f'{split}/{stem}.csv'
    with verified(root/path, files[path]).open() as f:
        rows = [r for r in csv.DictReader(f) if r['model'] == model and r['axis'] == axis]
    labels = {r['label']: r for r in rows}
    keys = ([str(h) for h in LEADS] if axis == 'lead'
            else [f'{h}/{name}' for name in LAYERS for h in LEADS])
    if len(rows) != len(keys) or labels.keys() != set(keys):
        raise ValueError('Incomplete comparison')
    return [labels[k] for k in keys]


def draw(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True,
                             gridspec_kw={'height_ratios': [1.1, 1.0, .9]})
    fig.subplots_adjust(left=.112, right=.97, top=.835, bottom=.12, hspace=.48)
    ink = '#19334A'
    fig.suptitle('Сильный ветер от 30 м/с   •   Сравнение с порогом скорости ядра',
                 x=.11, y=.975, ha='left', fontsize=17, fontweight='bold', color=ink)
    for folder, split, arm, label, color, marker in [
            ('evaluation', 'test', 'layer_near', 'Классификатор, 144 даты', '#315FAB', 'o'),
            ('safety', 'confirmation', 'layer_near', 'Классификатор, 72 даты', '#C05A29', '^'),
            ('safety', 'confirmation', 'protected', 'С защитой, те же 72 даты', '#007B71', 's')]:
        rows = table(root/folder, split, 'metrics', arm, 'lead')
        for ax, key in zip(axes[:2], ('reduction', 'change')):
            values = [float(row[key] or 'nan') for row in rows]
            ax.plot(LEADS, values, color=color, label=label, marker=marker, lw=1.6, markersize=4.5)
    axes[0].axhline(5, color=ink, ls='--', lw=1)
    axes[0].text(72, 5.2, 'Цель  +5 п.п.', color=ink, ha='right', va='bottom')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False, bbox_to_anchor=(.104, .94),
               loc='upper left', fontsize=11)
    for ax, title in zip(axes[:2], ('Снижение FAR, п.п.', 'Изменение полноты, п.п.')):
        ax.set_title(title, loc='left', fontsize=12, color=ink)
        ax.axhline(0, color='#708AA5', lw=.9, zorder=0)
        ax.grid(axis='y', color='#DAE3E9', lw=.5)
        ax.margins(y=.18)

    cells = table(root/'evaluation', 'test', 'lead_layer', 'layer_near', 'lead_layer')
    z = np.array([int(r['gained'])-int(r['lost']) if int(r['events']) else np.nan for r in cells]).reshape(4, 24)
    vmax = max(1., np.nanmax(abs(z)))
    ax = axes[2]
    ax.set_title('Изменение числа попаданий по слоям давления, гПа   •   144 даты', loc='left',
                 fontsize=12, color=ink)
    ax.imshow(z, cmap='RdBu', vmin=-vmax, vmax=vmax, extent=(1.5, 73.5, 3.5, -.5), aspect='auto')
    for (i, j), v in np.ndenumerate(z):
        label = '—' if np.isnan(v) else (f'{int(v):+}' if v else '0')
        ax.text(LEADS[j], i, label, ha='center', va='center', fontsize=9,
                color='white' if abs(v) > vmax*.55 else ink)
    ax.set_yticks(range(4), ['≤100', '(100, 300]', '(300, 700]', '>700'])
    ax.set_xticks(LEADS)
    ax.set_xlabel('Срок прогноза, ч', labelpad=7)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink)
    fig.text(.11, .025, 'Положительные изменения означают улучшение. Прочерк означает отсутствие событий.'
             ' На +3 ч точное время уровня известно лишь для части пар.', fontsize=9, color=ink)
    dest = root/'alerts.png'
    with dest.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    draw(**vars(parser.parse_args()))
