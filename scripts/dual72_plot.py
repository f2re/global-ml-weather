"""Render lead-wise paired effects and controls from verified DUAL72 summaries."""
from argparse import ArgumentParser
import csv
from pathlib import Path

from global_weather.pipeline.io import read_json
from scripts.rank72_loss import LEADS
from scripts.score_wind_extremes import verified


def draw(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plan = read_json(root/'evaluation/decision.json')
    support = read_json(root/'controls/summary.json')
    if plan['issued'] != support['issued']:
        raise ValueError('Different test releases')
    path = 'test/metrics.csv'
    with verified(root/'evaluation'/path, plan['files'][path]).open() as f:
        rows = [r for r in csv.DictReader(f) if r['axis'] == 'lead']
    for key in ('dual', 'cancel', 'detect'):
        if [int(r['label']) for r in rows if r['model'] == key] != list(LEADS):
            raise ValueError('Unexpected lead bins')
    fig = plt.figure(figsize=(13.8, 7.8))
    layout = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], left=.07, right=.95,
                              bottom=.145, top=.81, hspace=.48, wspace=.32)
    ink = '#18354C'
    fig.suptitle('Ветер от 30 м/с    •    72 отложенных выпуска IGRA за 2017–2022 годы',
                 x=.07, y=.974, ha='left', fontsize=17, color=ink, fontweight='bold')
    for i, (metric, title) in enumerate([('reduction', 'Снижение FAR, п.п.'), ('change', 'Изменение полноты, п.п.')]):
        ax = fig.add_subplot(layout[i, 0])
        ax.set_title(title, loc='left', color=ink, fontsize=12, pad=10)
        ax.grid(axis='y', color='#E3E8EB', lw=.8)
        ax.spines[:].set_visible(False)
        ax.axhline(0, color='#607D8C', linewidth=1)
        if i == 0:
            ax.axhline(5, color=ink, ls='--', lw=1, label='Цель по FAR')
        for model, label, color, symbol in [
                ('detect', 'Только добавление', '#087E75', '^'),
                ('cancel', 'Только отмена', '#C25121', 's'),
                ('dual', 'Оба действия', '#274C98', 'o')]:
            y = [float(r[metric] or 'nan') for r in rows if r['model'] == model]
            ax.plot(LEADS, y, lw=2 if model == 'dual' else 1.2, label=label, color=color,
                    marker=symbol, ms=5, markerfacecolor='white' if model == 'dual' else color)
        ax.set_xlim(1, 74)
        ax.set_xticks(LEADS)
        ax.tick_params(length=0, labelsize=9, pad=5, colors=ink)
        ax.margins(y=.15)
        if i == 0:
            fig.legend(*ax.get_legend_handles_labels(), ncol=4, frameon=False, loc='upper left',
                       bbox_to_anchor=(.062, .93), fontsize=10)
        else:
            ax.set_xlabel('Срок прогноза, ч', color=ink, labelpad=8)
    info = support['masks']['gfs']
    with verified(root/'controls/gfs.csv', info['table']).open() as f:
        data = {r['model']: r for r in csv.DictReader(f) if r['axis'] == 'total'}
    for i, (metric, title) in enumerate([('far', 'FAR, %    ↓'), ('pod', 'Полнота, %    ↑')]):
        ax = fig.add_subplot(layout[i, 1])
        ax.set_title(title+'     4 выпуска с GFS', loc='left', fontsize=12, color=ink, pad=10)
        values = [float(data[k][metric])*100 for k in ('base', 'dual', 'persistence', 'noaa', 'gfs')]
        bars = ax.barh(range(5), values, height=.63, color=['#859EAC', '#274C98', '#859EAC', '#859EAC', '#087E75'])
        ax.set_yticks(range(5), ['Ядро', 'Две модели', 'Инерция', 'NOAA', 'GFS'])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values)*1.25)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink)
        ax.bar_label(bars, labels=[f'{v:.2f}'.replace('.', ',') for v in values],
                     padding=6, fontsize=10, color=ink)
    fig.text(.07, .04, 'Слева положительное изменение означает улучшение относительно ядра. '
             f'Справа общая маска из {info["n"]} векторов за четыре сезона 2022 года.', fontsize=10, color=ink)
    with (root/'alerts.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    draw(**vars(parser.parse_args()))
