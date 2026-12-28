"""Render paired lead plots from a verified GS5 summary on the compute node."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from global_weather.pipeline.io import sha256
from scripts.prepare_qc_retraining import pinned


def draw(folder, digest):
    report = pinned(folder/'summary.json',digest)
    leads = np.arange(3,73,3)
    rows = [report['common']['by_lead'][str(h)] for h in leads]
    primary = report['primary']
    fig, ax = plt.subplots(3,1,figsize=(12,9),layout='constrained',sharex=True,
                           height_ratios=[1,1,.52])
    fig.suptitle('Ветер ≥30 м/с  ·  общая выборка IGRA  ·  24 выпуска января–сентября 2026',
                 fontsize=16, x=.05, ha='left', weight='bold')
    styles = [('noaa','NOAA 1991–2020','#9675bc'),('gfs','GFS 1°','#1c806f'),
              ('interface','Исходное правило','#cf8739'),(primary,'Новая модель','#203e75')]
    for a,metric,label in zip(ax[:2],('far','pod'),('Доля ложных тревог, %','Полнота, %'),strict=True):
        for key,legend,color in styles:
            vals = [r[key][metric] for r in rows]
            y = [np.nan if x is None else 100*x for x in vals]
            a.plot(leads,y,label=legend,color=color,lw=2,marker='o' if key==primary else None,
                   ms=4,ls='--' if key==primary else '-')
        a.set_title(label,loc='left',fontsize=12)
        a.set_ylim(bottom=0)
        a.set_yticks(np.arange(0,101,20))
        a.set_ylim(0,105)
    ax[0].legend(loc='upper left',ncol=4,frameon=False)
    ax[2].bar(leads,[r['events'] for r in rows],width=1.9,color='#58789c')
    ax[2].set_title('Число измерений со скоростью от 30 м/с',loc='left',fontsize=12)
    ax[2].set_xticks(leads)
    ax[2].set_xlabel('Конец трёхчасового интервала прогноза, ч')
    for a in ax:
        a.grid(axis='y',alpha=.22)
        a.set_axisbelow(True)
        a.spines[['top','right','left']].set_visible(False)
    path=folder/'wind.png'
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path,dpi=128)
    print('Figure',sha256(path))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('digest')
    draw(**vars(parser.parse_args()))
