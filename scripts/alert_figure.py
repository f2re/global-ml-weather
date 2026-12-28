"""Draw the archived seasonal skill screen from pinned aggregate scores only."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from global_weather.pipeline.io import sha256
from scripts.prepare_qc_retraining import pinned


def draw(folder, wind, station, selection):
    w = pinned(folder/'results/summary.json', wind)
    s = pinned(folder/'station-extra/summary.json', station)
    m = pinned(folder/'fit/selected.json', selection)
    h = np.arange(3,73,3)
    scores = [w['by_lead'][str(k)] for k in h]
    chosen = np.array([m['classifier']['policy'][str(k)]['status']=='selected' for k in h])
    fig, axes = plt.subplots(3,1,figsize=(12,9),height_ratios=[1,1,1.25],layout='constrained')
    fig.suptitle('Прогноз до +72 ч  /  24 архивных выпуска  /  январь–сентябрь 2026', fontsize=17,
                 weight='bold', x=.04, ha='left')
    for ax,k,limit,label in zip(axes[:2],['far_reduction_pp','pod_change_pp'],[2,0],
                                ['Снижение доли ложных тревог','Изменение полноты'],strict=True):
        values = np.array([r[k] if r[k] is not None else np.nan for r in scores])
        ax.set_title(label+'  ·  IGRA, ≥30 м/с, разность с исходным правилом', loc='left')
        ax.axhline(0,color='#8492a0',lw=.8)
        ax.axhline(limit,color='#205489',ls='--',label=f'Цель ≥ {limit} п.п.')
        ax.bar(h,values,width=2,color=np.where(values>=limit,'#008979','#c45036'))
        ax.scatter(h[~chosen],values[~chosen],s=22,color='#6b7485',label='Исходное правило')
        ax.set_xticks(h)
        ax.set_ylabel('п.п.')
        ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
    axes[1].set_xlabel('Конец интервала, ч')
    ax=axes[2]
    ax.set_title('Снижение RMSE после дообучения  ·  станции GHCNh, относительно free',loc='left')
    xs=np.arange(6)
    for i,(name,group) in enumerate(s['seasons'].items()):
        values=[]
        for v in ('temperature','dew_point','eastward_wind','northward_wind','pressure','mean_sea_level_pressure'):
            r=group['station_'+v]['rmse']
            values.append(100*(1-r['long']/r['free']))
        ax.bar(xs+.2*(i-1.5),values,width=.19,label=name,color=['#24518b','#179e91','#ecad3f','#96548b'][i])
    ax.set_xticks(xs,['T','Точка росы','U','V','Давление','Давление МСЛ'])
    ax.axhline(0,color='#8492a0',lw=.8)
    ax.set_ylabel('%')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',alpha=.15)
        ax.set_axisbelow(True)
    dest=folder/'results/season.png'
    if dest.exists():
        raise FileExistsError(dest)
    fig.savefig(dest,dpi=140)
    print('Figure',sha256(dest))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    for name in ('wind','station','selection'):
        parser.add_argument(name)
    draw(**vars(parser.parse_args()))
