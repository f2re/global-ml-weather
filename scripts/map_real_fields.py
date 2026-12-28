"""Native-cell overview for the WP real replay, with no interpolation over holes."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import netcdf_file
from scipy.spatial import cKDTree

from global_weather.grid import unit_xyz
from global_weather.observations import utc
from scripts.issue_real_fields import ISSUE
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified


def render(folder, digest, output):
    meta = pinned(folder/"manifest.json",digest)
    if utc(meta["issue"])!=ISSUE:
        raise ValueError("Wrong issue")
    with netcdf_file(verified(folder/"fields.nc",meta["files"]["fields.nc"]),"r",mmap=False) as nc:
        v = nc.variables
        t, = np.flatnonzero(v["lead_hours"][:]==24)
        settings = [
            ("temperature",850,"Температура воздуха","°C","RdYlBu_r",-273.15,1),
            ("specific_humidity",850,"Удельная влажность","г/кг","YlGnBu",0,1000),
            ("wind_speed",250,"Скорость ветра","м/с","viridis",0,1),
            ("omega",500,"Вертикальная скорость в координатах давления","Па/с","RdBu_r",0,1),
        ]
        longitude,latitude = np.meshgrid(np.linspace(-180,180,1080),np.linspace(-90,90,540))
        xyz = unit_xyz(v["latitude"][:],v["longitude"][:])
        cells = cKDTree(xyz).query(unit_xyz(latitude,longitude))[1]
        fig, axes = plt.subplots(2,2,figsize=(15,9),facecolor="#f5f6f8")
        ink = "#162941"
        fig.subplots_adjust(left=.05,right=.95,bottom=.10,top=.84,wspace=.20,hspace=.30)
        fig.text(.05,.927,"Глобальные поля   /   +24 ч",fontsize=23,color=ink,weight="bold")
        fig.text(.05,.885,"Выпуск 20 января 2026, 06 UTC     •     Прогноз на 21 января, 06 UTC     •     joint-physical, эпоха 10",fontsize=13,color=ink)
        for ax,(key,level,title,unit,palette,shift,scale) in zip(axes.flat,settings):
            j, = np.flatnonzero(v["pressure"][:]==100*level)
            data = (v[key][t,:,j]+shift)*scale
            if not np.isfinite(data).any():
                raise ValueError("Missing map layer")
            lim = np.nanpercentile(np.abs(data),99)
            low, high = (-lim,lim) if key=="omega" else (np.nanmin(data),np.nanmax(data))
            cmap = matplotlib.colormaps[palette].copy()
            cmap.set_bad("#c6cbd0")
            img = ax.imshow(data[cells],origin="lower",extent=(-180,180,-90,90),vmin=low,vmax=high,
                            interpolation="nearest",cmap=cmap,aspect="auto")
            ax.contour(longitude,latitude,v["land_mask"][:][cells],levels=[.5],colors=[ink],alpha=.65,linewidths=.38)
            ax.set_title(f"{title} · {level} гПа",loc="left",fontsize=12,color=ink,pad=9,weight="bold")
            ax.set_xticks(np.arange(-180,181,60))
            ax.set_yticks(np.arange(-60,61,30))
            ax.tick_params(colors=ink,length=0,pad=5,labelsize=9)
            ax.grid(color="white",alpha=.22,linewidth=.45)
            for spine in ax.spines.values():
                spine.set_visible(False)
            bar = fig.colorbar(img,ax=ax,pad=.022,fraction=.043,extend="both" if key=="omega" else "neither")
            bar.ax.tick_params(length=0,labelsize=9)
            bar.outline.set_visible(False)
            bar.ax.set_title(unit,fontsize=10,color=ink)
        fig.text(.05,.05,"Mesh-4   /   2 562 ячейки   •   Цвет ближайшей ячейки, серым показаны пропуски. Контуры суши по сетке модели.",fontsize=11,color=ink)
        fig.text(.05,.024,"Архивный исследовательский расчёт. Отрицательная ω означает подъём. Шкала ω ограничена 99-м процентилем модуля.",fontsize=10,color="#49586e")
        fig.savefig(output,dpi=145)
        plt.close(fig)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("digest")
    parser.add_argument("output",type=Path)
    render(**vars(parser.parse_args()))
