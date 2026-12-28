"""Make AV20 lead tables and plots on the compute node from signed result files."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import matplotlib
import numpy as np

from scripts.prepare_qc_retraining import pinned

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def report(root, out):
    airports = pinned(root/"evaluation/summary.json","621ace08f95c25a4c0e06f95b95be207298ac281b152b95e816e592b43cfed1e")
    upper = pinned(root/"paired.json","46c4c96438bc9d89af433522a3714cd763bc72644e3b8eae46b789c76d743c13")["paired"]
    out.mkdir(exist_ok=False)
    with (out/"airport.csv").open("w",newline="") as f:
        keys = ("n","rmse","mae","bias","events","brier","tp","fp","fn","far","pod")
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["hours","channel","intersection","method",*keys])
        for lead, results in airports["by_lead"].items():
            for name, item in results.items():
                for subset in ("common","paired"):
                    for method,s in item[subset].items():
                        writer.writerow([lead,name,subset,method,*(s.get(k) for k in keys)])
    with (out/"profiles.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["hours","channel","pairs","rmse20","rmse2","reduction_percent"])
        for lead, results in upper.items():
            for name, s in results.items():
                writer.writerow([lead,name,s["n"],s["long_rmse"],s["recent_rmse"],
                                 100*(1-s["long_rmse"]/s["recent_rmse"])])
    fig, axes = plt.subplots(1,2,figsize=(12,5.4))
    fig.subplots_adjust(left=.10,right=.96,bottom=.24,top=.76,wspace=.44)
    vals = np.array([[100*(1-x["long_rmse"]/x["recent_rmse"]) for x in row.values()]
                     for row in upper.values()]).T
    ax = axes[0]
    ax.imshow(vals,aspect="auto",cmap="Blues",vmin=0,vmax=6)
    ax.set_yticks(range(5),["T","q","U","V","Φ"])
    ax.set_xticks(range(4),["+"+k for k in upper])
    ax.set_xlabel("Срок, ч")
    ax.set_title("Зонды   /   20 лет против 2 лет",loc="left",pad=12)
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,f"{v:.2f}".replace(".",","),ha="center",va="center",color="white" if v>3 else "#122238")
    ax = axes[1]
    rows = list(airports["near"].values())[:8]
    gains = [100*(1-v["common"]["aviation"]["rmse"]/v["common"]["six"]["rmse"]) for v in rows]
    ax.barh(range(8),gains,color="#087976",height=.66)
    for i,v in enumerate(gains):
        ax.text(v+.25,i,f"{v:.1f}".replace(".",","),va="center")
    ax.set_xlim(0,15)
    ax.set_yticks(range(8),["ВНГО","Потолок","Видимость","Осадки 1 ч","Осадки 3 ч *","Осадки 6 ч","Облачность","Порывы"])
    ax.invert_yaxis()
    ax.set_title("Станции   /   +1…+6 ч",loc="left",pad=12)
    ax.set_xlabel("Авиационная история против 6 входов")
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.05,.908,"Снижение RMSE на общих измерениях, %",weight="bold",fontsize=18,color="#122238")
    fig.text(.05,.08,"Архивная проверка 2026 года. Справа 7 выпусков, для часовых осадков 23. * Всего 38 пар. Надёжность тревог не подтверждена.",
             fontsize=9,color="#34485b")
    fig.savefig(out/"results.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    report(**vars(cli.parse_args()))
