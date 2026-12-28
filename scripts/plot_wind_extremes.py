"""Plot matched wind errors and explicit event trade-offs."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from global_weather.pipeline.io import read_json
from scripts.compare_direct_wind import HEIGHT_BANDS


def plot(root):
    stats = read_json(root / "summary.json")["totals"]["climate"]
    events = read_json(root / "events.json")["all"]["all"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))
    for name, a in zip(["u", "v"], ax[0], strict=True):
        for model, label, color in [("direct", "Исходная", "#aa480c"), ("damped", "С затуханием", "#c09d27"),
                                    ("wind_best", "После обучения", "#115e95"), ("climatology", "NOAA", "#303539")]:
            a.plot(HEIGHT_BANDS, [stats.get(name, {}).get(z, {}).get(model, {}).get("rmse", np.nan)
                                  for z in HEIGHT_BANDS],
                   "o--" if model == "climatology" else "o-", label=label, color=color, linewidth=2)
        a.set(title=f"Ветер {name.upper()}", ylabel="RMSE, м/с", xlabel="Геопотенциальная высота, км")
        a.grid(alpha=.2)
    events_order = ("cold", "heat", "wind")
    for metric, a, title in zip(["pod", "csi"], ax[1], ["Доля обнаруженных случаев", "Индекс успешности CSI"], strict=True):
        for i, (method, caption, color) in enumerate([("direct", "Исходная", "#aa480c"),
                ("persistence", "Инерция", "#666869"), ("events_best", "Точечный прогноз", "#478181"),
                ("warn_best", "По вероятности", "#115e95")]):
            values = [events[e][method][metric] for e in events_order]
            a.bar(np.arange(3) + (i - 1.5)*.2, [v if v is not None else np.nan for v in values],
                  width=.19, label=caption, color=color)
        a.set_xticks(range(3), ["Холод", "Жара", "Ветер"])
        a.set(title=title, ylim=(0, max(.25, a.get_ylim()[1])))
        a.grid(axis="y", alpha=.2)
    fig.suptitle("Проверка по измерениям IGRA и GHCNh за три архивных выпуска 2026 года", fontsize=15)
    for i, y in enumerate((.94, .47)):
        fig.legend(*ax[i, 0].get_legend_handles_labels(), ncol=4, loc="upper center", bbox_to_anchor=(.5, y), frameon=False)
    fig.subplots_adjust(top=.86, bottom=.08, hspace=.68, wspace=.23, left=.07, right=.98)
    fig.savefig(root / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
