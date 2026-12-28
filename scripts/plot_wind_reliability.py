"""Compare paired WE and WR warning errors and V against control."""
from pathlib import Path
import sys

from global_weather.pipeline.io import read_json


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for i, (split, title) in enumerate([("audit", "2025 · дополнительные выпуски"), ("archive", "2026 · прежние выпуски")]):
        report = read_json(root / (split+".json"))
        events = report["all"]["events"]
        a, b = axes[i]
        for offset, key, label, color in [(-.19, "old", "Прежние", "#8b5c3c"), (.19, "new", "Новые", "#036b83")]:
            scores = [events[key][m] for m in ("far", "pod", "csi")]
            bars = a.bar(np.arange(3)+offset, scores, .37, label=label, color=color)
            a.bar_label(bars, fmt="%.3f", padding=2)
        a.set_xticks(range(3), ["Ложные тревоги", "Полнота", "CSI"])
        a.set(title=title, ylim=(0, 1.1))
        a.legend(frameon=False, loc="upper right")
        for key, label, color in [("control", "Контроль", "#35373a"), ("old", "Прежняя", "#8b5c3c"),
                                  ("new", "Новая", "#036b83")]:
            y = [report[s]["wind"]["high"]["common"][key]["rmse_v"] for s in ("all", "24", "48", "72")]
            b.plot(["Все", "+24 ч", "+48 ч", "+72 ч"], y, "o", label=label, color=color, markersize=8)
        b.set(title="V выше 25 км", ylabel="RMSE, м/с")
        b.set_ylim(0, b.get_ylim()[1]*1.25)
        b.legend(ncol=3, frameon=False, loc="upper center")
        b.grid(alpha=.2)
    fig.suptitle("Предупреждения о ветре и проверка по радиозондам", fontsize=16)
    fig.savefig(root / "comparison.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
