"""Render paired retest panels on the compute node."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.compare_direct_wind import HEIGHT_BANDS


def render(root):
    with (root / "paired.csv").open() as stream:
        rows = {(r["variable"], r["model"], r["height_km"], r["lead_h"]): float(r["rmse"])
                for r in csv.DictReader(stream) if r["mask"] == "monthly"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    methods = [
        ("month", "Климатология", "#333333", ":"),
        ("old_control10", "Контроль до", "#87acca", "--"),
        ("old_direct10", "С физикой до", "#e09776", "--"),
        ("qc_control10", "Контроль после", "#175990", "-"),
        ("qc_direct10", "С физикой после", "#b24414", "-"),
    ]
    for ax, name, title, units in zip(axes.flat,
            ["station_pressure", "station_mean_sea_level_pressure", "u", "v"],
            ["Станционное давление", "Давление на уровне моря", "Зональный ветер U", "Меридиональный ветер V"],
            ["гПа", "гПа", "м/с", "м/с"], strict=True):
        native = name.startswith("station")
        keys = [("all", str(h)) for h in range(3, 73, 3)] if native else [(z, "all") for z in HEIGHT_BANDS]
        for model, label, color, style in methods:
            values = [rows[name, model, z, h] / (100 if native else 1) for z, h in keys]
            x = list(range(3, 73, 3)) if native else HEIGHT_BANDS
            ax.plot(x, values, style, color=color, marker=None if native else "o", label=label, lw=2)
        ax.set(title=title, xlabel="Срок, ч" if native else "Геопотенциальная высота, км", ylabel=f"RMSE, {units}")
        ax.grid(alpha=.2)
    fig.suptitle("Десятая эпоха до и после контроля данных и пересчёта норм", fontsize=16)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, frameon=False, loc="upper center",
               bbox_to_anchor=(.5, .947))
    fig.text(.5, .02, "Три архивных выпуска 2026 года  ·  GHCNh и IGRA  ·  Месячные средние станций и NOAA",
             ha="center")
    fig.tight_layout(rect=(0, .04, 1, .90))
    fig.savefig(root / "paired.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
