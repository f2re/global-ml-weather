"""Export paired WT evidence, preserving unavailable denominators in the CSV."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import read_arrays, read_json, sha256
from global_weather.wind_warning import LEADS
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import PLAN
from scripts.score_wind_extremes import verified
from scripts.score_wind_tail import thresholds

COHORTS = ("additional", "reserve", "prior", "archive")


def rows(scores):
    for key, summary in scores.items():
        for lead in (*LEADS, "all"):
            score = summary[str(lead)]
            row = dict(cohort=key, lead_h=lead)
            for m, block in score["events"].items():
                for k in ("count", "tp", "fp", "fn", "tn", "far", "pod", "csi", "brier"):
                    row[m+"_"+k] = block[k]
            for support, metrics in score["wind"]["high"].items():
                for name, table in metrics.items():
                    for k in ("count", "rmse_u", "rmse_v", "rmse_vector"):
                        row[f"high_{support}_{name}_{k}"] = table[k]
            row["target_met"] = score["vs_wg"]["pass"]
            yield row


def plot(scores, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 8.6), gridspec_kw={"height_ratios": [1, 1, 1.3]})
    names = ("Дополнительные даты 2026", "Резерв 2025", "Повтор 2025", "Архив 2026")
    for i, (field, label, goal) in enumerate((("far", "Доля ложных предупреждений", -2),
                                               ("pod", "Полнота", 0))):
        ax = axes[i]
        for j, (key, color) in enumerate((("additional", "#086b82"), ("reserve", "#bc5a34"))):
            delta = [scores[key][str(h)]["vs_wg"][field] for h in LEADS]
            ax.plot(LEADS, [100*d if d is not None else np.nan for d in delta], "o-", color=color,
                    lw=1.6, ms=4, label=names[j])
        ax.axhline(goal, ls="--", color="#414b59", lw=1.3, label="Граница допуска")
        ax.set_xticks(LEADS)
        ax.set_xlim(2, 73)
        ax.set_title(label+"  ·  изменение относительно WG, п. п.", loc="left", fontsize=12)
        if not i:
            ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.23), ncol=3, frameon=False)
        else:
            ax.set_xlabel("Срок прогноза, ч")
    ax = axes[2]
    x = np.arange(4)
    for i, (model, label, color) in enumerate((("control", "Контроль", "#908776"), ("we", "WE", "#566598"),
                                               ("wg", "WG", "#bc5a34"), ("new", "WT", "#086b82"))):
        vals = [scores[k]["all"]["wind"]["high"]["common"][model]["rmse_v"] for k in COHORTS]
        bars = ax.bar(x+(i-1.5)*.205, vals, width=.192, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
    counts = [scores[k]["all"]["wind"]["high"]["common"]["new"]["count"] for k in COHORTS]
    ax.set_xticks(x, [f"{name}\nn = {n}" for name, n in zip(names, counts)])
    ax.set_ylim(0, ax.get_ylim()[1]*1.14)
    ax.legend(frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1, 1.01))
    ax.set_title("V выше 25 км  ·  RMSE на общих парах IGRA, м/с", loc="left", fontsize=12)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3e7")
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.subplots_adjust(hspace=.62, top=.88, bottom=.08, left=.06, right=.98)
    fig.savefig(output/"comparison.png", dpi=150)
    plt.close(fig)


def export(root, issued_sha, output):
    issued = pinned(root/"issued.json", issued_sha)
    if issued["plan"] != sha256(PLAN) or issued["targets_read"] is not False:
        raise ValueError("Unrecognized WT product")
    pick = thresholds(issued["rules"])[0]
    scores = {name: read_json(root/(name+".json")) for name in COHORTS}
    seen = set()
    for summary in scores.values():
        if summary["issued"] != issued_sha or summary["scientific_acceptance"] is not False:
            raise ValueError("Forecast lineage mismatch")
        for tag in summary["coverage"]:
            if tag in seen:
                raise ValueError("Duplicate forecast")
            seen.add(tag)
            a = read_arrays(verified(root/"issued"/(tag+".npz"), issued["sealed"][tag]["sha256"]))
            if not np.array_equal(a["prob"], np.where(pick, a["raw"], a["wg"])):
                raise ValueError("Forecast rule differs")
            if not np.isfinite(a["uv"][a["mask"]]).all():
                raise ValueError("Nonfinite wind")
    if set(issued["sealed"]) != seen:
        raise ValueError("Incomplete scores")
    output.mkdir(exist_ok=False)
    table = list(rows(scores))
    with (output/"by-lead.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    plot(scores, output)
    print(len(seen), "sealed forecasts,", len(table), "rows")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("issued_sha")
    parser.add_argument("output", type=Path)
    export(**vars(parser.parse_args()))
