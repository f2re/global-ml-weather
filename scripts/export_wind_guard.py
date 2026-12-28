"""Package the lead-specific warning rule next to the hashes and paired WG results."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, sha256
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_guard import PLAN


def thresholds(scores):
    early = scores["all"]["events"]["new"]["threshold"]
    end = scores["all"]["events"]["new"]["threshold_at_72h"]
    if (not 0 <= early <= 1 or end != .05 or scores["72"]["events"]["old"] != scores["72"]["events"]["new"]
            or any(scores[str(h)]["events"]["new"]["threshold"] != early for h in (24, 48))):
        raise ValueError("Endpoint probabilities, scores or thresholds disagree.")
    return {str(h): early if h < 72 else end for h in range(3, 73, 3)}


def export(root, hashes, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cohorts = ("reserve", "prior", "archive")
    summary = {key: pinned(root / (key+".json"), digest)
               for key, digest in zip((*cohorts, "issued"), hashes, strict=True)}
    issue = summary["issued"]
    if issue["plan"] != sha256(PLAN) or issue["targets_read"] is not False:
        raise ValueError("Wrong issue manifest")
    cuts = thresholds(summary["reserve"])
    for key in cohorts:
        if thresholds(summary[key]) != cuts:
            raise ValueError("Different thresholds across evaluations")
    for tag, ref in issue["sealed"].items():
        path = root / "issued" / (tag+".npz")
        if sha256(path) != ref["sha256"]:
            raise ValueError("Wrong forecast hash")
        with np.load(path, allow_pickle=False) as a:
            p = a["prob"]
            if p.shape != (24, 241) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                raise ValueError("Bad probabilities")
    output.mkdir(exist_ok=False)
    atomic_json(output / "warning_rule.json", dict(plan=issue["plan"], issued_sha256=hashes[-1], field="prob",
                threshold_by_lead_hours=cuts, criterion="prob >= threshold", event="speed > train station-month p95",
                scientific_acceptance=False, research_only=True))
    fig, ax = plt.subplots(1, 3, figsize=(13, 5.2))
    ys = np.arange(3)[::-1]
    labels = [f"{title}\n{len(summary[k]['issues'])} вып."
              for k, title in zip(cohorts, ("Резерв 2025", "Повтор 2025", "Архив 2026"), strict=True)]
    for i, (title, metric) in enumerate([("Ложные тревоги, %", "far"), ("Полнота, %", "pod"),
                                          ("V выше 25 км, м/с", "rmse_v")]):
        a = ax[i]
        for j, color in enumerate(("#6e6257", "#00698a")):
            values = []
            for key in cohorts:
                r = summary[key]["all"]
                if i < 2:
                    values.append(100*r["events"][("old", "new")[j]][metric])
                else:
                    values.append(r["wind"]["high"]["common"][("control", "new")[j]][metric])
            y = ys + (.13 if j == 0 else -.13)
            a.scatter(values, y, s=60, color=color, label=(("WE" if i < 2 else "К"), "WG")[j])
            for pos, val in zip(y, values, strict=True):
                a.annotate(f"{val:.{2 if i < 2 else 3}f}".replace(".", ","), (val, pos), (10, -4),
                           textcoords="offset points", fontsize=11, color=color)
        a.set_yticks(ys, labels if not i else [""]*3)
        a.set_ylim(-.45, 2.45)
        a.margins(x=.36)
        a.set_title(title, pad=17)
        a.grid(axis="x", alpha=.18)
        a.spines[["right", "top", "left"]].set_visible(False)
        a.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2, frameon=False)
    fig.suptitle("Проверка прогнозов ветра на общей выборке каждого периода", fontsize=16)
    fig.subplots_adjust(top=.78, left=.105, right=.982, bottom=.19, wspace=.20)
    fig.savefig(output / "guard.png", dpi=132)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("hashes", nargs=4)
    parser.add_argument("output", type=Path)
    export(**vars(parser.parse_args()))
