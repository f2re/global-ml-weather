"""Verify every WE-20261215 epoch, reproduce the selection and plot its history."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_extremes import PLAN
from scripts.train_wind_extremes import KINDS, check


def verify_epochs(path, count, result):
    history = []
    for i in range(1, count + 1):
        file = path / f"epoch-{i:04d}.pt"
        row = read_json(file.with_suffix(".json"))
        if (row["epoch"] != i or row["gradients"] is not True or row["sha256"] != sha256(file)
                or not np.isfinite([row["train"], row["validation"]["loss"]]).all()):
            raise ValueError(f"Failed epoch audit at {file}.")
        history.append(row)
    for tag, expected in (("best", min(history, key=lambda r: r["validation"]["loss"])), ("final", history[-1])):
        if expected != {k: v for k, v in result[tag].items() if k != "detail"}:
            raise ValueError(f"Incorrect {tag} epoch or metadata.")
    return history


def support(cache, split):
    with (np.load(cache / f"wind-{split}.npz") as w,
          np.load(cache / f"station-{split}.npz") as a):
        return dict(wind=len(w["x"]), u=int((~w["v"]).sum()), v=int(w["v"].sum()),
                    v_upper=int((w["v"] & w["high"]).sum()), station=len(a["x"]),
                    valid=a["valid"].sum(0).tolist(), events=(a["event"] & a["support"]).sum(0).tolist(),
                    support=a["support"].sum(0).tolist())


def audit(cache, training, digest, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selection = pinned(training / "selection.json", digest)
    check(cache, selection["identity"]["cache"])
    if sha256(PLAN) != selection["identity"]["plan"]:
        raise ValueError("Different plan.")
    count = read_json(PLAN)["epochs"]
    inputs = {s: support(cache, s) for s in ("train", "validation")}
    epochs = {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True, layout="constrained")
    titles = ("Профильный ветер", "Станции", "Станции с весом экстремумов", "Станции с вероятностями")
    for kind, axis, title in zip(KINDS, axes.flat, titles, strict=True):
        result = selection["results"][kind]
        history = verify_epochs(training / kind, count, result)
        best = result["best"]["epoch"]
        epochs[kind] = dict(verified=len(history), best=best, tenth=history[9]["validation"],
                            elapsed=history[-1]["seconds"])
        axis.plot(range(1, count + 1), [r["train"] for r in history], color="#176798", label="Обучение")
        axis.plot(range(1, count + 1), [r["validation"]["loss"] for r in history],
                  color="#ae4420", label="Валидация")
        axis.axvline(best, color="#505050", ls="--", label=f"Выбор · {best}")
        axis.set(title=title, ylabel="Функция потерь")
        axis.grid(alpha=.2)
        axis.legend(frameon=False, loc="best")
    fig.suptitle("Выбор эпохи по данным 2025 года · у каждого варианта своя функция потерь")
    fig.supxlabel("Эпоха обучения выходных слоёв")
    output.mkdir(exist_ok=False)
    fig.savefig(output / "learning.png", dpi=140)
    plt.close(fig)
    atomic_json(output / "verified.json", dict(selection=digest, inputs=inputs, epochs=epochs))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("cache", "training", "digest", "output"):
        parser.add_argument(arg, type=str if arg == "digest" else Path)
    audit(**vars(parser.parse_args()))
