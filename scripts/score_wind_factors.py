"""Freeze WF forecasts for every held-out issue, then run paired verification."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.wind_factor_metrics import HOURS, paired, tables
from global_weather.wind_factors import CODES, ENDS, QUANTILES, profiles
from scripts.evaluate_qc_retraining import REPLAY_SHA, SURFACE_SHA
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_extremes import months
from scripts.score_wind_extremes import verified
from scripts.stage_wind_factors import PLAN, plans, schedule, tag
from scripts.train_wind_factors import context, features, observations, restore
from scripts.train_wind_reliability import history, labels


def check_series(identity, digest, wg):
    """Decision 0046 excludes the pilot even when its weights have valid hashes."""
    if (identity["commit"] != "db4e0b6d1509a3ea3cfb0262ec26da64c186b7b5"
            or identity["stage"] != digest or identity["parent"] != wg["selection"]
            or identity["data"] != SURFACE_SHA):
        raise ValueError("Unexpected training series")


@torch.inference_mode()
def forecast(x, b, c, offset, models):
    n = offset.size
    tensors = [torch.from_numpy(v).float() for v in (
        x.reshape(n, -1), np.tile(b, (len(HOURS), 1)), c.reshape(n, *c.shape[2:]), offset.flatten())]
    results = {}
    for code, head in models.items():
        logits, mag, q = head(*tensors)
        if not logits.isfinite().all():
            raise ValueError("Nonfinite logits")
        results["p"+code] = logits.sigmoid().numpy().reshape(*offset.shape, 3)
        results["m"+code] = mag.numpy().reshape(*offset.shape, 3)
        if q is not None:
            results["q"+code] = q.numpy().reshape(*offset.shape, 3, 3)
    if any(not np.isfinite(v).all() for v in results.values()):
        raise ValueError("Nonfinite forecasts")
    return results


def issue(path, split, t, data, args, stage, meta, prior, frozen, models, norm):
    raw, mask, x, b, c, offset, wg = features(data, t, stage, meta, args)
    name = tag(t)+".npz"
    if split=="fresh":
        a = read_arrays(verified(stage/name, meta["files"][name]))
        if not np.array_equal(raw, a["raw"]) or not np.array_equal(mask, a["valid"]):
            raise ValueError("Changed fresh history")
        wg[-1] = a["endpoint"]
    else:
        old = read_arrays(verified(prior/"issued"/name, frozen["sealed"][tag(t)]["sha256"]))["wg"]
        if not np.array_equal(wg[:-1], old[:-1]):
            raise ValueError("Changed WG forecasts")
        wg = old
    pred = forecast(x, profiles(b, norm)[0], c, offset, models)
    np.savez(path, wg=wg, supports=b[:, ENDS], edges=c[..., 0].sum(-1), **pred)
    return dict(sha256=sha256(path), split=split, date=t.isoformat())


def severity(samples):
    result = {}
    for j, name in enumerate(("wind", "cold", "heat")):
        rows = [a[j] for a in samples]
        y, amount, rate = (np.concatenate([r[key] for r in rows]) for key in ("truth", "amount", "rate"))
        yes = y.astype(bool)
        if not len(y) or not np.isfinite(rate).all():
            raise ValueError("Invalid auxiliary support")
        record = dict(count=len(y), events=int(yes.sum()), train_rate_brier=float(np.mean((rate-y)**2)), models={})
        for code in CODES:
            pred = np.concatenate([r[code] for r in rows]).astype(float)
            p, mag = pred[:, :2].T
            expected = p*mag if code[0]=="1" else mag
            metrics = dict(brier=float(np.mean((p-y)**2)), excess_rmse=float(np.mean((expected-amount)**2)**.5))
            if code[0]=="1" and yes.any():
                diff = amount[yes, None]-pred[yes, 2:]
                q = np.asarray(QUANTILES)
                metrics.update(conditional_rmse=float(np.mean((mag[yes]-amount[yes])**2)**.5),
                               coverage=(diff<=0).mean(0).tolist(), predicted=pred[yes, 2:].mean(0).tolist(),
                               pinball=np.maximum(q*diff, (q-1)*diff).mean(0).tolist())
            record["models"][code] = metrics
        result[name] = record
    return result


def verify(dates, data, args, sealed, folder, cuts, rates):
    climate, limits = args[:2]
    blocks, rankings, samples, support = [], [], [], []
    for t in dates:
        a = read_arrays(verified(folder/(tag(t)+".npz"), sealed[tag(t)]["sha256"]))
        raw, mask = history(data, t)
        y, m = observations(data, t, raw, mask, climate, limits)
        valid, truth, persist = labels(data, t, raw, mask, limits, climate)
        if not np.array_equal(m[..., 0], valid) or not np.array_equal(y[..., 0][valid], truth[valid]):
            raise ValueError("Different WG pairs")
        probs = dict(wg=a["wg"], persistence=persist, **{k:a["p"+k][..., 0] for k in CODES})
        blocks.append({k: tables(truth, valid, p, cuts[k]) for k, p in probs.items()})
        rankings.append((probs["111"], truth, valid))
        support.append(np.column_stack([np.broadcast_to(v, valid.shape)[valid] for v in
                        (*a["supports"].T, a["edges"]>0)]))
        row = []
        for j, idx in enumerate((2, 0, 1)):
            ok = m[..., j]
            record = dict(truth=y[..., j][ok], amount=y[..., j+3][ok], rate=rates[months(t), :, idx][ok])
            for code in CODES:
                cols = [a["p"+code][..., j][ok], a["m"+code][..., j][ok]]
                if code[0]=="1":
                    cols.append(a["q"+code][..., j, :][ok])
                record[code] = np.column_stack(cols)
            row.append(record)
        samples.append(row)
    return dict(**paired(blocks, rankings), auxiliary=severity(samples),
                coverage=np.concatenate(support).mean(0, dtype=float).tolist())


def export(output, results):
    with (output/"by-lead.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "hours", "model", "pairs", "tp", "fp", "fn", "tn", "far", "pod", "csi",
                         "brier", "delta_far", "delta_pod", "pass", "ranking_feasible"])
        for split, scores in results.items():
            for h, row in {**scores["leads"], "all":scores["pooled"]}.items():
                for name, event in row["events"].items():
                    diff = row["vs_wg"].get(name, {})
                    bound = row.get("ranking_bound") if name=="111" else None
                    writer.writerow([split, h, name, *(event[k] for k in
                                    ("count", "tp", "fp", "fn", "tn", "far", "pod", "csi", "brier")),
                                    *(diff.get(k) for k in ("far", "pod", "pass")), bound and bound["feasible"]])
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
    rows = list(results["fresh"]["leads"].values())
    for ax, metric, limit, sign in zip(axes, ("far", "pod"), (2, 0), (-1, 1)):
        for k, label in zip(("100", "010", "001", "111"), ("A", "B", "C", "ABC")):
            values = [r["vs_wg"][k][metric] for r in rows]
            ax.plot(HOURS, [np.nan if v is None else sign*100*v for v in values], marker="o",
                    linewidth=2.5 if k=="111" else 1, label=label, alpha=1 if k=="111" else .55)
        ax.axhline(limit, color="black", ls="--", label="Критерий")
        ax.set_ylabel(("Снижение FAR" if metric=="far" else "Изменение POD")+", п.п.")
        ax.grid(alpha=.18)
        ax.set_xticks(HOURS)
    axes[0].legend(ncol=5)
    axes[0].set_title("Сильный ветер относительно WG на новых архивных датах. Выше лучше")
    axes[-1].set_xlabel("Срок прогноза, ч")
    fig.savefig(output/"leads.png", dpi=150)
    plt.close(fig)


def evaluate(run, previous, training, data_path, wt_context, stage, digest, additional, replay,
             prior, fitted, selection_sha, output):
    torch.set_num_threads(4)
    plan, _, wg, wr = plans()
    selected, meta, args = context(run, previous, training, wt_context, stage, digest)
    frozen = pinned(prior/"issued.json", plan["wt_issued"])
    chosen = pinned(fitted/"selection.json", selection_sha)
    identity = chosen["identity"]
    check_series(identity, digest, wg)
    if frozen["targets_read"] is not False or list(map(utc, meta["calendar"]["fresh"])) != schedule():
        raise ValueError("Provenance mismatch")
    norm = read_arrays(verified(fitted/"profiles.npz", identity["context"]))
    models = {k: restore(fitted, identity, k, chosen["models"][k]["best"]) for k in CODES}
    cuts = {"wg": np.full((24, 1), selected["cutoff"]["threshold"]), "persistence":np.full((24, 1), .5)}
    cuts["wg"][-1] = .05
    for k in CODES:
        rules = [chosen["models"][k]["rules"][str(h)] for h in HOURS]
        if not np.array_equal([r["wg_cut"] for r in rules], cuts["wg"][:, 0]):
            raise ValueError("Different WG cutoffs")
        cuts[k] = np.array([r["cut"] for r in rules])[:, None]
    more = pinned(additional/"controls.json", plan["additional"])
    for path, expected in ((additional/"surface", more["surface"]), (replay, REPLAY_SHA), (data_path, SURFACE_SHA)):
        pinned(path/"dataset.json", expected)
    archive = ObservationDataset(replay)
    extra = ObservationDataset(additional/"surface")
    old = ObservationDataset(data_path)
    sources = dict(fresh=extra, additional=extra, reserve=old, prior=old, archive=archive)
    dates = {s:[utc(t) for t in meta["calendar"][s] if t not in meta["missing"]] for s in sources}
    folder = output/"issued"
    output.mkdir(exist_ok=False)
    folder.mkdir()
    sealed = {}
    for split, windows in dates.items():
        if not windows:
            raise ValueError("Empty cohort")
        for t in windows:
            if tag(t) in sealed:
                raise ValueError("Duplicate date")
            sealed[tag(t)] = issue(folder/(tag(t)+".npz"), split, t, sources[split], args,
                                   stage, meta, prior, frozen, models, norm)
        print("issued", split, len(windows), flush=True)
    atomic_json(output/"issued.json", dict(plan=sha256(PLAN), selection=selection_sha, sealed=sealed,
                targets_read=False, commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    print("sealed", sha256(output/"issued.json"), flush=True)
    parent = pinned(previous/"cache/manifest.json", wr["we_manifest"])
    rates = read_arrays(verified(previous/"cache/reference.npz", parent["files"]["reference.npz"]))["rate"]
    results = {}
    for split, windows in dates.items():
        r = verify(windows, sources[split], args, sealed, folder, cuts, rates)
        results[split] = r
        atomic_json(output/(split+".json"), dict(**r, retrospective=True, issued=sha256(output/"issued.json"),
                                              scientific_acceptance=False))
        print(split, r["passes"], r["confirmed"], flush=True)
    for data in (extra, old, archive):
        verified(data.root/"hourly.npz", data.manifest["hourly_sha256"])
    export(output, results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "previous", "training", "data_path", "wt_context", "stage", "digest",
                "additional", "replay", "prior", "fitted", "selection_sha", "output"):
        parser.add_argument(key, type=str if key in ("digest", "selection_sha") else Path)
    evaluate(**vars(parser.parse_args()))
