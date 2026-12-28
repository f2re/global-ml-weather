"""Train WR warning probabilities on dense guarded GHCNh, select on WE validation only."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn

from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.station_climatology import StationClimatology
from global_weather.wind_warning import features
from scripts.evaluate_qc_retraining import SURFACE_SHA
from scripts.prepare_qc_retraining import HOUR, START, STOP, pinned
from scripts.prepare_wind_extremes import months
from scripts.prepare_wind_reliability import PLAN, check_plan, device
from scripts.score_wind_extremes import last_pair, verified

LEADS = np.arange(3, 73, 3)


def control_file(root, meta, issue):
    path = root / issue.strftime("%Y%m%dT%H%M%SZ.npz")
    return read_arrays(verified(path, meta["files"][path.name]))


def station_context(run, previous, plan):
    cache = previous / "cache"
    meta = pinned(cache / "manifest.json", plan["we_manifest"])
    ref = read_arrays(verified(cache / "reference.npz", meta["files"]["reference.npz"]))
    climate = StationClimatology.load(verified(run / "direct/station_climatology.npz", plan["normalization_sha256"]))
    if not np.array_equal(climate.std, ref["scales"]):
        raise ValueError("Changed anomaly scales")
    return climate, ref["limits"]


def speed(a):
    return np.hypot(a[..., 2].astype(float), a[..., 3].astype(float))


def occurrence(data, limits):
    """Station UTC-hour propensity. For train examples use only the other train year."""
    ts = [START + i * HOUR for i in range(1, STOP)]
    month = np.array([t.month - 1 for t in ts])
    year = np.array([t.year for t in ts])
    hour = np.arange(1, STOP) % 24
    valid = data.mask[1:STOP, :, 2:4].all(-1) & np.isfinite(limits[month, :, 2])
    truth = valid & (speed(data.values[1:STOP]) > limits[month, :, 2])
    shape = (2, 12, 24, len(data.latlon))
    n, hits = np.zeros(shape), np.zeros(shape)
    index = (year - 2023, month, hour)
    np.add.at(n, index, valid)
    np.add.at(hits, index, truth)
    # Smooth in local time across the midnight boundary, then across months.
    def smooth(x):
        return x + .5 * (np.roll(x, -1, 2) + np.roll(x, 1, 2))
    n, hits = smooth(n), smooth(hits)
    rate = (hits + 1.) / (n + 20.)
    annual = (hits.sum(1, keepdims=True) + 1.) / (n.sum(1, keepdims=True) + 20.)
    return np.stack([rate, np.broadcast_to(annual, rate.shape)], axis=-1).astype(np.float32)


def predictors(raw, mask, latlon, climate, limits, prior, issue):
    x = features(raw, mask, latlon, climate.monthly, climate.std, limits, issue)
    times = [issue + int(h) * HOUR for h in LEADS]
    extra = np.stack([prior[2024 - t.year, t.month-1, t.hour] if t.year in (2023, 2024)
                      else prior[:, t.month-1, t.hour].mean(0) for t in times])
    return np.concatenate((x, 10 * extra), axis=-1)


def history(data, issue):
    h = (issue - START) // HOUR
    idx = np.arange(h-11, h+1)
    m = data.mask[idx] & (data.available[idx] <= h * 3600)
    return np.where(m, data.values[idx], 0.), m


def labels(data, issue, raw, mask, limits, climate):
    idx = (issue - START) // HOUR + LEADS
    m = months(issue)
    cutoff = limits[m, :, 2]
    prior = last_pair(raw, mask)
    valid = (data.mask[idx, :, 2:4].all(-1) & np.isfinite(cutoff) & np.isfinite(prior).all(-1)
             & (climate.monthly_counts[m, :, 2:4] > 0).all(-1))
    truth = speed(data.values[idx]) > cutoff
    persistence = np.hypot(*prior.astype(np.float64).T)[None] > cutoff
    return valid, truth, persistence


def examples(data, climate, limits, prior, controls=None, meta=None):
    train = controls is None
    dates = ([START + h * HOUR for h in range(60, STOP-72-42, 12)] if train
             else list(map(utc, meta["calendar"]["validation"])))
    x, y, baseline = [], [], []
    for t in dates:
        raw, mask = history(data, t)
        valid, truth, _ = labels(data, t, raw, mask, limits, climate)
        if not train:
            old = control_file(controls, meta, t)
            if not np.array_equal(old["raw"], raw) or not np.array_equal(old["valid"], mask):
                raise ValueError("Wrong validation history")
            baseline.append(old["old"][valid])
        x.append(predictors(raw, mask, data.latlon, climate, limits, prior, t)[valid])
        y.append(truth[valid])
    print("examples", "train" if train else "validation", len(dates), dates[0], dates[-1], flush=True)
    return np.concatenate(x), np.concatenate(y), None if train else np.concatenate(baseline)


def choose_cutoff(p, obs, old):
    if not (len(p) == len(obs) == len(old) and obs.any() and (~obs).any()):
        raise ValueError("Missing paired observations")
    for a in (old, p):
        if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
            raise ValueError("Invalid probability")
    base = old >= .05
    recall = (obs & base).sum() / obs.sum()
    csi = (obs & base).sum() / (obs | base).sum()
    idx = np.argsort(-p, kind="stable")
    n = np.arange(1, len(p)+1)
    hits = obs[idx].cumsum()
    pod, far = hits / obs.sum(), 1 - hits / n
    eligible = (np.r_[p[idx][1:] != p[idx][:-1], True] & (pod >= recall + .06)
                & (hits / (obs.sum() + n - hits) >= csi))
    choices = np.flatnonzero(eligible)
    if not len(choices):
        raise ValueError("No threshold preserves recall margin and CSI.")
    j = choices[np.lexsort((-pod[choices], far[choices]))[0]]
    return dict(threshold=float(p[idx[j]]), recall=float(pod[j]), far=float(far[j]),
                old_recall=float(recall), old_far=float((base & ~obs).sum()/base.sum()) if base.any() else None,
                old_brier=float(np.mean((old.astype(float) - obs)**2)), n=len(obs), positives=int(obs.sum()))


def network(width):
    return nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))


def train(run, previous, controls, digest, data_path, output):
    plan = check_plan()
    dev = device()
    torch.manual_seed(plan["seed"])
    torch.use_deterministic_algorithms(True)
    meta = pinned(controls / "controls.json", digest)
    if meta["plan"] != sha256(PLAN) or meta["audit_targets_read"] is not False:
        raise ValueError("Unexpected controls")
    pinned(data_path / "dataset.json", SURFACE_SHA)
    data = ObservationDataset(data_path)
    climate, limits = station_context(run, previous, plan)
    prior = occurrence(data, limits)
    output.mkdir(exist_ok=False)
    val_x, val_y, old = examples(data, climate, limits, prior, controls, meta)
    x, y, _ = examples(data, climate, limits, prior)
    center = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(x.std(0, dtype=np.float64), .01).astype(np.float32)
    np.savez(output / "norm.npz", center=center, scale=scale, prior=prior, latlon=data.latlon)
    x -= center
    x /= scale
    x = torch.from_numpy(x).to(dev)
    y = torch.tensor(y, device=dev, dtype=torch.float32)
    val_x = torch.tensor((val_x-center)/scale, device=dev)
    model = network(x.shape[-1]).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    identity = dict(controls=digest, plan=sha256(PLAN), norm=sha256(output / "norm.npz"), torch=str(torch.__version__),
                    device=dev, cuda=torch.version.cuda, width=x.shape[-1], train=len(x), positives=int(y.sum()),
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    print(identity, flush=True)
    records = []
    for epoch in range(1, plan["epochs"]+1):
        model.train()
        active = torch.zeros(len(list(model.parameters())), dtype=torch.bool, device=dev)
        loss_sum = torch.zeros((), device=dev)
        for idx in torch.randperm(len(x), device=dev).split(plan["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[idx]).flatten(), y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            active |= torch.stack([a.grad.abs().sum() > 0 for a in model.parameters()])
            optimizer.step()
            loss_sum += loss.detach() * len(idx)
        if not active.all() or not torch.isfinite(loss_sum):
            raise ValueError("Gradient or training failure")
        with torch.inference_mode():
            p = model.eval()(val_x).flatten().sigmoid().cpu().numpy()
        brier = float(np.mean((p.astype(float)-val_y)**2))
        if not np.isfinite(brier):
            raise ValueError("Invalid validation score.")
        path = output / f"epoch-{epoch:04d}.pt"
        with path.open("xb") as f:
            torch.save(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), identity=identity,
                            rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if dev=="cuda" else None), f)
        row = dict(epoch=epoch, brier=brier, train=float(loss_sum / len(x)), sha256=sha256(path), gradients=True)
        atomic_json(path.with_suffix(".json"), row)
        records.append(row)
        print(epoch, row["train"], brier, flush=True)
    best = min(records, key=lambda r: r["brier"])
    path = verified(output / f"epoch-{best['epoch']:04d}.pt", best["sha256"])
    model.load_state_dict(torch.load(path, map_location=dev, weights_only=True)["model"])
    with torch.inference_mode():
        p = model.eval()(val_x).flatten().sigmoid().cpu().numpy()
    cut = choose_cutoff(p, val_y, old)
    print(cut, flush=True)
    atomic_json(output / "selection.json", dict(identity=identity, best=best, cutoff=cut, scientific_acceptance=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "previous", "controls", "digest", "data_path", "output"):
        parser.add_argument(name, type=str if name == "digest" else Path)
    train(**vars(parser.parse_args()))
