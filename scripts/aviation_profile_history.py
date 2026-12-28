"""AV20U. Fit a local increment decoder, then issue and verify separately."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn

from global_weather.pipeline.io import atomic_json, digest, local_path, read_arrays, read_json, sha256, write_arrays
from global_weather.profile_graphcast_normalization import _reference
from global_weather.vertical import PROFILE_UNITS, PROFILE_VARIABLES
from scripts.aviation_archive import checked
from scripts.aviation_profile_history_prepare import AXIS, PLAN
from scripts.prepare_wind_reliability import device


LEADS = np.array([12, 24, 48, 72])
CHANNELS = PROFILE_VARIABLES[:5]


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def inputs(x, mean, scale):
    """Use only admitted source scalars, their ages, geometry and issue calendar."""
    raw = x["x"]
    mask = np.isfinite(raw)
    age = (11*3600 - x["offset"]) / 43200
    if (mask.any(-1) & ((age < 2/12) | (age >= 1))).any():
        raise ValueError("Future, unavailable or expired history")
    lat, lon = np.deg2rad(x["coord"].T)
    days = (x["time"]+11*3600)/86400
    season = 2*np.pi*days/365.2425
    phase = 2*np.pi*days + lon
    context = np.column_stack([np.sin(lat), np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon),
                               np.sin(season), np.cos(season), np.sin(phase), np.cos(phase)])
    normalized = np.where(mask, (raw-mean)/scale, 0)
    return np.column_stack([normalized.reshape(len(raw), -1), mask.reshape(len(raw), -1),
                            np.where(mask.any(-1), age, 0), context]).astype(np.float32)


def align(x, target):
    """Match exact station, nominal cycle and pressure. Do not interpolate targets."""
    times = target["time"]
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Missing or duplicate target cycles")
    expected = x["time"][:, None] + 3600*LEADS
    idx = np.searchsorted(times, expected).clip(max=len(times)-1)
    same = (times[idx] == expected) & (target["coord"][idx] == x["coord"][:, None]).all(-1)
    offset = 3600 + target["offset"][idx]
    usable = same[..., None] & (np.abs(offset) <= 7200) & (AXIS <= target["ps"][idx, None])
    y = np.where(usable[..., None] & np.isfinite(x["x"][:, None]), target["y"][idx], np.nan)
    return y, offset


def month(time):
    return (time[:, None]+LEADS*3600).astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12


def climate_mean(time, y):
    """Station, month and exact level. A target used at several leads counts once."""
    dates = (time[:, None]+LEADS*3600).ravel()
    unique, inv = np.unique(dates, return_inverse=True)
    values = np.full((len(unique), 37, 5), np.nan, np.float32)
    np.fmax.at(values, inv, y.reshape(-1, 37, 5))
    months = unique.astype("datetime64[s]").astype("datetime64[M]").astype(int) % 12
    normal = np.full((12, 37, 5), np.nan, np.float32)
    for i in range(12):
        part = values[months == i]
        count = np.isfinite(part).sum(0)
        np.divide(np.nansum(part, axis=0, dtype=float), count, out=normal[i], where=count > 0)
    return normal


def artifact(root, ref):
    return read_arrays(checked(local_path(root, ref["path"]), ref["sha256"]))


def sources(root, manifest, split):
    for i, station in enumerate(manifest["stations"]):
        files = station["files"].get(split)
        if files and files["inputs"]["rows"]:
            yield i, artifact(root, files["inputs"]), files["targets"]


def examples(root, manifest, split, mean, scale, climate, first=2005):
    if split not in ("train", "validation"):
        raise ValueError("Training route forbids test")
    data, book = [], {}
    for i, x, labels in sources(root, manifest, split):
        y, _ = align(x, artifact(root, labels))
        if first == 2023 and split == "train":
            guard = np.datetime64("2023-01-01T00:00:00","s").astype(int) + 43*3600
            y[x["time"] < guard] = np.nan
        keep = np.isfinite(y).any((1, 2, 3))
        if not keep.any():
            continue
        if split == "train":
            climate[i] = climate_mean(x["time"], y)
        years = (x["time"]+11*3600).astype("datetime64[s]").astype("datetime64[Y]").astype(int)+1970
        for year in np.unique(years[keep]):
            row = book.setdefault(str(year), dict(stations=0, issues=0, scalars=0))
            select = years == year
            row["stations"] += 1
            row["issues"] += int((select & keep).sum())
            row["scalars"] += int(np.isfinite(y[select]).sum())
        delta = (y[keep]-x["x"][keep, None])/scale
        data.append((inputs(x, mean, scale)[keep], delta.astype(np.float32)))
    expected = range(first, 2025) if split == "train" else [2025]
    if set(book) != set(map(str, expected)):
        raise ValueError(f"Wrong paired {split} years: {book}")
    print(split, book, flush=True)
    return tuple(torch.from_numpy(np.concatenate(a)) for a in zip(*data)), book


class Changes(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(37*11+7, 256), nn.GELU(), nn.Linear(256, 256),
                                 nn.GELU(), nn.Linear(256, 4*37*5))
        self.register_buffer("zero_q", torch.as_tensor(-mean[:, 1]/scale[:, 1], dtype=torch.float32))

    def forward(self, x):
        delta = self.net(x).reshape(-1, 4, 37, 5)
        # Lower bound on q in physical space. No clipping of measured values.
        initial_q = x[:, :185].reshape(-1, 37, 5)[:, None, :, 1]
        q = torch.maximum(delta[..., 1], self.zero_q - initial_q)
        return torch.cat((delta[..., :1], q[..., None], delta[..., 2:]), -1)


def summed_error(pred, y):
    valid = torch.isfinite(y)
    return torch.where(valid, pred-y.nan_to_num(), 0.).square().sum(), valid.sum()


@torch.no_grad()
def validation(net, data, support, dev, batch):
    x, y = data
    total = count = baseline = 0
    for a, b in zip(x.split(batch), y.split(batch), strict=True):
        b = torch.where(support, b.to(dev), torch.nan)
        loss, n = summed_error(net(a.to(dev)), b)
        total, count = total+loss.item(), count+n.item()
        baseline += b.nan_to_num().square().sum().item()
    if not count or not np.isfinite(total):
        raise ValueError("No valid validation score")
    return dict(n=count, mse=total/count, persistence_mse=baseline/count)


def train(root, manifest, plan, identity, mean, scale, dev, output):
    torch.manual_seed(plan["seed"])
    climate = np.full((len(manifest["stations"]), 12, 37, 5), np.nan, np.float32)
    (x, y), train_book = examples(root, manifest, "train", mean, scale, climate, identity["first"])
    val, val_book = examples(root, manifest, "validation", mean, scale, None)
    support = torch.isfinite(y).any(0).to(dev)
    if not support.any(1).all():
        raise ValueError("Missing train variable at a requested lead")
    write_arrays(output/"references.npz", climate=climate, support=support.cpu().numpy())
    identity["references"] = sha256(output/"references.npz")
    model = Changes(mean, scale).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history = []
    budget = identity["budget"] or len(x)
    if budget < len(x):
        raise ValueError("Budget below epoch size")
    for epoch in range(1, plan["epochs"]+1):
        model.train()
        active = torch.zeros_like(support)
        total = count = 0
        order = torch.cat([torch.randperm(len(x)) for _ in range((budget+len(x)-1)//len(x))])[:budget]
        for idx in order.split(plan["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss, n = summed_error(model(x[idx].to(dev)), y[idx].to(dev))
            (loss/n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            active |= model.net[-1].weight.grad.abs().sum(1).reshape_as(active) > 0
            optimizer.step()
            total, count = total+loss.item(), count+n.item()
        if not np.isfinite(total) or not (active & support).any(1).all():
            raise ValueError("Invalid gradients or loss")
        scores = validation(model.eval(), val, support, dev, plan["batch"])
        path = output/f"epoch-{epoch:02d}.pt"
        torch.save(dict(identity=identity, epoch=epoch, model=model.state_dict(),
                        optimizer=optimizer.state_dict(), rng=torch.get_rng_state()), path)
        rec = dict(epoch=epoch, train=total/count, **scores, sha256=sha256(path))
        history.append(rec)
        print(rec, flush=True)
    chosen = min(history, key=lambda row: row["mse"])
    atomic_json(output/"selection.json", dict(identity=identity, history=history, best=chosen,
                train=train_book, validation=val_book, test_used=False, scientific_acceptance=False))
    print("selected", sha256(output/"selection.json"), flush=True)


@torch.no_grad()
def issue(root, manifest, selection, mean, scale, dev, training, output):
    best = selection["best"]
    path = checked(training/f"epoch-{best['epoch']:02d}.pt", best["sha256"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != selection["identity"] or state["epoch"] != best["epoch"]:
        raise ValueError("Wrong selected weights")
    net = Changes(mean, scale)
    net.load_state_dict(state["model"])
    net.to(dev).eval()
    refs = read_arrays(checked(training/"references.npz", state["identity"]["references"]))
    files = {}
    for i, x, _ in sources(root, manifest, "test"):
        features = torch.from_numpy(inputs(x, mean, scale))
        delta = np.concatenate([net(a.to(dev)).cpu().numpy() for a in features.split(4096)])
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite output")
        pred = np.where(refs["support"], x["x"][:, None]+scale*delta, np.nan)
        pred[..., 1] = np.maximum(pred[..., 1], 0.)
        path = output/f"issue-{i:03d}.npz"
        write_arrays(path, pred=pred, time=x["time"]+11*3600, coord=x["coord"], leads=LEADS)
        files[str(i)] = dict(path=path.name, sha256=sha256(path), station=manifest["stations"][i]["station"])
    atomic_json(output/"issued.json", dict(files=files, selection=sha256(training/"selection.json"),
                units=list(PROFILE_UNITS[:5]), variables=list(CHANNELS), pressure_pa=AXIS.tolist(),
                test_targets_read=False, scientific_acceptance=False))
    print("issued", sha256(output/"issued.json"), flush=True)
    return files, refs


def scores(truth, pred, base, climate, seconds):
    valid = np.isfinite(truth) & np.isfinite(pred) & np.isfinite(base)
    if not valid.any():
        return {"n": 0}

    def rmse(v, use):
        return float(np.sqrt(np.mean((truth[use].astype(float)-v[use])**2)))

    result = dict(n=int(valid.sum()), rmse=rmse(pred, valid), persistence=rmse(base, valid),
                  offset_minutes=float(seconds[valid].mean()/60))
    common = valid & np.isfinite(climate)
    if common.any():
        result["climate"] = dict(n=int(common.sum()), rmse=rmse(pred, common),
                                 reference=rmse(climate, common))
    return result


def evaluate(root, manifest, files, refs, output, best):
    blocks = []
    for i, x, labels in sources(root, manifest, "test"):
        saved = artifact(output, files[str(i)])
        if not np.array_equal(saved["time"], x["time"]+11*3600):
            raise ValueError("Different issued times")
        y, offset = align(x, artifact(root, labels))
        blocks.append((y, saved["pred"], np.broadcast_to(x["x"][:, None], y.shape),
                       refs["climate"][i, month(x["time"])], offset))
    truth, pred, base, normal, offsets = map(np.concatenate, zip(*blocks))
    result = {}
    passed = best["mse"] < best["persistence_mse"]
    for h, lead in enumerate(LEADS):
        result[str(lead)] = stats = {}
        for j, name in enumerate(CHANNELS):
            args = [x[:, h, :, j] for x in (truth, pred, base, normal)] + [offsets[:, h]]
            full = scores(*args)
            if not full["n"]:
                raise ValueError("No test support")
            passed &= full["rmse"] <= full["persistence"]
            stats[name] = dict(**full, units=PROFILE_UNITS[j],
                               by_pressure_pa={str(p): scores(*(a[:, k] for a in args)) for k, p in enumerate(AXIS)})
            print(lead, name, full, flush=True)
    atomic_json(output/"summary.json", dict(leads=result, stations=len(blocks), issued_sha256=sha256(output/"issued.json"),
                retrospective=True, criteria_passed=passed, scientific_acceptance=False))
    print("complete", sha256(output/"summary.json"))


def main(action, root, prepared_sha, output, training=None, selection_sha=None, recent=None):
    plan = read_json(PLAN)
    manifest = read_json(checked(root/"manifest.json", prepared_sha))
    norm = _reference()
    if (manifest["plan"] != sha256(PLAN) or manifest["annual"] != plan["data_manifest_sha256"]
            or plan["leads"] != LEADS.tolist() or digest(norm) != digest(manifest["graphcast"])):
        raise ValueError("Changed plan, norms or archive")
    mean, scale = (np.array(norm[k], np.float32) for k in ("mean", "std"))
    dev = device()
    matched = read_json(recent) if recent else None
    if matched and (matched["identity"]["first"] != 2005 or matched["identity"]["prepared"] != prepared_sha
                    or matched["identity"]["commit"] != revision() or matched["test_used"]):
        raise ValueError("Bad matched comparison")
    identity = dict(commit=revision(), plan=sha256(PLAN), prepared=prepared_sha,
                    first=2023 if recent else 2005, control=sha256(recent) if recent else None,
                    budget=sum(r["issues"] for r in matched["train"].values()) if matched else None,
                    device=dev, torch=str(torch.__version__), seed=plan["seed"])
    output.mkdir(exist_ok=False)
    if action == "fit":
        train(root, manifest, plan, identity, mean, scale, dev, output)
    elif action == "test" and training and selection_sha:
        selected = read_json(checked(training/"selection.json", selection_sha))
        if selected["test_used"] or any(selected["identity"][k] != v for k, v in identity.items()):
            raise ValueError("Wrong training identity")
        files, refs = issue(root, manifest, selected, mean, scale, dev, training, output)
        evaluate(root, manifest, files, refs, output, selected["best"])
    else:
        raise ValueError("Provide a pinned training selection for test")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fit", "test"))
    cli.add_argument("root", type=Path)
    cli.add_argument("prepared_sha")
    cli.add_argument("output", type=Path)
    cli.add_argument("--training", type=Path)
    cli.add_argument("--selection-sha")
    cli.add_argument("--recent", type=Path, help="Match steps to this 20-year training receipt using 2023-24")
    main(**vars(cli.parse_args()))
