"""WF-20261220. Fit all eight matched combinations on the same guarded station pairs."""
from argparse import ArgumentParser
import copy
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather import wind_factor_profiles, wind_factor_transport
from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.wind_factors import CODES, ENDS, Factors, choose, objective, profiles
from scripts.evaluate_qc_retraining import SURFACE_SHA
from scripts.prepare_qc_retraining import HOUR, START, STOP, pinned
from scripts.prepare_wind_extremes import months
from scripts.prepare_wind_reliability import device
from scripts.score_wind_extremes import verified
from scripts.score_wind_reliability import load_network
from scripts.stage_wind_factors import PLAN, plans, tag
from scripts.train_wind_reliability import LEADS, control_file, history, station_context
from scripts.train_wind_tail import inputs, normalise, targets


def context(run, previous, training, wt_context, stage, digest):
    plan, wt, wg, wr = plans()
    meta = pinned(stage/"manifest.json", digest)
    selected = pinned(training/"selection.json", wg["selection"])
    if (meta["plan"] != sha256(PLAN) or meta["targets_read"] is not False or
            selected["best"]["sha256"] != plan["checkpoint_sha256"]
            or selected["identity"]["norm"] != wt["normalization_sha256"]):
        raise ValueError("Wrong parents")
    net, norm = load_network(training, selected)
    ctx = read_arrays(verified(wt_context/"context.npz", plan["normalization_sha256"]))
    climate, limits = station_context(run, previous, wr)
    return selected, meta, (climate, limits, net, norm, ctx)


def features(data, t, stage, meta, args):
    climate, _, _, norm, ctx = args
    if not np.array_equal(data.latlon, norm["latlon"]):
        raise ValueError("Station geometry changed")
    raw, mask = history(data, t)
    x, offset, wg = inputs(raw, mask, t, *args)
    name = tag(t)+".json.gz"
    with gzip.open(verified(stage/name, meta["files"][name]), "rt") as stream:
        b = wind_factor_profiles.features(json.load(stream), data.latlon, t)
    c = wind_factor_transport.features(raw, mask, data.latlon, t, climate).astype(np.float16)
    if not np.isfinite(c).all() or not np.isfinite(offset).all():
        raise ValueError("Bad context")
    return raw, mask, normalise(x, ctx), b, c, offset, wg


def observations(data, t, raw, mask, climate, limits):
    y, m = targets(data, t, raw, mask, limits, climate)
    temp = data.values[(t-START)//HOUR+LEADS, :, 0]
    low, high = limits[months(t), :, 0], limits[months(t), :, 1]
    values = np.dstack([y, np.where(y[..., 1]>0, low-temp, 0.), np.where(y[..., 2]>0, temp-high, 0.)])
    if not np.isfinite(values).all() or not np.array_equal(values[..., :3]>0, values[..., 3:]>0):
        raise ValueError("Invalid event or severity")
    return values.astype(np.float32), m[..., :3]


def examples(part, data, stage, meta, args, controls, control, norm=None):
    rows = []
    for i, date in enumerate(meta["calendar"][part]):
        t = utc(date)
        raw, mask, x, b, c, offset, wg = features(data, t, stage, meta, args)
        if part == "validation":
            a = control_file(controls, control, t)
            if not np.array_equal(a["raw"], raw) or not np.array_equal(a["valid"], mask):
                raise ValueError("WG history changed")
            wg[-1] = a["old"][-1]
        y, m = observations(data, t, raw, mask, *args[:2])
        keep = m.any(-1)
        lead, station = np.nonzero(keep)
        rows.append((x[keep], b, station+i*len(b), c[keep], offset[keep], y[keep], m[keep], wg[keep], LEADS[lead]))
        if i%200 == 0:
            print(part, i, t, flush=True)
    x, b, index, c, offset, y, m, wg, lead = map(np.concatenate, zip(*rows))
    b, norm = profiles(b, norm)
    print(part, x.shape, m.sum(0), y[:, :3].sum(0), b[:, ENDS].mean(0), flush=True)
    return [torch.from_numpy(v) for v in (x, b, index, c, offset, y, m)], wg, lead, norm


def restore(folder, identity, code, best):
    path = verified(folder/code/f"{best['epoch']:02}.pt", best["sha256"])
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (identity["plan"] != sha256(PLAN) or state["identity"] != identity or
            state["code"] != code or state["epoch"] != best["epoch"]):
        raise ValueError("Wrong WF checkpoint")
    head = Factors(identity["width"], code)
    head.load_state_dict(state["model"])
    return head.eval()


def batch(tensors, idx, head):
    x, b, index, c, offset, _, _ = tensors
    return head(x[idx].float(), b[index[idx]], c[idx] if head.transport is not None else None, offset[idx])


@torch.no_grad()
def validate(head, val):
    p = torch.cat([batch(val, i, head)[0][:, 0].sigmoid() for i in torch.arange(len(val[0])).split(8192)])
    if not p.isfinite().all():
        raise ValueError("Invalid validation")
    return p.numpy()


def fit(output, code, identity, plan, train, validation, cutoff):
    folder = output/code
    folder.mkdir()
    dev = identity["device"]
    torch.manual_seed(plan["seed"])
    head = Factors(identity["width"], code).to(dev)
    shuffle = torch.Generator(device=dev).manual_seed(plan["seed"])
    opt = torch.optim.AdamW(head.parameters(), lr=.002)
    v, wg, lead, _ = validation
    wind = v[-1][:, 0].numpy()
    truth = v[-2][:, 0].numpy().astype(bool)
    scores = []
    n = len(train[0])
    for epoch in range(1, plan["epochs"]+1):
        total = torch.zeros((), device=dev)
        active = None
        for idx in torch.randperm(n, device=dev, generator=shuffle).split(plan["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = objective(batch(train, idx, head), train[-2][idx], train[-1][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
            flags = head.active()
            active = flags if active is None else active | flags
            total += loss.detach()*len(idx)
            opt.step()
        if not active.all() or not total.isfinite():
            raise ValueError("Training failure or inactive branch")
        p = validate(copy.deepcopy(head).cpu().eval(), v)
        brier = float(np.square(p[wind].astype(float)-truth[wind]).mean())
        path = folder/f"{epoch:02}.pt"
        with path.open("xb") as stream:
            torch.save(dict(epoch=epoch, identity=identity, code=code, model=head.state_dict(),
                            optimizer=opt.state_dict(), rng=torch.get_rng_state(), shuffle=shuffle.get_state(),
                            cuda=torch.cuda.get_rng_state() if dev=="cuda" else None), stream)
        record = dict(epoch=epoch, sha256=sha256(path), loss=float(total/n), brier=brier, active=active.tolist())
        scores.append(record)
        atomic_json(path.with_suffix(".json"), record)
        print(code, epoch, record["loss"], brier, flush=True)
    best = min(scores, key=lambda row: row["brier"])
    p = validate(restore(output, identity, code, best), v)
    rules = {}
    for h in LEADS:
        keep = wind & (lead==h)
        rules[str(h)] = choose(p[keep], truth[keep], wg[keep], .05 if h==72 else cutoff)
    return dict(best=best, rules=rules)


def train(run, previous, controls, training, data_path, wt_context, stage, digest, output):
    dev = device()
    torch.use_deterministic_algorithms(True)
    plan, _, wg, _ = plans()
    selected, meta, args = context(run, previous, training, wt_context, stage, digest)
    control = pinned(controls/"controls.json", wg["controls"])
    if (meta["calendar"]["validation"] != control["calendar"]["validation"]
            or list(map(utc, meta["calendar"]["train"])) != [START+h*HOUR for h in range(60, STOP-72-42, 12)]):
        raise ValueError("Wrong training calendar")
    pinned(data_path/"dataset.json", SURFACE_SHA)
    data = ObservationDataset(data_path)
    output.mkdir(exist_ok=False)
    common = data, stage, meta, args, controls, control
    tr, _, _, norm = examples("train", *common)
    v = examples("validation", *common, norm)
    counts = tr[-1].sum(0).tolist()
    if counts[0] != selected["identity"]["train"] or int(tr[-2][:, 0].sum()) != selected["identity"]["positives"]:
        raise ValueError("Wind support changed")
    np.savez(output/"profiles.npz", **norm)
    identity = dict(plan=sha256(PLAN), data=SURFACE_SHA, context=sha256(output/"profiles.npz"), stage=digest,
                    parent=wg["selection"], width=tr[0].shape[1], examples=len(tr[0]), counts=counts,
                    device=dev, torch=str(torch.__version__), cuda=torch.version.cuda,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    print(identity, flush=True)
    train = [a.to(dev) for a in tr]
    results = {}
    for code in CODES:
        results[code] = fit(output, code, identity, plan, train, v, selected["cutoff"]["threshold"])
        atomic_json(output/code/"selection.json", results[code])
    pinned(data_path/"dataset.json", SURFACE_SHA)
    verified(data_path/"hourly.npz", data.manifest["hourly_sha256"])
    atomic_json(output/"selection.json", dict(identity=identity, models=results, scientific_acceptance=False))
    print("selected", sha256(output/"selection.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "previous", "controls", "training", "data_path", "wt_context", "stage", "digest", "output"):
        parser.add_argument(key, type=str if key=="digest" else Path)
    train(**vars(parser.parse_args()))
