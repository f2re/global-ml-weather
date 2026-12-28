"""Fine-tune station probabilities through a new residual head on frozen WR."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.station_tail import TailHead, choose, extra, hourly_context, objective, regional_weights
from scripts.evaluate_qc_retraining import SURFACE_SHA
from scripts.prepare_qc_retraining import HOUR, START, STOP, pinned
from scripts.prepare_wind_extremes import months, triggers, valid_events
from scripts.prepare_wind_reliability import device
from scripts.prepare_wind_tail import PLAN, parents
from scripts.score_wind_extremes import verified
from scripts.score_wind_reliability import load_network
from scripts.train_wind_reliability import LEADS, control_file, history, labels, predictors, speed, station_context


def inputs(raw, mask, issue, climate, limits, parent, norm, ctx):
    x = predictors(raw, mask, norm["latlon"], climate, limits, norm["prior"], issue)
    z = (x - norm["center"])/norm["scale"]
    with torch.no_grad():
        offset = parent(torch.from_numpy(z)).squeeze(-1)
        wg = offset.sigmoid().numpy()
    add = extra(raw, mask, issue, climate, limits, ctx["hourly"], ctx["weights"])
    return np.concatenate([z, add], -1), offset.numpy(), wg


def targets(data, issue, raw, mask, limits, climate):
    idx = (issue-START)//HOUR + LEADS
    values, valid = data.values[idx], data.mask[idx]
    cuts = limits[months(issue)]
    keep = valid_events(valid) & np.isfinite(cuts)
    events = triggers(values, cuts)
    wind, truth, _ = labels(data, issue, raw, mask, limits, climate)
    if not np.array_equal(events[..., 2][wind], truth[wind]):
        raise ValueError("Wind threshold mismatch")
    temp = keep[..., 0] & keep[..., 1] & mask[..., 0].any(0)
    excess = np.maximum(speed(values)-cuts[..., 2], 0)
    y = np.stack([truth, events[..., 0], events[..., 1], excess], -1)
    m = np.stack([wind, temp, temp, wind], -1)
    return np.where(m, y, 0.).astype(np.float32), m


def examples(data, climate, limits, parent, norm, ctx, controls=None, meta=None):
    train = controls is None
    dates = ([START+h*HOUR for h in range(60, STOP-72-42, 12)] if train
             else list(map(utc, meta["calendar"]["validation"])))
    rows = []
    for t in dates:
        raw, mask = history(data, t)
        x, offset, wg = inputs(raw, mask, t, climate, limits, parent, norm, ctx)
        if not train:
            a = control_file(controls, meta, t)
            if not np.array_equal(a["raw"], raw) or not np.array_equal(a["valid"], mask):
                raise ValueError("Validation history mismatch")
            wg[-1] = a["old"][-1]
        y, m = targets(data, t, raw, mask, limits, climate)
        keep = m.any(-1)
        rows.append((x[keep], offset[keep], y[keep], m[keep], wg[keep],
                     np.broadcast_to(LEADS[:, None], keep.shape)[keep]))
    result = tuple(np.concatenate(a) for a in zip(*rows))
    print("train" if train else "validation", len(dates), dates[0], dates[-1], result[0].shape,
          result[3].sum(0), result[2].sum(0), flush=True)
    return result


def normalise(x, ctx):
    z = np.arcsinh((x-ctx["center"])/ctx["scale"])
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite inputs")
    return z.astype(np.float16)


def restore(folder, selection):
    identity = selection["identity"]
    if identity["plan"] != sha256(PLAN):
        raise ValueError("Wrong WT plan")
    ctx = read_arrays(verified(folder/"context.npz", identity["context"]))
    best = selection["best"]
    file = verified(folder/f"epoch-{best['epoch']:04d}.pt", best["sha256"])
    state = torch.load(file, weights_only=True, map_location="cpu")
    if state["identity"] != identity or state["epoch"] != best["epoch"]:
        raise ValueError("Wrong WT checkpoint")
    head = TailHead(identity["width"])
    head.load_state_dict(state["model"])
    return head.eval(), ctx


def train(run, previous, controls, training, data_path, output):
    plan, wg, wr = parents()
    dev = device()
    torch.manual_seed(plan["seed"])
    torch.use_deterministic_algorithms(True)
    meta = pinned(controls/"controls.json", wg["controls"])
    selected = pinned(training/"selection.json", wg["selection"])
    if (selected["best"]["sha256"] != plan["checkpoint_sha256"] or meta["plan"] != wg["parent_plan"]
            or selected["identity"]["norm"] != plan["normalization_sha256"]):
        raise ValueError("Different controls or weights")
    parent, norm = load_network(training, selected)
    pinned(data_path/"dataset.json", SURFACE_SHA)
    data = ObservationDataset(data_path)
    if not np.array_equal(norm["latlon"], data.latlon):
        raise ValueError("Wrong station axis")
    output.mkdir(exist_ok=False)
    climate, limits = station_context(run, previous, wr)
    ctx = dict(hourly=hourly_context(data, START, STOP, limits), weights=regional_weights(data.latlon))
    args = data, climate, limits, parent, norm, ctx
    vx, vo, vy, vm, base, lead = examples(*args, controls, meta)
    x, offset, y, m, _, _ = examples(*args)
    if m[:, 0].sum() != selected["identity"]["train"] or int(y[:, 0].sum()) != selected["identity"]["positives"]:
        raise ValueError("Changed wind targets")
    ctx.update(center=x.mean(0, dtype=np.float64).astype(np.float32),
               scale=np.maximum(x.std(0, dtype=np.float64), .01).astype(np.float32))
    np.savez(output/"context.npz", **ctx)
    identity = dict(plan=sha256(PLAN), data=SURFACE_SHA, context=sha256(output/"context.npz"),
                    parent=wg["selection"], width=x.shape[1], examples=len(x), counts=m.sum(0).tolist(),
                    device=dev, torch=str(torch.__version__), cuda=torch.version.cuda,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    print(identity, flush=True)
    x = torch.from_numpy(normalise(x, ctx)).to(dev)
    offset, y, m = [torch.from_numpy(a).to(dev) for a in (offset, y, m)]
    v = torch.from_numpy(normalise(vx, ctx)).float()
    head = TailHead(identity["width"]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=.002)
    scores = []
    for epoch in range(1, plan["epochs"]+1):
        head.train()
        total = torch.zeros((), device=dev)
        active = torch.zeros(4, dtype=torch.bool, device=dev)
        for idx in torch.randperm(len(x), device=dev).split(plan["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = objective(head(x[idx].float(), offset[idx]), y[idx], m[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
            active |= head.layers[-1].weight.grad.abs().sum(1) > 0
            total += loss.detach()*len(idx)
            opt.step()
        if not active.all() or not total.isfinite():
            raise ValueError("Inactive output or training failure")
        with torch.no_grad():
            p = head.eval()(v.to(dev), torch.from_numpy(vo).to(dev))[:, 0].sigmoid().cpu().numpy()
        wind = vm[:, 0]
        brier = float(np.square(p[wind].astype(float)-vy[wind, 0]).mean())
        if not np.isfinite(brier):
            raise ValueError("Invalid Brier score")
        path = output/f"epoch-{epoch:04d}.pt"
        with path.open("xb") as f:
            torch.save(dict(epoch=epoch, identity=identity, model=head.state_dict(), optimizer=opt.state_dict(),
                            rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if dev=="cuda" else None), f)
        record = dict(epoch=epoch, sha256=sha256(path), train=float(total/len(x)), brier=brier,
                      active=active.tolist())
        scores.append(record)
        atomic_json(path.with_suffix(".json"), record)
        print(epoch, record, flush=True)
    result = dict(identity=identity, best=min(scores, key=lambda a: a["brier"]), scientific_acceptance=False)
    head, _ = restore(output, result)
    with torch.no_grad():
        p = head(v, torch.from_numpy(vo))[:, 0].sigmoid().numpy()
    result["rules"] = {}
    for h in LEADS:
        keep = wind & (lead == h)
        result["rules"][str(h)] = choose(p[keep], vy[keep, 0].astype(bool), base[keep],
                                         .05 if h == 72 else selected["cutoff"]["threshold"])
    pinned(data_path/"dataset.json", SURFACE_SHA)
    verified(data_path/"hourly.npz", data.manifest["hourly_sha256"])
    atomic_json(output/"selection.json", result)
    print("selected", result["best"], sha256(output/"selection.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "previous", "controls", "training", "data_path", "output"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
