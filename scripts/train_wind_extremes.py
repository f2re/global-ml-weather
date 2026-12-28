"""Train independent readouts on cached, immutable development windows only."""
import argparse
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.station_extreme_heads import StationHeads
from global_weather.wind_readout import WindHead
from scripts.prepare_wind_extremes import PLAN, triggers
from scripts.prepare_qc_retraining import pinned

KINDS = ("wind", "local", "tail", "events")
CUTS = np.arange(1, 20) / 20.


def check(cache, digest):
    meta = pinned(cache / "manifest.json", digest)
    plan = read_json(PLAN)
    if meta["plan"] != sha256(PLAN) or meta["parent"]["commit"] != plan["git_sha"]:
        raise ValueError("Different plan or trajectory.")
    if set(meta["issues"]) != {"train", "validation"}:
        raise ValueError("Unexpected split.")
    for path, expected in meta["modules"].items():
        if sha256(Path(path)) != expected:
            raise ValueError("Changed feature module.")
    for name in ("reference", "station-train", "station-validation", "wind-train", "wind-validation"):
        file = name + ".npz"
        if sha256(cache / file) != meta["files"][file]:
            raise ValueError("Changed development artifacts.")


def read(cache, kind, split, device):
    prefix = "wind" if kind == "wind" else "station"
    with np.load(cache / f"{prefix}-{split}.npz", allow_pickle=False) as raw:
        result = {k: torch.as_tensor(raw[k], device=device) for k in raw.files}
    if kind == "wind":
        if not result["v"].any() or not (~result["v"]).any() or not (result["scale"] > 0).all():
            raise ValueError("Insufficient wind support.")
    elif not (result["event"] & result["support"]).any(0).all():
        raise ValueError("Missing event class.")
    return result


def create(kind, width):
    if kind == "wind":
        return WindHead(width)
    model = StationHeads(width)
    if kind != "events":
        model.events.requires_grad_(False)
    return model


def forward(model, kind, data, scales):
    if kind == "wind":
        delta = model(data["x"])
        return data["damped"] + (data["weights"] * delta).sum((1, 2)), None
    return model(data["x"], data["base"], scales)


def objective(kind, pred, logits, data, scales):
    if kind == "wind":
        err = ((pred - data["y"]) / data["scale"]).square()
        weight = 1 + 2 * (data["pressure"] < 5000.)
        return sum(((err * weight) * mask).sum() / (weight * mask).sum().clamp_min(1)
                   for mask in (data["v"], ~data["v"])) / 2
    err = ((pred[:, :4] - data["y"][:, :4]) / scales[:4]).square()
    weights = data["valid"][:, :4].float()
    if kind != "local":
        positive = data["event"] & data["support"]
        temp = positive[:, :2].any(1)
        wind = positive[:, 2]
        weights = weights * (1 + 3 * torch.stack((temp, temp, wind, wind), -1))
    loss = (weights * err).sum() / weights.sum().clamp_min(1)
    if kind == "events":
        bce = F.binary_cross_entropy_with_logits(logits, data["event"].float(), reduction="none")
        loss = loss + (bce * data["support"]).sum() / data["support"].sum().clamp_min(1)
    return loss


def event_cutoffs(p, truth, mask):
    selected = []
    for j in range(3):
        obs = truth[mask[:, j], j]
        if not obs.any() or obs.all():
            raise ValueError("Event validation needs positives and negatives.")
        forecast = p[mask[:, j], j, None] >= CUTS
        csi = (forecast & obs[:, None]).sum(0) / (forecast | obs[:, None]).sum(0)
        selected.append(float(CUTS[csi.argmax()]))
    return selected


@torch.inference_mode()
def validate(model, kind, data, scales, detail=False):
    model.eval()
    preds, logits = [], []
    for start in range(0, len(data["x"]), 16384):
        out, logit = forward(model, kind, {k: v[start:start+16384] for k, v in data.items()}, scales)
        preds.append(out)
        if logit is not None:
            logits.append(logit)
    pred = torch.cat(preds)
    logit = torch.cat(logits) if logits else None
    value = objective(kind, pred, logit, data, scales).item()
    if not math.isfinite(value) or not torch.isfinite(pred).all():
        raise FloatingPointError("Invalid validation.")
    metrics = dict(loss=value)
    if kind == "wind":
        for name, v in (("u", ~data["v"]), ("v", data["v"])):
            for band, m in (("all", v), ("above25", v & data["high"])):
                if not m.any():
                    metrics[name + "_" + band] = {"count": 0}
                    continue
                metrics[name + "_" + band] = dict(count=int(m.sum()), **{
                    k: float((x[m] - data["y"][m]).square().mean().sqrt())
                    for k, x in (("direct", data["direct"]), ("damped", data["damped"]), ("head", pred))})
    elif detail:
        mask = data["support"].cpu().numpy()
        truth = data["event"].cpu().numpy()
        metrics["rmse"] = [float((pred[:, j] - data["y"][:, j])[data["valid"][:, j]].square().mean().sqrt())
                           for j in range(4)]
        if kind == "events":
            prob = logit.sigmoid().cpu().numpy()
            metrics["cutoffs"] = event_cutoffs(prob, truth, mask)
            metrics["brier"] = [float(np.mean((prob[mask[:, j], j] - truth[mask[:, j], j]) ** 2)) for j in range(3)]
        for name, field in (("base", data["base"]), ("point", pred)):
            alarm = triggers(field.cpu().numpy(), data["limits"].cpu().numpy())
            metrics[name] = contingency(truth, alarm, mask)
        if kind == "events":
            metrics["warnings"] = contingency(truth, prob >= metrics["cutoffs"], mask)
    return metrics


def contingency(truth, prediction, mask):
    return [np.bincount(2*truth[m, j].astype(int) + prediction[m, j], minlength=4).tolist()
            for j, m in enumerate(mask.T)]


def step(model, opt, kind, sample, scales):
    opt.zero_grad(set_to_none=True)
    pred, logit = forward(model, kind, sample, scales)
    loss = objective(kind, pred, logit, sample, scales)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def run(cache, output, digest, kind, plan, device, identity):
    torch.manual_seed(plan["seed"])
    train = read(cache, kind, "train", device)
    valid = read(cache, kind, "validation", device)
    with np.load(cache / "reference.npz") as ref:
        scales = torch.as_tensor(ref["scales"], device=device)
    width = train["x"].shape[-1]
    model = create(kind, width).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=plan["learning_rate"])
    folder = output / kind
    folder.mkdir()
    n = len(train["x"])
    best, history = None, []
    started = time.monotonic()
    for epoch in range(1, plan["epochs"] + 1):
        model.train()
        total = torch.zeros((), device=device)
        params = {k: v for k, v in model.named_parameters() if v.requires_grad}
        active = torch.zeros(len(params), device=device, dtype=torch.bool)
        for idx in torch.randperm(n, device=device).split(plan["batch"]):
            batch = {k: x.index_select(0, idx) for k, x in train.items() if k != "limits"}
            total += step(model, opt, kind, batch, scales) * len(idx)
            active |= torch.stack([p.grad.abs().sum() > 0 for p in params.values()])
        if not torch.isfinite(total) or not active.all():
            raise FloatingPointError(f"Missing gradient or nonfinite loss: {list(params)}, {active}")
        scores = validate(model, kind, valid, scales)
        path = folder / f"epoch-{epoch:04d}.pt"
        with path.open("xb") as stream:
            torch.save(dict(epoch=epoch, model=model.state_dict(), optimizer=opt.state_dict(),
                            rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                            identity=identity, kind=kind, width=width, cache=digest), stream)
        row = dict(epoch=epoch, train=float(total / n), validation=scores, sha256=sha256(path),
                   gradients=True, seconds=time.monotonic() - started)
        history.append(row)
        if best is None or scores["loss"] < best["validation"]["loss"]:
            best = row
        atomic_json(path.with_suffix(".json"), row)
        if epoch in (1, 10) or epoch % 50 == 0:
            print(kind, epoch, round(row["train"], 6), round(scores["loss"], 6), best["epoch"],
                  round(row["seconds"], 1), flush=True)
    for ref in (best, history[-1]):
        path = folder / f"epoch-{ref['epoch']:04d}.pt"
        if sha256(path) != ref["sha256"]:
            raise ValueError("Weight changed.")
        state = torch.load(path, weights_only=True, map_location=device)
        model.load_state_dict(state["model"])
        ref["detail"] = validate(model, kind, valid, scales, detail=True)
    return dict(best=best, final=history[-1], width=width, parameters=sum(p.numel() for p in params.values()))


def train(cache, output, digest):
    check(cache, digest)
    plan = read_json(PLAN)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if torch.cuda.mem_get_info()[0] < 7 * 1024**3:
            raise ValueError("Insufficient GPU memory.")
        torch.cuda.set_per_process_memory_fraction(6 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    identity = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    torch=str(torch.__version__), cuda=torch.version.cuda, device=device, plan=sha256(PLAN),
                    hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu", cache=digest)
    output.mkdir(exist_ok=False)
    results = {}
    for kind in KINDS:
        results[kind] = run(cache, output, digest, kind, plan, device, identity)
        atomic_json(output / (kind + ".json"), results[kind])
    check(cache, digest)
    atomic_json(output / "selection.json", dict(results=results, identity=identity, scientific_acceptance=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("digest")
    train(**vars(parser.parse_args()))
