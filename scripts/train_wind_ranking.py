"""WP. Train an identical pointwise control and a matched near-boundary ranking model."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import subprocess
import shutil

import numpy as np
import torch

from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.wind_factors import Factors, objective
from global_weather.wind_ranking import checked_step, pair_loss, preference, sample, strata, validation_rules
from scripts.evaluate_qc_retraining import SURFACE_SHA
from scripts.prepare_qc_retraining import START, STOP, HOUR, pinned
from scripts.prepare_wind_reliability import device
from scripts.score_wind_extremes import verified
from scripts.stage_wind_factors import PLAN as WF, plans
from scripts.train_wind_factors import context, examples, batch, validate

PLAN = Path("experiments/measured-profile-scale/wind-ranking.json")
HITS = PLAN.with_name("wind-ranking-hits.json")


def plan_for_run():
    plan = read_json(PLAN)
    wf = pinned(WF, plan["config_sha256"])
    if any(plan[k] != wf[k] for k in ("normalization_sha256", "checkpoint_sha256", "data_manifest_sha256")):
        raise ValueError("Different inputs")
    return plan


def load_head(folder, identity, kind, best):
    path = verified(folder/kind/f"{best['epoch']:02}.pt", best["sha256"])
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (identity["plan"]!=sha256(PLAN) or state["identity"]!=identity or state["kind"]!=kind
            or state["epoch"]!=best["epoch"]):
        raise ValueError("Wrong ranking checkpoint")
    model = Factors(identity["width"], "111")
    model.load_state_dict(state["model"])
    return model.eval()


def fit(output, kind, plan, identity, train, val, groups, cutoff):
    folder = output/kind
    folder.mkdir()
    dev, seed = identity["device"], plan["seed"]
    torch.manual_seed(seed)
    model = Factors(identity["width"], "111").to(dev)
    shuffle = torch.Generator(device=dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    n = len(train[0])
    v, wg, lead, _ = val
    wind = v[-1][:, 0].numpy()
    truth = v[-2][:, 0].numpy()[wind].astype(bool)
    history = []
    for epoch in range(1, plan["epochs"]+1):
        batches = torch.randperm(n, device=dev, generator=shuffle).split(plan["batch"])
        pairs = None
        if kind=="rank":
            pairs = torch.from_numpy(sample(groups, rng, len(batches), only_hits="hits_plan" in identity)).to(dev)
        total = torch.zeros(2, device=dev)
        active = None
        for step, idx in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            point = objective(batch(train, idx, model), train[-2][idx], train[-1][idx])
            ranking = point.new_zeros(())
            if pairs is not None:
                logits = batch(train, pairs[step].flatten(), model)[0][:, 0]
                ranking = pair_loss(logits.reshape(2, -1))
            flags = checked_step(model, point+.035*ranking)
            active = flags if active is None else active | flags
            total += torch.stack((point.detach()*len(idx), ranking.detach()))
            opt.step()
        if not total.isfinite().all() or not active.all():
            raise ValueError("Invalid losses or inactive gradients")
        p = validate(deepcopy(model).cpu().eval(), v)[wind]
        rules, metrics = validation_rules(p, truth, wg[wind], lead[wind], cutoff)
        path = folder/f"{epoch:02}.pt"
        with path.open("xb") as stream:
            torch.save(dict(identity=identity, kind=kind, epoch=epoch, model=model.state_dict(),
                            optimizer=opt.state_dict(), rng=torch.get_rng_state(), shuffle=shuffle.get_state(),
                            pair_state=rng.bit_generator.state, cuda=torch.cuda.get_rng_state() if dev=="cuda" else None),
                       stream)
        row = dict(epoch=epoch, sha256=sha256(path), point=float(total[0]/n), pair=float(total[1]/len(batches)),
                   pairs=0 if pairs is None else pairs.numel()//2, active=active.tolist(), **metrics)
        atomic_json(path.with_suffix(".json"), row)
        print(kind, epoch, row["pair"], metrics, flush=True)
        history.append(row)
    best = max(history, key=preference)
    p = validate(load_head(output, identity, kind, best), v)[wind]
    rules, metrics = validation_rules(p, truth, wg[wind], lead[wind], cutoff)
    if any(best[k]!=value for k, value in metrics.items()):
        raise ValueError("Checkpoint replay mismatch")
    return dict(best=best, rules=rules)


def train(run, previous, controls, training, data_path, wt_context, stage, output, reuse_point=None):
    plan = plan_for_run()
    if reuse_point is not None:
        other = read_json(HITS)
        pinned(PLAN, other["parent_plan"])
        for key in ("stage","config_sha256","epochs","batch","seed","issued"):
            if other[key]!=plan[key]:
                raise ValueError("Incompatible secondary experiment")
        plan = other
    _, _, wg, _ = plans()
    dev = device()
    torch.use_deterministic_algorithms(True)
    parent, meta, args = context(run, previous, training, wt_context, stage, plan["stage"])
    control = pinned(controls/"controls.json", wg["controls"])
    dates = list(map(utc, meta["calendar"]["train"]))
    if (dates != [START+h*HOUR for h in range(60, STOP-114, 12)]
            or meta["calendar"]["validation"] != control["calendar"]["validation"]):
        raise ValueError("Wrong calendar")
    pinned(data_path/"dataset.json", SURFACE_SHA)
    data = ObservationDataset(data_path)
    output.mkdir(exist_ok=False)
    common = data, stage, meta, args, controls, control
    tr, _, lead, norm = examples("train", *common)
    v = examples("validation", *common, norm)
    valid = tr[-1][:, 0].numpy()
    y = tr[-2][:, 0].numpy().astype(bool)
    if valid.sum()!=parent["identity"]["train"] or y[valid].sum()!=parent["identity"]["positives"]:
        raise ValueError("Wrong support")
    years = np.array([d.year for d in dates])[tr[2].numpy()//len(data.latlon)]
    groups, counts = strata(tr[4].numpy(), y, valid, lead, years)
    np.savez(output/"profiles.npz", **norm)
    atomic_json(output/"strata.json", counts)
    identity = dict(plan=sha256(PLAN), data=SURFACE_SHA, context=sha256(output/"profiles.npz"),
                    parent=wg["selection"], width=tr[0].shape[1], strata=sha256(output/"strata.json"),
                    examples=len(tr[0]), valid=int(valid.sum()), events=int(y[valid].sum()),
                    device=dev, torch=str(torch.__version__), cuda=torch.version.cuda,
                    commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    if reuse_point is not None:
        identity["hits_plan"] = sha256(HITS)
    print(identity, flush=True)
    tensors = [a.to(dev) for a in tr]
    results = {}
    for kind in ("point", "rank"):
        if kind=="point" and reuse_point is not None:
            old = pinned(reuse_point/"selection.json", plan["base_selection"])
            if any(identity[k]!=value for k,value in old["identity"].items() if k!="commit"):
                raise ValueError("Inconsistent control data or environment")
            best = old["models"]["point"]["best"]
            load_head(reuse_point,old["identity"],"point",best)
            (output/kind).mkdir()
            name = f"{best['epoch']:02}.pt"
            shutil.copyfile(verified(reuse_point/kind/name,best["sha256"]),output/kind/name)
            results[kind] = dict(**old["models"]["point"], source=old["identity"])
        else:
            results[kind] = fit(output, kind, plan, identity, tensors, v, groups, parent["cutoff"]["threshold"])
        atomic_json(output/kind/"selection.json", results[kind])
    verified(data_path/"hourly.npz", data.manifest["hourly_sha256"])
    atomic_json(output/"selection.json", dict(identity=identity, models=results, scientific_acceptance=False))
    print("selected", sha256(output/"selection.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-point", type=Path)
    for key in ("run", "previous", "controls", "training", "data_path", "wt_context", "stage", "output"):
        parser.add_argument(key, type=Path)
    train(**vars(parser.parse_args()))
