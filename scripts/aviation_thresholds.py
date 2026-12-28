"""AV20-T post hoc research decision thresholds. Never overwrite the frozen issue."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.aviation_forecast import LEADS
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.train_aviation import Inputs, forecast, observations

PLAN = Path("experiments/measured-profile-scale/aviation-thresholds.json")
WINDOWS = {"near": LEADS <= 6, "later": LEADS > 6}


def cutoff(p, y):
    if (not len(p) or not np.isfinite(p).all() or not 0 < y.sum() < len(y)
            or not np.isin(y,[0,1]).all()):
        raise ValueError("Need two observed classes")
    index = np.argsort(-p,kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(p[index])!=0, True])
    hits = y[index].astype(np.int64).cumsum()[ends]
    csi = hits/(len(y[y==1])+ends+1-hits)
    return float(p[index[ends[np.argmax(csi)]]])


def counts(p, y, threshold):
    pred = p >= threshold
    obs = y==1
    tp,fp,fn = (int(x.sum()) for x in (pred & obs,pred & ~obs,~pred & obs))
    return dict(n=len(y),tp=tp,fp=fp,fn=fn,far=fp/(tp+fp) if tp+fp else None,
                pod=tp/(tp+fn) if tp+fn else None,csi=tp/(tp+fp+fn) if tp+fp+fn else None)


def run(root, fit, evaluation, out):
    torch.set_num_threads(4)
    plan = read_json(PLAN)
    sel = pinned(fit/"selection.json",plan["selection"])
    variant = sel["selected"]
    row = sel["models"][variant]["best"]
    meta = pinned(root/"stage.json",sel["identity"]["stage"])
    val = Inputs(root,meta,"validation")
    net = val.model()
    state = torch.load(verified(fit/variant/f"{row['epoch']:02}.pt",row["sha256"]),
                       map_location="cpu",weights_only=True)
    net.load_state_dict(state["model"])
    prob, support = forecast(net,val,variant,"cpu")
    truth, mask = observations(root,meta,"validation")
    rules = {}
    for name in plan["channels"]:
        j = meta["channels"].index(name)
        rules[name] = {}
        for key, subset in WINDOWS.items():
            use = (mask & support).numpy()[...,j] & subset
            p,y = prob.numpy()[...,j][use], truth.numpy()[...,j][use]
            t = cutoff(p,y)
            rules[name][key] = dict(cutoff=t,validation=counts(p,y,t))
    out.mkdir(exist_ok=False)
    atomic_json(out/"rules.json",dict(plan=sha256(PLAN),rules=rules,operational=False))
    receipt = pinned(evaluation/"issued.json",plan["issued"])
    if receipt["selection"] != plan["selection"] or receipt["chosen"] != variant:
        raise ValueError("Different issue")
    fn = variant+".npy"
    pred = np.load(verified(evaluation/fn,receipt["files"][fn]),allow_pickle=False)
    y, ok = (x.numpy() for x in observations(root,meta,"fresh"))
    scores = {}
    for name, thresholds in rules.items():
        j = meta["channels"].index(name)
        scores[name] = {}
        for key, rule in thresholds.items():
            use = ok[...,j] & np.isfinite(pred[...,j]) & WINDOWS[key]
            args = pred[...,j][use], y[...,j][use]
            scores[name][key] = dict(base=counts(*args,.5),adjusted=counts(*args,rule["cutoff"]))
    atomic_json(out/"comparison.json",dict(rules=sha256(out/"rules.json"),scores=scores,
                                          retrospective=True,scientific_acceptance=False))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("root","fit","evaluation","out"):
        cli.add_argument(k,type=Path)
    run(**vars(cli.parse_args()))
