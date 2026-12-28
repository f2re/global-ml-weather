"""AV20-P. Compare history length and IGRA at equal optimizer budgets."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.aviation_forecast import LEADS, loss
from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.aviation_panel_inputs import PLAN
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_reliability import device
from scripts.score_aviation import compare, export
from scripts.score_wind_extremes import verified
from scripts.stage_aviation_panel import RAIN_PLAN
from scripts.train_aviation import Inputs, forecast, observations, validation_score

CONTROL = PLAN.with_name("aviation-panel-control.json")
ARMS = ("short_aviation","long_aviation","short_joint","long_joint")


def matched(indices, budget, gen):
    if not 0 < len(indices) <= budget:
        raise ValueError("Invalid sampling budget")
    orders = [torch.randperm(len(indices),generator=gen) for _ in range((budget+len(indices)-1)//len(indices))]
    return indices[torch.cat(orders)[:budget]]


def admissible(inputs, mask):
    # Learn from available station histories only. Preserve every forecast for
    # the paired test, including a degraded cold start if the history is absent.
    valid = inputs.surface[...,6:12].bool().any((1,2)) | inputs.surface[...,28:].bool().any((1,2))
    eligible = torch.zeros(len(mask), dtype=torch.bool)
    trained = torch.zeros_like(inputs.trained)
    for i in torch.arange(len(mask)).split(4096):
        _,_,_,ok = inputs.batch(i,"joint","cpu")
        m = ok & mask[i] & valid[i,None,None]
        eligible[i] = m.any((1,2))
        trained |= m.any(0)
    if not torch.equal(trained,inputs.trained):
        # Priors alone must not activate unsupported outputs.
        raise ValueError("Unsupervised output on admissible histories")
    return torch.where(eligible)[0]


def fit_arm(arm, data, validation, common, scale, output, budget, identity, dev):
    group,branch = arm.split("_")
    features, y, mask, active = data[group]
    valid, vy, _ = validation[group]
    seed = identity["seed"]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = features.model().to(dev)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    directory = output/arm
    directory.mkdir()
    records = []
    std = features.std.to(dev)
    for epoch in range(1,identity["epochs"]+1):
        net.train()
        hits = torch.zeros_like(features.trained,device=dev)
        grad = torch.zeros(3,dtype=torch.bool,device=dev)
        total = torch.zeros((),device=dev)
        for idx in matched(active, budget, gen).split(1024):
            x,ctx,mu,support = features.batch(idx,branch,dev)
            opt.zero_grad(set_to_none=True)
            value = loss(net(x,ctx),y[idx].to(dev),mask[idx].to(dev)&support,mu,std)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            hits |= net.decoder[-1].weight.grad.reshape(len(LEADS),len(std),-1).abs().sum(-1)>0
            g = net.encoder.weight_ih_l0.grad
            grad |= torch.stack([g[:,:12].abs().sum(),g[:,12:].abs().sum(),
                                 net.decoder[0].weight.grad[:,69:].abs().sum()])>0
            opt.step()
            total += value.detach()
        if (not total.isfinite() or not torch.equal(hits.cpu(),features.trained)
                or grad.tolist()!=[True,True,branch=="joint"]):
            raise ValueError("Bad gradient support or loss")
        pred,_ = forecast(net,valid,branch,dev)
        score = validation_score(pred,vy,common,scale)
        path = directory/f"{epoch:02}.pt"
        torch.save(dict(identity=identity,arm=arm,epoch=epoch,model=net.state_dict(),optimizer=opt.state_dict()),path)
        records.append(dict(epoch=epoch,score=score,heads=int(hits.sum()),grad=grad.tolist(),sha256=sha256(path)))
        print(arm,epoch,score,flush=True)
    return dict(records=records,best=min(records,key=lambda v:v["score"]))


def fit(roots,meta,identity,out):
    dev = device()
    plan = read_json(PLAN)
    data, validation = {}, {}
    shared = []
    for key,root in roots.items():
        train = Inputs(root,meta[key],"train")
        y,m = observations(root,meta[key],"train")
        active = admissible(train,m)
        data[key] = (train,y,m,active)
        val = Inputs(root,meta[key],"validation")
        truth,mask = observations(root,meta[key],"validation")
        validation[key] = (val,truth,mask)
        shared.append(val.batch(torch.arange(len(mask)),"joint","cpu")[-1] & mask)
        if len(validation)>1 and (not torch.equal(validation["short"][1],truth)
                                  or not torch.equal(validation["short"][2],mask)):
            raise ValueError("Unmatched validation data")
    budget = 98828 if "rain_policy" in meta["long"] else len(data["long"][-1])
    rows = {k:len(v[-1]) for k,v in data.items()}
    identity.update(rows=rows,budget=budget,epochs=plan["epochs"],seed=plan["seed"],
                    torch=str(torch.__version__),device=dev,test_used=False)
    common = shared[0] & shared[1]
    scale = data["short"][0].std
    results = {}
    print("eligible",rows,"budget",budget,"common",common.sum((0,1)).tolist(),flush=True)
    for arm in ARMS:
        results[arm] = fit_arm(arm,data,validation,common,scale,out,budget,identity,dev)
        atomic_json(out/arm/"record.json",results[arm])
    selected = min(ARMS,key=lambda k:(results[k]["best"]["score"],results[k]["best"]["epoch"]))
    atomic_json(out/"selection.json",dict(identity=identity,models=results,selected=selected,
                validation_targets=common.sum((0,1)).tolist(),scientific_acceptance=False))
    print("selected",selected,sha256(out/"selection.json"),flush=True)


def test(roots,meta,identity,out,fit_dir,selection_sha):
    torch.set_num_threads(4)
    record = pinned(fit_dir/"selection.json",selection_sha)
    if record["identity"]["test_used"] or any(record["identity"][k]!=v for k,v in identity.items()):
        raise ValueError("Training identity changed")
    chosen = record["selected"]
    files = {}
    normal = {}
    prior = []
    for arm in ARMS:
        group,branch = arm.split("_")
        f = Inputs(roots[group],meta[group],"fresh")
        norm = f.batch(torch.arange(len(f.surface)),branch,"cpu")
        normal["normal_"+group] = np.where(norm[-1],norm[-2],np.nan)
        prior.append(f.prior)
        best = record["models"][arm]["best"]
        path = verified(fit_dir/arm/f"{best['epoch']:02}.pt",best["sha256"])
        state = torch.load(path,map_location="cpu",weights_only=True)
        if state["identity"]!=record["identity"] or state["arm"]!=arm or state["epoch"]!=best["epoch"]:
            raise ValueError("Mismatched weights")
        net = f.model()
        net.load_state_dict(state["model"])
        pred,ok = forecast(net,f,branch,"cpu")
        values = np.where(ok,pred,np.nan)
        if arm==chosen:
            export(out/"panel.nc",meta[group],f,arm,values,best["sha256"])
            files["panel.nc"] = sha256(out/"panel.nc")
        fn = arm+".npy"
        np.save(out/fn,values,allow_pickle=False)
        files[fn] = sha256(out/fn)
    atomic_json(out/"issued.json",dict(selection=selection_sha,selected=chosen,files=files,test_targets_read=False))
    receipt = sha256(out/"issued.json")
    print("issued",receipt,flush=True)
    preds = {k:np.load(verified(out/(k+".npy"),files[k+".npy"]),allow_pickle=False) for k in ARMS}
    preds.update(normal)
    y,mask = (x.numpy() for x in observations(roots["long"],meta["long"],"fresh"))
    other = observations(roots["short"],meta["short"],"fresh")
    if not np.array_equal(y,other[0]) or not np.array_equal(mask,other[1]):
        raise ValueError("Unmatched test targets")
    base = np.where(np.equal(prior[0],prior[1]),prior[0],np.nan)
    def subset(use):
        return compare(meta["long"]["channels"],preds,np.broadcast_to(base[:,None,:],y.shape),y,mask,use)
    summary = dict(issued=receipt,selected=chosen,near=subset(LEADS<=6),all=subset(LEADS>0),
                   by_lead={str(h):subset(LEADS==h) for h in LEADS},
                   retrospective=True,scientific_acceptance=False)
    atomic_json(out/"summary.json",summary)
    print("scored",sha256(out/"summary.json"),flush=True)


def main(action,short,short_sha,long,long_sha,out,fit_dir,selection_sha):
    roots = {"short":short,"long":long}
    digests = {"short":short_sha,"long":long_sha}
    meta = {k:pinned(path/"stage.json",digests[k]) for k,path in roots.items()}
    a,b = meta.values()
    if a.get("rain_policy") != b.get("rain_policy") or a.get("rain_policy") not in (None, sha256(RAIN_PLAN)):
        raise ValueError("Incompatible precipitation coverage policies")
    if (a["first"]!=2023 or b["first"]!=2005 or a["plan"]!=sha256(PLAN)
            or any(a[k]!=b[k] for k in ("plan","stations","upper","base","channels","units","leads"))
            or any(a["samples"][s]!=b["samples"][s] for s in ("validation","fresh"))):
        raise ValueError("Different panel plans or verification support")
    identity = dict(stages=digests,commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    control=sha256(CONTROL))
    out.mkdir(exist_ok=False)
    if action=="fit":
        fit(roots,meta,identity,out)
    else:
        test(roots,meta,identity,out,fit_dir,selection_sha)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("fit","test"))
    for name in ("short","short_sha","long","long_sha","out"):
        cli.add_argument(name,type=str if name.endswith("_sha") else Path)
    cli.add_argument("--fit-dir",type=Path)
    cli.add_argument("--selection-sha")
    main(**vars(cli.parse_args()))
