"""Train matched AV20 aviation decoders. Evaluation and prediction are separate entry points."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.aviation_forecast import AirportDecoder, LEADS, VARIANTS, loss, physical
from global_weather.pipeline.io import atomic_json, sha256
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_reliability import device
from scripts.score_wind_extremes import verified
from scripts.stage_aviation import PLAN


def load_arrays(root, meta, name):
    with np.load(verified(root/name,meta["files"][name]),allow_pickle=False) as a:
        return dict(a)


class Inputs:
    """Input-only view. No observation file for future valid times is opened."""
    def __init__(self, root, meta, split):
        a = load_arrays(root, meta, split+".npz")
        norms = load_arrays(root,meta,"norm.npz")
        n = len(meta["stations"])
        self.surface = torch.from_numpy(a["surface"])
        self.context = torch.from_numpy(a["context"])
        self.profile = torch.from_numpy(a["profile"])
        self.prior = a["prior"]
        self.latlon = a["latlon"]
        self.std = torch.from_numpy(norms["std"])
        self.month = torch.from_numpy(a["month"])
        self.mean = torch.from_numpy(norms["mean"])
        self.support = torch.from_numpy((norms["counts"]>0) & np.array(meta["active"]))
        self.trained = torch.tensor(meta["lead_support"], dtype=torch.bool)
        self.n = n
        self.issues = meta["samples"][split]["issues"]
        if (len(self.surface) != len(self.issues)*n or not meta["leads"] == LEADS.tolist()
                or not all(torch.isfinite(x).all() for x in (self.surface,self.context,self.profile,self.std,self.mean))):
            raise ValueError("Invalid forecast data")

    def model(self):
        return AirportDecoder(self.surface.size(-1), self.profile.size(-1), len(self.std))

    def batch(self, idx, variant, dev):
        if variant not in VARIANTS:
            raise ValueError("Unknown input arm")
        x = self.surface[idx]
        if variant == "six":
            x[...,12:] = 0
        prof = self.profile[idx] if variant == "joint" else torch.zeros_like(self.profile[idx])
        context = torch.cat([self.context[idx],prof], -1)
        month = self.month[idx//self.n]
        key = month,(idx%self.n)[:,None]
        return (x.to(dev),context.to(dev),self.mean[key].to(dev),(self.support[key] & self.trained).to(dev))


def observations(root, meta, split):
    truth = load_arrays(root,meta,split+"-truth.npz")
    return torch.from_numpy(truth["y"]),torch.from_numpy(truth["mask"])


@torch.inference_mode()
def forecast(model, inputs, variant, dev):
    model.eval()
    predictions, available = [], []
    for idx in torch.arange(len(inputs.surface)).split(1024):
        x, ctx, mu, support = inputs.batch(idx,variant,dev)
        pred = physical(model(x,ctx),mu,inputs.std.to(dev))
        if not torch.isfinite(pred).all():
            raise ValueError("Invalid forecast")
        predictions.append(pred.cpu())
        available.append(support.cpu())
    return torch.cat(predictions),torch.cat(available)


def validation_score(pred, truth, mask, std):
    scale = std.clone()
    scale[8:] = 1
    err = ((pred-truth)/scale.clamp_min(1e-8)).square()
    n = mask.sum((0,1))
    if not n.any():
        raise ValueError("No validation support")
    score = (err.masked_fill(~mask,0).sum((0,1))/n.clamp_min(1))[n>0].mean()
    if not score.isfinite():
        raise ValueError("Invalid validation loss")
    return score.item()


def train(root, digest, out):
    meta = pinned(root/"stage.json",digest)
    plan = pinned(PLAN,meta["plan"])
    dev = device()
    out.mkdir(exist_ok=False)
    train, val = (Inputs(root,meta,k) for k in ("train","validation"))
    y, m = observations(root,meta,"train")
    vy, vm = observations(root,meta,"validation")
    if not meta["active"] or not any(meta["active"]):
        raise ValueError("No active products")
    results = {}
    stamp = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 stage=digest, norm=meta["files"]["norm.npz"], device=dev, torch=str(torch.__version__),
                 cuda=torch.version.cuda, seed=plan["seed"], plan=meta["plan"], test_used=False)
    for variant in VARIANTS:
        torch.manual_seed(plan["seed"])
        rng = torch.Generator().manual_seed(plan["seed"])
        model = train.model().to(dev)
        opt = torch.optim.AdamW(model.parameters(),lr=.002)
        folder = out/variant
        folder.mkdir()
        records = []
        for epoch in range(1, plan["epochs"]+1):
            model.train()
            hits = torch.zeros_like(train.trained, device=dev)
            branches = torch.zeros(3, dtype=torch.bool, device=dev)
            total = torch.zeros((),device=dev)
            for idx in torch.randperm(len(y), generator=rng).split(1024):
                x,ctx,mu,ok = train.batch(idx,variant,dev)
                keep = m[idx].to(dev) & ok
                opt.zero_grad(set_to_none=True)
                obj = loss(model(x,ctx), y[idx].to(dev), keep, mu, train.std.to(dev))
                obj.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                hits |= model.decoder[-1].weight.grad.reshape(len(LEADS),len(train.std),-1).abs().sum(-1)>0
                surface_grad = model.encoder.weight_ih_l0.grad
                branches |= torch.stack([surface_grad[:, :12].abs().sum(),surface_grad[:, 12:].abs().sum(),
                                         model.decoder[0].weight.grad[:, 69:].abs().sum()]) > 0
                opt.step()
                total += obj.detach()
            if (not total.isfinite() or not torch.equal(hits.cpu(), train.trained)
                    or branches.tolist() != [True,variant!="six",variant=="joint"]):
                raise ValueError("Inactive or nonfinite gradients")
            pred, support = forecast(model,val,variant,dev)
            score = validation_score(pred,vy,vm & support,val.std)
            path = folder/f"{epoch:02}.pt"
            torch.save(dict(stamp=stamp,epoch=epoch,variant=variant,model=model.state_dict(),optimizer=opt.state_dict()),path)
            records.append(dict(epoch=epoch,score=score,branches=branches.tolist(),
                                active_gradients=hits.any(0).tolist(),sha256=sha256(path)))
            print(variant, epoch, score, hits.sum().item(),flush=True)
        best = min(records,key=lambda r:r["score"])
        if best["active_gradients"] != meta["active"]:
            raise ValueError("Missing output gradient for an eligible product")
        results[variant] = dict(best=best,records=records)
        atomic_json(folder/"record.json",results[variant])
    selected = min(VARIANTS,key=lambda name:(results[name]["best"]["score"],results[name]["best"]["epoch"]))
    atomic_json(out/"selection.json",dict(identity=stamp,models=results,selected=selected,scientific_acceptance=False))
    print("selected",selected,sha256(out/"selection.json"),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("digest")
    parser.add_argument("out",type=Path)
    train(**vars(parser.parse_args()))
