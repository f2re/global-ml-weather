"""Seal AV20 forecasts first, then score on common station, lead and channel masks."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import netcdf_file
import torch

from global_weather.aviation_forecast import LEADS, VARIANTS
from global_weather.pipeline.io import atomic_json, sha256
from scripts.prepare_qc_retraining import START, pinned
from scripts.score_wind_extremes import verified
from scripts.train_aviation import Inputs, forecast, observations
from global_weather.observations import utc


def export(path, meta, inputs, name, values, checkpoint):
    n = len(meta["stations"])
    with netcdf_file(path,"w",version=2) as f:
        f.title = "AV20 conditional airport forecasts. Research only."
        f.model = name
        f.checkpoint_sha256 = checkpoint
        f.limitations = ("Retrospective, assumed latencies. Probabilities conditional on observed labelled reports. "
                         "No runway, vertical visibility, airborne icing or turbulence products.")
        for key, size in (("issue",len(inputs.issues)),("lead",len(LEADS)),("station",n),("id_length",11)):
            f.createDimension(key,size)
        time = f.createVariable("issue","i",("issue",))
        time.units = "hours since 2023-01-01 00:00:00 +00:00"
        time[:] = [(utc(t)-START).total_seconds()//3600 for t in inputs.issues]
        lead = f.createVariable("lead","i",("lead",))
        lead.units = "hours"
        lead[:] = LEADS
        f.createVariable("station_id","c",("station","id_length"))[:] = np.asarray(
            meta["stations"],dtype="S11").view("S1").reshape(n,11)
        for j,k in enumerate(("latitude","longitude")):
            v = f.createVariable(k,"d",("station",))
            v.units = ("degrees_north","degrees_east")[j]
            v[:] = inputs.latlon[:,j]
        axes = ("issue","lead","station")
        for j,key in enumerate(meta["channels"]):
            arr = values[...,j].reshape(len(inputs.issues),n,len(LEADS)).transpose(0,2,1)
            v = f.createVariable(key,"f",axes)
            v.units = meta["units"][j]
            v.kind = "conditional_probability" if j>=8 else "physical_value"
            v.coordinates = "latitude longitude"
            v.ancillary_variables = key+"_mask"
            v._FillValue = np.float32(np.nan)
            v[:] = arr
            f.createVariable(key+"_mask","b",axes)[:] = np.isfinite(arr)
    with netcdf_file(path,"r",mmap=False) as f:
        for j,k in enumerate(meta["channels"]):
            a = f.variables[k][:].transpose(0,2,1).reshape(-1,len(LEADS))
            if not np.array_equal(a,values[...,j],equal_nan=True):
                raise ValueError("Export mismatch")


def metrics(target, pred, binary):
    if not len(target):
        return {"n":0}
    y,p = target.astype(float), pred.astype(float)
    mse = np.mean((p-y)**2)
    if not binary:
        return dict(n=len(y),rmse=float(np.sqrt(mse)),mae=float(np.abs(p-y).mean()),bias=float((p-y).mean()))
    alarm = p>=.5
    obs = y>0
    tp = int((alarm & obs).sum())
    fp = int((alarm & ~obs).sum())
    fn = int((~alarm & obs).sum())
    bins = []
    for i in range(10):
        part = np.minimum((p*10).astype(int),9)==i
        if part.any():
            bins.append(dict(bin=i,n=int(part.sum()),prob=float(p[part].mean()),frequency=float(y[part].mean())))
    return dict(n=len(y),events=int(obs.sum()),tp=tp,fp=fp,fn=fn,brier=float(mse),
                far=fp/(tp+fp) if tp+fp else None,pod=tp/(tp+fn) if tp+fn else None,calibration=bins)


def compare(names, predictions, prior, y, mask, subset):
    result = {}
    for j,k in enumerate(names):
        valid = mask[...,j] & subset[None,:]
        common = valid.copy()
        for a in predictions.values():
            common &= np.isfinite(a[...,j])
        paired = common & np.isfinite(prior[...,j])

        def score(use, forecasts):
            return {name:metrics(y[...,j][use],p[...,j][use],j>=8) for name,p in forecasts.items()}

        result[k] = dict(targets=int(valid.sum()), common=score(common,predictions),
                         paired=score(paired,dict(**predictions,persistence=prior)))
    return result


def score(root, trained, digest, out):
    torch.set_num_threads(4)
    selected = pinned(trained/"selection.json",digest)
    identity = selected["identity"]
    meta = pinned(root/"stage.json",identity["stage"])
    inputs = Inputs(root,meta,"fresh")
    out.mkdir(exist_ok=False)
    receipt = dict(selection=digest, chosen=selected["selected"], files={},future_targets_read=False,
                   commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    for variant in VARIANTS:
        row = selected["models"][variant]["best"]
        path = trained/variant/f"{row['epoch']:02}.pt"
        data = torch.load(verified(path,row["sha256"]),map_location="cpu",weights_only=True)
        if (data["stamp"]!=identity or data["variant"]!=variant or data["epoch"]!=row["epoch"]
                or identity["test_used"]):
            raise ValueError("Unexpected model")
        model = inputs.model()
        model.load_state_dict(data["model"])
        pred,support = forecast(model,inputs,variant,"cpu")
        values = np.where(support.numpy(),pred.numpy(),np.nan)
        if variant == selected["selected"]:
            export(out/"aviation.nc",meta,inputs,variant,values,row["sha256"])
            receipt["files"]["aviation.nc"] = sha256(out/"aviation.nc")
        np.save(out/(variant+".npy"),values,allow_pickle=False)
        receipt["files"][variant+".npy"] = sha256(out/(variant+".npy"))
    atomic_json(out/"issued.json",receipt)
    seal = sha256(out/"issued.json")
    print("issued",seal,flush=True)
    predictions = {k:np.load(verified(out/(k+".npy"),receipt["files"][k+".npy"]),allow_pickle=False)
                   for k in VARIANTS}
    station = torch.arange(len(inputs.surface))
    _, _, normal, support = inputs.batch(station,"joint","cpu")
    predictions["normal"] = np.where(support.numpy(),normal.numpy(),np.nan)
    prior = np.broadcast_to(inputs.prior[:,None,:],normal.shape)
    y, mask = (x.numpy() for x in observations(root,meta,"fresh"))

    def subset(choose):
        return compare(meta["channels"],predictions,prior,y,mask,choose)

    summary = dict(issued=seal,selected=selected["selected"],scientific_acceptance=False,
                   retrospective=True,issues=len(inputs.issues),all=subset(LEADS>0),near=subset(LEADS<=6),
                   by_lead={str(h):subset(LEADS==h) for h in LEADS})
    atomic_json(out/"summary.json",summary)
    print("scored",sha256(out/"summary.json"),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","trained","digest","out"):
        parser.add_argument(key,type=str if key=="digest" else Path)
    score(**vars(parser.parse_args()))
