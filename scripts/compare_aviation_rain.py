"""Post-hoc paired test of the registered AV20-P-R rain admission change."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.aviation_forecast import LEADS
from global_weather.pipeline.io import atomic_json, sha256
from scripts.aviation_panel_diagnostics import ISSUED
from scripts.prepare_qc_retraining import pinned
from scripts.score_aviation import compare
from scripts.score_wind_extremes import verified
from scripts.stage_aviation_panel import RAIN_PLAN
from scripts.train_aviation import observations
from scripts.train_aviation_panel import ARMS


def load(root, digest, policy):
    issued = pinned(root/"ptest/issued.json",digest)
    fit = pinned(root/"pfit/selection.json",issued["selection"])
    if issued["test_targets_read"] is not False or fit["identity"]["test_used"] is not False:
        raise ValueError("Unsealed forecasts")
    fields = {}
    for arm in ARMS:
        name = arm+".npy"
        fields[arm] = np.load(verified(root/"ptest"/name,issued["files"][name]),allow_pickle=False)
    info = pinned(root/"long/stage.json",fit["identity"]["stages"]["long"])
    if info.get("rain_policy") != policy:
        raise ValueError("Unexpected rain policy")
    return info,fields,fit["identity"]


def run(old, new, new_sha, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    a, before, original = load(old,ISSUED,None)
    b, after, updated = load(new,new_sha,sha256(RAIN_PLAN))
    if (any(a[k]!=b[k] for k in ("channels","leads","stations","units","annual","base","plan"))
            or any(a["samples"][s]!=b["samples"][s] for s in ("fresh","validation"))
            or any(original[k]!=updated[k] for k in ("seed","budget","epochs","control"))
            or any(a["files"][s]!=b["files"][s] for s in ("fresh-truth.npz","validation-truth.npz"))):
        raise ValueError("Incompatible comparisons")
    y,m = (v.numpy() for v in observations(old/"long",a,"fresh"))
    verified(new/"long/fresh-truth.npz",b["files"]["fresh-truth.npz"])
    forecasts = {"original_"+k:v for k,v in before.items()}
    forecasts.update({"screened_"+k:v for k,v in after.items()})
    def scores(use):
        result = compare(a["channels"],forecasts,np.full_like(y,np.nan),y,m,use)
        return {k:v["common"] for k,v in result.items()}
    atomic_json(output,dict(issued=[ISSUED,new_sha],near=scores(LEADS<=6),all=scores(LEADS>0),
                            by_lead={str(h):scores(LEADS==h) for h in LEADS},
                            exploratory=True, scientific_acceptance=False))
    print("paired",sha256(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("old","new","new_sha","output"):
        parser.add_argument(arg,type=str if arg=="new_sha" else Path)
    run(**vars(parser.parse_args()))
