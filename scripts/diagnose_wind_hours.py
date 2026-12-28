"""Validation-only WH experiment. Rebalance the four UTC issue times on train."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, sha256, read_json
from global_weather.profile_training import ProfileDataset
from global_weather.wind_factors import ENDS
from scripts.audit_wind_factors import validation
from scripts.evaluate_qc_retraining import SURFACE_SHA
from scripts.prepare_qc_retraining import HOUR, START, STOP, pinned
from scripts.prepare_wind_reliability import device
from scripts.score_wind_extremes import verified
from scripts.stage_wind_factors import PLAN, lower, plans, tag
from scripts.train_wind_factors import context, examples, fit

WH = Path("experiments/measured-profile-scale/wind-issue-hours.json")


def shifted():
    return [START+(h-6*(i%4<2))*HOUR for i, h in enumerate(range(60, STOP-114, 12))]


def diagnose(run, previous, controls, training, data_path, wt_context, stage, fitted, output):
    plan = read_json(WH)
    pinned(PLAN, plan["config_sha256"])
    wf, _, wg, wr = plans()
    for key in ("data_manifest_sha256", "normalization_sha256", "checkpoint_sha256", "seed", "epochs", "batch"):
        if wf[key]!=plan[key]:
            raise ValueError("Incompatible experiment")
    torch.use_deterministic_algorithms(True)
    dev = device()
    selected, meta, args = context(run, previous, training, wt_context, stage, plan["wf_stage"])
    reference = pinned(fitted/"selection.json", plan["wf_selection"])
    control = pinned(controls/"controls.json", wg["controls"])
    if meta["calendar"]["validation"]!=control["calendar"]["validation"]:
        raise ValueError("Wrong validation")
    pinned(data_path/"dataset.json", SURFACE_SHA)
    data = ObservationDataset(data_path)
    joint = pinned(run/"joint/dataset.json", wr["data_manifest_sha256"])
    print("checking profiles", flush=True)
    obs = ProfileDataset(joint["profile_root"])
    if obs.manifest_sha256!=plan["data_manifest_sha256"]:
        raise ValueError("Wrong profiles")
    windows = shifted()
    root = output/"train"
    root.mkdir(parents=True, exist_ok=False)
    current = dict(files={}, calendar=dict(train=[t.isoformat() for t in windows]), experiment=sha256(WH))
    start, end = obs.boundaries["train"]
    for i, t in enumerate(windows):
        if not start+54*HOUR<=t<end-114*HOUR:
            raise ValueError("Unguarded issue")
        if i%200==0:
            print("stage", i, t, flush=True)
        path = root/(tag(t)+".json.gz")
        if i%4<2:
            rows = obs.records(t-12*HOUR, t, issue=t, split="train")
            with gzip.open(path, "xt", compresslevel=1) as stream:
                json.dump(list(lower(rows, t)), stream, allow_nan=False, separators=(",", ":"))
        else:
            if utc(meta["calendar"]["train"][i])!=t:
                raise ValueError("Shift mismatch")
            path.write_bytes(verified(stage/path.name, meta["files"][path.name]).read_bytes())
        current["files"][path.name] = sha256(path)
    atomic_json(root/"manifest.json", current)
    train, _, _, norm = examples("train", data, root, current, args, controls, control)
    val = examples("validation", data, stage, meta, args, controls, control, norm)
    np.savez(output/"profiles.npz", **norm)
    identity = dict(plan=sha256(PLAN), experiment=sha256(WH), data=SURFACE_SHA,
                    context=sha256(output/"profiles.npz"), stage=sha256(root/"manifest.json"),
                    parent=wg["selection"], width=train[0].shape[1], examples=len(train[0]),
                    counts=train[-1].sum(0).tolist(), coverage=train[1][:, ENDS].mean(0).tolist(),
                    device=dev, torch=str(torch.__version__), cuda=torch.version.cuda,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    print(identity, flush=True)
    new = fit(output, "111", identity, plan, [a.to(dev) for a in train], val, selected["cutoff"]["threshold"])
    old = reference["models"]["111"]
    if any(any(new["rules"][h][k]!=r[k] for k in ("wg_hits", "wg_alerts", "events", "wg_cut"))
           for h, r in old["rules"].items()):
        raise ValueError("WG support changed")
    obs.verify()
    verified(data_path/"hourly.npz", data.manifest["hourly_sha256"])
    audit = dict(wf=validation(old["rules"]), wh=validation(new["rules"]))
    atomic_json(output/"diagnosis.json", dict(identity=identity, model=new, audit=audit,
                test_accessed=False, scientific_acceptance=False))
    print(audit, sha256(output/"diagnosis.json"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "previous", "controls", "training", "data_path", "wt_context", "stage", "fitted", "output"):
        parser.add_argument(key, type=Path)
    diagnose(**vars(parser.parse_args()))
