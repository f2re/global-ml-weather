"""Build AV20 train/validation pairs and physically separate forecast input from truth."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from global_weather import wind_factor_profiles
from global_weather.aviation_forecast import CONTINUOUS, EVENTS, LEADS, accumulation_mask, expand, fit_norm, history
from global_weather.aviation_forecast import lead_support
from global_weather.aviation_observations import CHANNELS, UNITS, DURATIONS
from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_json, sha256
from global_weather.wind_factors import profiles
from scripts.prepare_qc_retraining import START, END, HOUR, TRAIN_END, VALID_END, STOP, HOURS, pinned
from scripts.score_wind_extremes import verified
from scripts.stage_wind_factors import tag


PLAN = Path("experiments/measured-profile-scale/aviation20.json")
OBS = "5c301266c12febba1c332573af5c5b8682ef495efc80e985b53baa1562cad0fb"
SPLITS = {"train": (START, TRAIN_END), "validation": (TRAIN_END, VALID_END), "fresh": (VALID_END, END)}


def checked_hours(dates, split):
    a, b = SPLITS[split]
    if not dates or len(set(dates)) != len(dates) or any(
        not (a+54*HOUR <= t < b-114*HOUR) or (t-START) % HOUR for t in dates
    ):
        raise ValueError("Date violates 12h + 72h guard")
    return [(t-START)//HOUR for t in dates]


def build(native, replay, observations, stage, out):
    plan = read_json(PLAN)
    if plan["leads"] != LEADS.tolist() or CHANNELS[:8] != CONTINUOUS:
        raise ValueError("Unexpected decoder contract")
    wf = pinned(stage/"manifest.json", plan["stage"])
    av = pinned(observations/"dataset.json", OBS)
    pinned(native/"dataset.json", plan["surface"])
    pinned(replay/"dataset.json", plan["test_surface"])
    if (wf["targets_read"] or av["start"] != START.isoformat() or av["channels"] != list(CHANNELS)
            or av["assumed_latency_minutes"] != 60 or av["hours"] != HOURS):
        raise ValueError("Bad admission")
    base, extra = ObservationDataset(native), ObservationDataset(replay)

    def axis(stations):
        return [(s["id"], s["latitude"], s["longitude"]) for s in stations]

    ids = axis(av["stations"])
    if any(axis(d.manifest["stations"]) != ids for d in (base, extra)):
        raise ValueError("Station axis changed")
    with np.load(verified(observations/"hourly.npz", av["hourly_sha256"]), allow_pickle=False) as a:
        raw, mask, ready = a["values"], a["mask"], a["available_seconds"]
    if (raw.shape != (HOURS, len(ids), len(CHANNELS)) or mask.shape != raw.shape or mask.dtype != bool
            or not np.array_equal(mask, ready > 0) or not np.isfinite(raw[mask]).all()):
        raise ValueError("Bad observation support")
    out.mkdir(exist_ok=False)
    month = np.array([(START+i*HOUR).month-1 for i in range(HOURS)])
    # Exclude guard hours from all normalization statistics.
    train = (np.arange(HOURS) > 42) & (np.arange(HOURS) < STOP-42)
    sn = fit_norm(base.values, base.mask, month, train)
    values, valid = expand(raw, mask)
    an = fit_norm(values, valid, month, train)
    norm, std, counts = an
    n = len(ids)
    lat, lon = np.deg2rad(base.latlon).T
    xyz = np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    info = dict(plan=sha256(PLAN), obs=OBS, channels=CHANNELS+EVENTS, units=UNITS+("1",)*3,
                leads=LEADS.tolist(), samples={}, stations=[s[0] for s in ids], files={},
                train_hours=[43, STOP-42], history=12, horizon=72, retrospective=True,
                commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    prof_norm = None
    for split in SPLITS:
        source = extra if split == "fresh" else base
        dates = list(map(utc, wf["calendar"][split]))
        hours = checked_hours(dates, split)
        x, context, ig, prior = [], [], [], []
        for i, (t,h) in enumerate(zip(dates, hours, strict=True)):
            station, _ = history(source.values, source.mask, source.available, month, h, sn)
            aviation, previous = history(raw, mask, ready, month, h,
                                         (norm[..., :16],std[:16],counts[..., :16]), DURATIONS)
            path = stage/(tag(t)+".json.gz")
            with gzip.open(verified(path,wf["files"][path.name]), "rt") as stream:
                ig.append(wind_factor_profiles.features(json.load(stream), base.latlon, t))
            x.append(np.concatenate([station, aviation], -1))
            prior.append(np.concatenate([previous, np.where(np.isfinite(previous[:, [2,1,3]]),
                                                           expand(previous, np.isfinite(previous))[0][:,-3:], np.nan)], -1))
            phase = 2*np.pi*((t.timetuple().tm_yday-1)+t.hour/24)/365.25
            context.append(np.column_stack([xyz, np.full(n,np.sin(phase)),np.full(n,np.cos(phase))]))
            if i % 250 == 0:
                print(split, i, t, flush=True)
        b, prof_norm = profiles(np.concatenate(ig), prof_norm)
        if split == "train":
            np.savez(out/"norm.npz", mean=norm, std=std, counts=counts, native_mean=sn[0], native_std=sn[1],
                     native_count=sn[2], **prof_norm)
            info["files"]["norm.npz"] = sha256(out/"norm.npz")
        target_idx = np.array(hours)[:,None]+LEADS
        history_file = out/(split+".npz")
        np.savez_compressed(history_file, surface=np.concatenate(x).astype(np.float32), profile=b.astype(np.float32),
                            context=np.concatenate(context).astype(np.float32), prior=np.concatenate(prior),
                            month=month[target_idx], hours=hours, latlon=base.latlon)
        info["files"][history_file.name] = sha256(history_file)
        # Only this file contains future observations. The issuer never opens it.
        target_file = out/(split+"-truth.npz")
        sel = valid[target_idx]
        for j, ids_at_t in enumerate(target_idx):
            sel[j,...,3:6] &= accumulation_mask(ready[ids_at_t], ids_at_t, LEADS)
        sel[..., -1] &= sel[..., 3]
        y = values[target_idx]
        if split == "train":
            active = (std > 0) & lead_support(y, sel)
            info["lead_support"] = active.tolist()
            info["active"] = active.any(0).tolist()
        info["samples"][split] = dict(issues=[t.isoformat() for t in dates],
                                     targets=sel.sum((0,1,2)).tolist(),
                                     positive=(sel & (y>0)).sum((0,1,2)).tolist())
        np.savez_compressed(target_file, y=np.where(sel,y,0).transpose(0,2,1,3).reshape(-1,len(LEADS),y.shape[-1]),
                            mask=sel.transpose(0,2,1,3).reshape(-1,len(LEADS),y.shape[-1]))
        info["files"][target_file.name] = sha256(target_file)
        print(split, len(hours), "inputs", x[0].shape, "accepted", info["samples"][split]["targets"], flush=True)
        del y, sel, x
    atomic_json(out/"stage.json", info)
    print("staged",sha256(out/"stage.json"),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "replay", "observations", "stage", "out"):
        parser.add_argument(key,type=Path)
    build(**vars(parser.parse_args()))
