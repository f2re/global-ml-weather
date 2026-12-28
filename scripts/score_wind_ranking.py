"""Seal WP test predictions before reading outcomes. Compare on identical support."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import subprocess

import numpy as np
import torch

from global_weather.observation_data import ObservationDataset
from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.tail_metrics import _contrast
from global_weather.wind_factor_metrics import HOURS, bootstrap, reachable, tables
from global_weather.wind_factors import profiles
from global_weather.wind_reliability_metrics import _scores, _number
from scripts.evaluate_qc_retraining import REPLAY_SHA, SURFACE_SHA
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_extremes import months
from scripts.score_wind_extremes import verified
from scripts.score_wind_factors import forecast
from scripts.stage_wind_factors import plans, tag, schedule
from scripts.train_wind_factors import context, features
from scripts.train_wind_ranking import HITS, PLAN, load_head, plan_for_run
from scripts.train_wind_reliability import history, labels


def row(counts):
    events = {}
    for k, values in counts.items():
        tn, fp, fn, tp = map(int, values[:4])
        scores = {name:_number(v) for name,v in _scores(values).items()}
        events[k] = dict(tn=tn, fp=fp, fn=fn, tp=tp, n=tn+fp+fn+tp, **scores)
    if len({(r["n"], r["tp"]+r["fn"]) for r in events.values()})!=1:
        raise ValueError("Wrong support")
    contrasts = {k:_contrast(events[k], events["wg"]) for k in ("rank", "point")}
    return dict(events=events, vs_wg=contrasts, vs_point=_contrast(events["rank"], events["point"]))


def aggregate(blocks, samples):
    ci = bootstrap([{"wg":b["wg"], "111":b["rank"]} for b in blocks])
    totals = {k:np.stack([b[k] for b in blocks]).sum(0) for k in blocks[0]}
    leads = {}
    for j, hour in enumerate(HOURS):
        s = row({k:v[j] for k,v in totals.items()})
        prob, y, mask = [np.concatenate([a[i][j] for a in samples]) for i in range(3)]
        s["bound"] = reachable(prob[mask], y[mask], s["events"]["wg"])
        leads[str(hour)] = s
    return dict(issues=len(blocks), leads=leads, pooled=row({k:v.sum(0) for k,v in totals.items()}),
                passes={k:sum(s["vs_wg"][k]["pass"] for s in leads.values()) for k in ("point", "rank")},
                confirmed=sum(all(x["confirmed"] for x in r.values()) for r in ci["intervals"].values()),
                bootstrap=ci, retrospective=True, scientific_acceptance=False)


def verify(data, dates, args, rates, folder, sealed, cuts):
    blocks, samples, brier = [], [], []
    for t in dates:
        a = read_arrays(verified(folder/(tag(t)+".npz"), sealed[tag(t)]["sha256"]))
        raw, mask = history(data,t)
        valid, truth, persist = labels(data,t,raw,mask,args[1],args[0])
        p = dict(wg=a["wg"],point=a["ppoint"][...,0],rank=a["prank"][...,0],persistence=persist)
        blocks.append({k:tables(truth,valid,v,cuts[k]) for k,v in p.items()})
        samples.append((p["rank"],truth,valid))
        brier.append(np.square(rates[months(t),:,2][valid]-truth[valid]))
    result = aggregate(blocks, samples)
    result["train_rate_brier"] = float(np.concatenate(brier).mean())
    return result


def evaluate(run, previous, training, data_path, wt_context, stage, additional, replay, prior,
             fitted, selection_sha, output):
    torch.set_num_threads(4)
    plan = plan_for_run()
    wf, _, wg, wr = plans()
    chosen = pinned(fitted/"selection.json", selection_sha)
    identity = chosen["identity"]
    parent, meta, args = context(run, previous, training, wt_context, stage, plan["stage"])
    frozen = pinned(prior/"issued.json", plan["issued"])
    if (identity["parent"]!=wg["selection"] or identity["data"]!=SURFACE_SHA
            or frozen["targets_read"] is not False or frozen["plan"]!=plan["config_sha256"]
            or list(map(utc,meta["calendar"]["fresh"]))!=schedule()):
        raise ValueError("Different forecast inputs")
    model_plan = PLAN
    if "hits_plan" in identity:
        pinned(HITS,identity["hits_plan"])
        model_plan = HITS
    models = {k:load_head(fitted,chosen["models"][k].get("source",identity),k,chosen["models"][k]["best"])
              for k in ("point","rank")}
    norm = read_arrays(verified(fitted/"profiles.npz",identity["context"]))
    cuts = {"wg": np.full((24,1), parent["cutoff"]["threshold"]), "persistence":np.full((24,1),.5)}
    cuts["wg"][-1] = .05
    for k in models:
        rules = [chosen["models"][k]["rules"][str(h)] for h in HOURS]
        if not np.array_equal(cuts["wg"][:,0], [r["wg_cut"] for r in rules]):
            raise ValueError("Changed control")
        cuts[k] = np.array([r["cut"] for r in rules])[:,None]
    pinned(data_path/"dataset.json", SURFACE_SHA)
    pinned(replay/"dataset.json", REPLAY_SHA)
    more = pinned(additional/"controls.json",wf["additional"])
    pinned(additional/"surface/dataset.json",more["surface"])
    extra, old = ObservationDataset(additional/"surface"), ObservationDataset(data_path)
    sources = dict(fresh=extra,additional=extra,reserve=old,prior=old,archive=ObservationDataset(replay))
    dates = {s:list(map(utc,meta["calendar"][s])) for s in sources}
    output.mkdir(exist_ok=False)
    folder = output/"issued"
    folder.mkdir()
    sealed = {}
    for split,data in sources.items():
        for t in dates[split]:
            key = tag(t)
            prev = frozen["sealed"][key]
            if prev["split"]!=split or key in sealed or prev["date"]!=t.isoformat():
                raise ValueError("Mismatch in calendar")
            _, _, x, b, c, offset, wgprob = features(data,t,stage,meta,args)
            name = key+".npz"
            old_p = read_arrays(verified(prior/"issued"/name,prev["sha256"]))["wg"]
            if not np.array_equal(wgprob[:-1],old_p[:-1]):
                raise ValueError("Different WR probabilities")
            result = forecast(x,profiles(b,norm)[0],c,offset,models)
            path = folder/name
            np.savez(path, wg=old_p, **result)
            sealed[key] = dict(sha256=sha256(path), split=split)
        print("issued",split,len(dates[split]),flush=True)
    if sealed.keys()!=frozen["sealed"].keys():
        raise ValueError("Incomplete forecasts")
    atomic_json(output/"issued.json",dict(plan=sha256(model_plan), selection=selection_sha, sealed=sealed,
                targets_read=False, commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()))
    print("sealed",sha256(output/"issued.json"),flush=True)
    cache = pinned(previous/"cache/manifest.json",wr["we_manifest"])
    rates = read_arrays(verified(previous/"cache/reference.npz",cache["files"]["reference.npz"]))["rate"]
    with (output/"by-lead.csv").open("x",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["split","hour","model","n","tp","fp","fn","tn","far","pod","csi","brier",
                         "delta_far","delta_pod","pass","feasible"])
        for split,data in sources.items():
            res = verify(data,dates[split],args,rates,folder,sealed,cuts)
            atomic_json(output/(split+".json"), dict(**res, issued=sha256(output/"issued.json")))
            for hour,item in {**res["leads"],"all":res["pooled"]}.items():
                for k,event in item["events"].items():
                    delta = item["vs_wg"].get(k,{})
                    bound = item.get("bound") if k=="rank" else None
                    writer.writerow([split,hour,k,*(event[z] for z in ("n","tp","fp","fn","tn","far","pod","csi","brier")),
                                     delta.get("far"),delta.get("pod"),delta.get("pass"),bound and bound["feasible"]])
            print(split,res["passes"],res["confirmed"],flush=True)
            verified(data.root/"hourly.npz",data.manifest["hourly_sha256"])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run","previous","training","data_path","wt_context","stage","additional","replay","prior",
                "fitted","selection_sha","output"):
        parser.add_argument(key,type=str if key=="selection_sha" else Path)
    evaluate(**vars(parser.parse_args()))
