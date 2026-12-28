"""Read-only WF audit. Cross-check all WG leads, validation limits and sounding support."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, read_arrays, sha256
from global_weather.wind_factor_metrics import HOURS
from global_weather.wind_factors import CODES
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.score_wind_factors import check_series
from scripts.stage_wind_factors import PLAN, plans

WT = {
    "additional":"292dc6aa66b9d93b28f1da385eada3bd5d58b301e32d3596a743c75a1b301dcf",
    "archive":"c010a41046e3c9a8cd6fa4e4220234348993a4896f9d7d4405c7caaec7563740",
    "prior":"69ec64722d074cb80db352ffe5af997ca5f0363782af607e02dc4e25b5361208",
    "reserve":"4513ee39b126fa90ac5015a46748a4f77dbb45e69f1cc425f1993b4f2e6f56ce",
}


def validation(rules):
    """The best attainable FAR given validation WG hits was saved at training time."""
    gains = []
    for h in HOURS:
        r = rules[str(h)]
        old, new = r["wg_alerts"], r["alerts"]
        if not 0 <= r["wg_hits"] <= r["hits"] <= r["events"] or min(old, new)<=0:
            raise ValueError("Invalid validation support")
        gains.append((r["hits"]*old - r["wg_hits"]*new, old*new))
    return dict(passes=sum(50*n>=d for n, d in gains), best=max(n/d for n, d in gains))


def audit(prior, fitted, stage_sha, selection_sha, evaluation, issued_sha, output):
    plan, _, wg, _ = plans()
    pinned(prior/"issued.json", plan["wt_issued"])
    chosen = pinned(fitted/"selection.json", selection_sha)
    check_series(chosen["identity"], stage_sha, wg)
    issued = pinned(evaluation/"issued.json", issued_sha)
    if issued["selection"] != selection_sha or issued["plan"] != sha256(PLAN) or issued["targets_read"] is not False:
        raise ValueError("Unverified forecast provenance")
    result = dict(selection=selection_sha, issued=issued_sha, validation={}, checks={}, coverage_by_hour={})
    for k in CODES:
        model = chosen["models"][k]
        best = model["best"]
        verified(fitted/k/f"{best['epoch']:02}.pt", best["sha256"])
        result["validation"][k] = dict(epoch=best["epoch"], brier=best["brier"], **validation(model["rules"]))
    groups = defaultdict(list)
    for key, info in issued["sealed"].items():
        a = read_arrays(verified(evaluation/"issued"/(key+".npz"), info["sha256"]))
        if info["split"]=="fresh":
            groups[str(utc(info["date"]).hour)].append(a["supports"])
    for hour, rows in groups.items():
        result["coverage_by_hour"][hour] = dict(issues=len(rows), support=np.concatenate(rows).mean(0).tolist())
    output.mkdir(exist_ok=False)
    with (output/"effects.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split","hours","factor","delta_far","delta_pod","delta_brier"])
        for split in ("fresh", "additional", "reserve", "prior", "archive"):
            path = evaluation/(split+".json")
            row = pinned(path, sha256(path))
            if row["issued"] != issued_sha or tuple(map(int, row["leads"])) != HOURS:
                raise ValueError("Incomplete paired evaluation")
            if split!="fresh":
                prev = prior/(split+".json")
                previous = pinned(prev, WT[split])
                if previous["issued"] != plan["wt_issued"]:
                    raise ValueError("Wrong WT baseline")
            count = 0
            for h, item in row["leads"].items():
                b, a = (item["events"][k] for k in ("wg", "111"))
                if split!="fresh":
                    for metric in ("tp", "fp", "tn", "fn"):
                        if b[metric]!=previous[h]["events"]["wg"][metric]:
                            raise ValueError("Changed WG counts")
                hits, old = a["tp"], b["tp"]
                n, m = hits+a["fp"], old+b["fp"]
                ok = min(n, m, hits+a["fn"])>0 and hits>=old and 50*(hits*m-old*n)>=n*m
                if ok!=item["vs_wg"]["111"]["pass"]:
                    raise ValueError("Incorrect lead decision")
                count += int(ok)
            if count!=row["passes"]["111"]:
                raise ValueError("Incorrect number of passes")
            result["checks"][split] = dict(passes=count, sha256=sha256(path))
            for h, item in {**row["leads"], "all":row["pooled"]}.items():
                for name, effects in item["effects"].items():
                    writer.writerow([split, h, name, effects["far"], effects["pod"], effects["brier"]])
    atomic_json(output/"audit.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("prior", "fitted", "stage_sha", "selection_sha", "evaluation", "issued_sha", "output"):
        parser.add_argument(key, type=str if key.endswith("_sha") else Path)
    audit(**vars(parser.parse_args()))
