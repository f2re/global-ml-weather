"""Audit the 2026 source transition separately from weather quality. No new admission rules."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from global_weather.aviation_observations import indices
from global_weather.pipeline.io import atomic_json
from global_weather.providers.ghcnh import qc_good
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified
from scripts.stage_aviation import OBS
from scripts.train_aviation import observations


def raw(source):
    path = verified(Path(source["path"]),source["sha256"])
    count = Counter()
    with path.open(encoding="utf-8-sig",newline="") as stream:
        reader = csv.reader(stream,delimiter="|")
        header = next(reader)
        pos = indices(header)
        day = header.index("DATE")
        for r in reader:
            if len(header)!=len(r) or not "2026-01" <= r[day][:7] <= "2026-09":
                continue
            part = "jan_mar" if r[day][:7] <= "2026-03" else "apr_sep"
            for key in ("visibility","ceiling_height","precipitation"):
                if key not in pos or not r[pos[key]]:
                    continue
                i = pos[key]
                flag,code = r[i+2],r[i+4]
                count[(part,key,code,bool(flag),qc_good(flag,code))] += 1
    return count


def audit(ingest, stage, evaluation, output):
    m = pinned(stage/"stage.json","ca97fd72f15be10289d3e9b41ea6ab64d32db19e0f2dbd459e97168570e3fa9c")
    a = pinned(ingest/"dataset.json",OBS)
    receipt = pinned(evaluation/"issued.json","8b325f7638e38fe319e2f6bd05066b50df78a5aff29a7c524aabbc97ca592115")
    path = "aviation.npy"
    n = len(m["stations"])
    dates = m["samples"]["fresh"]["issues"]
    shape = (len(dates),n,len(m["leads"]),len(m["channels"]))
    supported = np.isfinite(np.load(verified(evaluation/path,receipt["files"][path]),allow_pickle=False)).reshape(shape)
    ok = observations(stage,m,"fresh")[1].numpy().reshape(shape) & supported
    channels = {k:dict(issues=int(ok[...,i].any((1,2)).sum()),stations=int(ok[...,i].any((0,2)).sum()),
                       issued_stations=int(supported[...,i].any((0,2)).sum()),
                       pairs_by_issue=dict(zip(dates,ok[...,i].sum((1,2)).tolist())))
                for i,k in enumerate(m["channels"])}
    counts = Counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for item in pool.map(raw,[s for s in a["sources"] if s["path"].endswith("_2026.psv")]):
            counts.update(item)
    result = [dict(period=p,field=k,source=s,has_quality=f,provider_qc=q,reports=v)
              for (p,k,s,f,q),v in counts.most_common()]
    atomic_json(output,dict(raw_before_other_filters=result,common=channels,scientific_acceptance=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("ingest","stage","evaluation","output"):
        parser.add_argument(key,type=Path)
    audit(**vars(parser.parse_args()))
