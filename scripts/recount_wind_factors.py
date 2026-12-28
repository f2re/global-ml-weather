"""Reconstruct fresh WF wind tables directly from hourly observations and sealed arrays."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.observation_data import ObservationDataset
from global_weather.pipeline.io import atomic_json, read_arrays
from global_weather.wind_factors import CODES
from scripts.prepare_qc_retraining import HOUR, START, pinned
from scripts.score_wind_extremes import verified
from scripts.stage_wind_factors import plans, schedule, tag
from scripts.train_wind_reliability import station_context


def cells(uv, ok, threshold, probability, cut):
    truth = np.hypot(*uv[ok].astype(float).T) > threshold[ok]
    alarm = probability[ok].astype(float) >= cut
    return np.bincount(2*truth+alarm, minlength=4)


def recount(run, previous, additional, fitted, evaluation, output):
    plan, _, _, wr = plans()
    chosen = pinned(fitted/"selection.json", "2221c8e9e8327f4ebd62510c50c5e20491f62b0ce923ca0e01354d27bbdbf01a")
    receipt = pinned(evaluation/"issued.json", "505b021f9d5c5622b672859d016c1f8f5a8965f45e64833bab5fd9ec45bbc655")
    scores = pinned(evaluation/"fresh.json", "bb373f54ef2c655c1d32e1088caa03fabe4e76839070e13b120de0e6feb33b73")
    source = pinned(additional/"controls.json", plan["additional"])
    pinned(additional/"surface/dataset.json", source["surface"])
    data = ObservationDataset(additional/"surface")
    climate, limits = station_context(run, previous, wr)
    counts = {k:np.zeros((24, 4), dtype=np.int64) for k in ("wg", *CODES)}
    for t in schedule():
        info = receipt["sealed"][tag(t)]
        if info["date"]!=t.isoformat() or info["split"]!="fresh":
            raise ValueError("Wrong issue")
        a = read_arrays(verified(evaluation/"issued"/(tag(t)+".npz"), info["sha256"]))
        origin = (t-START)//HOUR
        available = np.zeros(len(data.latlon), bool)
        for h in range(origin-11, origin+1):
            received = data.available[h, :, 2:4] <= origin*3600
            available |= (data.mask[h, :, 2:4] & received).all(1)
        for j, h in enumerate(range(3, 73, 3)):
            m = (t+h*HOUR).month-1
            threshold = limits[m, :, 2]
            ok = available & np.isfinite(threshold) & data.mask[origin+h, :, 2:4].all(1)
            ok &= (climate.monthly_counts[m, :, 2:4]>0).all(1)
            uv = data.values[origin+h, :, 2:4]
            for k, table in counts.items():
                rule = chosen["models"]["111" if k=="wg" else k]["rules"][str(h)]
                p, cut = (a["wg"][j], rule["wg_cut"]) if k=="wg" else (a["p"+k][j, :, 0], rule["cut"])
                table[j] += cells(uv, ok, threshold, p, cut)
    for k, table in counts.items():
        for j, row in enumerate(table):
            expected = scores["leads"][str(3*(j+1))]["events"][k]
            if not np.array_equal(row, [expected[field] for field in ("tn", "fp", "fn", "tp")]):
                raise ValueError(f"Mismatch {k} at +{3*(j+1)} h")
    atomic_json(output, dict(issues=len(schedule()), order=["tn","fp","fn","tp"],
                             counts={k:table.tolist() for k, table in counts.items()}))
    print("matched", len(counts)*24, "tables", counts["wg"].sum(), "pairs")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "previous", "additional", "fitted", "evaluation", "output"):
        parser.add_argument(key, type=Path)
    recount(**vars(parser.parse_args()))
