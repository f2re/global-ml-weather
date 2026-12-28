"""Validation-only feasibility of a scalar cutoff at each WG recall level."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from global_weather.observation_data import ObservationDataset
from global_weather.pipeline.io import atomic_json
from scripts.evaluate_qc_retraining import SURFACE_SHA
from scripts.prepare_qc_retraining import pinned
from scripts.prepare_wind_tail import parents
from scripts.score_wind_reliability import load_network
from scripts.train_wind_reliability import LEADS, station_context
from scripts.train_wind_tail import examples, normalise, restore


def frontier(prob, truth, baseline, cutoff):
    if (truth.dtype != bool or truth.ndim != 1 or baseline.shape != truth.shape or prob.shape != truth.shape
            or not (truth.any() and (~truth).any()) or not 0 <= cutoff <= 1 or
            any(not ((p >= 0) & (p <= 1)).all() for p in (prob, baseline))):
        raise ValueError("Missing support or invalid probability")
    alarms = baseline.astype(float) >= cutoff
    minimum = int((truth & alarms).sum())
    if not minimum:
        raise ValueError("WG has no hits on validation")
    far = 1 - minimum/int(alarms.sum())
    idx = np.argsort(-prob, kind="stable")
    n = np.arange(1, len(truth)+1)
    hits = truth[idx].cumsum()
    ends = np.r_[prob[idx][1:] != prob[idx][:-1], True]
    candidate_far = 1 - hits/n
    eligible = ends & (hits >= minimum)
    best = float(candidate_far[eligible].min())
    # Integer comparisons prevent rounding a tiny miss to the goal.
    goal = ends & (50*hits*alarms.sum() >= n*(50*minimum + alarms.sum()))
    return dict(n=len(truth), positives=int(truth.sum()), wg_hits=minimum, wg_far=far,
                min_far=best, possible=bool((goal & eligible).any()),
                max_hits_at_goal=int(hits[goal].max()) if goal.any() else None)


def diagnose(run, previous, controls, training, data_path, fitted, digest, output):
    torch.set_num_threads(4)
    _, wg, wr = parents()
    chosen = pinned(fitted/"selection.json", digest)
    head, ctx = restore(fitted, chosen)
    meta = pinned(controls/"controls.json", wg["controls"])
    net, norm = load_network(training, pinned(training/"selection.json", wg["selection"]))
    pinned(data_path/"dataset.json", SURFACE_SHA)
    data = ObservationDataset(data_path)
    climate, limits = station_context(run, previous, wr)
    x, offset, y, m, base, lead = examples(data, climate, limits, net, norm, ctx, controls, meta)
    with torch.inference_mode():
        p = head(torch.from_numpy(normalise(x, ctx)).float(), torch.from_numpy(offset))[:, 0].sigmoid().numpy()
    result = {}
    for hour in LEADS:
        keep = (lead == hour) & m[:, 0]
        target = y[keep, 0].astype(bool)
        rule = chosen["rules"][str(hour)]
        trial = p[keep]
        if not np.isclose((trial[target].astype(float) >= rule["raw_cut"]).mean(), rule["raw_pod"]):
            raise ValueError("Validation predictions differ")
        result[str(hour)] = {name: frontier(value, target, base[keep], rule["wg_cut"])
                             for name, value in (("raw", trial), ("wg", base[keep]))}
    atomic_json(output, dict(validation=result, selection=digest, test_accessed=False, scientific_acceptance=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "previous", "controls", "training", "data_path", "fitted", "digest", "output"):
        parser.add_argument(key, type=str if key == "digest" else Path)
    diagnose(**vars(parser.parse_args()))
