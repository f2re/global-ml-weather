"""Post-test diagnosis of frozen low-level scores, no fitting or cut selection."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json
from scripts.dual72_issue import read_panel
from scripts.flow72_validate import revision
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_issue import require_empty


def describe(x, boundary):
    low = x['pa'] > 70000
    candidates = low & ~x['base']
    event = candidates & x['event']
    wrong = candidates & ~x['event'] & (x['expanded'] > boundary)
    if not event.any():
        raise ValueError('No observed low-level misses')
    speed = np.hypot(x['u'], x['v'])
    obs = np.hypot(*x['truth'].T)

    def stats(mask):
        def summary(arr):
            return dict(zip(('min', 'median', 'max'), np.percentile(arr[mask], [0, 50, 100]).tolist()))
        return dict(n=int(mask.sum()), issues=len(np.unique(x['issue'][mask])),
                    pressure_hpa=summary(x['pa']/100), observed_ms=summary(obs),
                    forecast_ms=summary(speed), probability=summary(x['expanded']),
                    mean_speed_error_ms=float((speed-obs)[mask].mean()),
                    within_5ms_of_alert=int((speed[mask] >= 25.).sum()),
                    within_2ms_of_alert=int((speed[mask] >= 28.).sum())) if mask.any() else None

    return dict(low=stats(low), missed=stats(event), incorrect_additions=stats(wrong),
                frozen_boundary=boundary, events_above_boundary=int((x['expanded'][event] > boundary).sum()))


def run(root, digest):
    require_empty(root, 'misses.json')
    decision = pinned(root/'evaluation/decision.json', digest)
    weights, history, policy = (decision[k] for k in ('weights', 'history', 'policy'))
    cuts, _ = read_panel(root, policy, weights, history, 'validation')
    _, x = read_panel(root, decision['issued'], weights, history, 'test', policy)
    data = describe(x, cuts['cuts']['expanded']['lower']['boundary'])
    atomic_json(root/'misses.json', dict(commit=revision(), decision=digest, retrospective_only=True, **data))
    print(data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('digest')
    run(**vars(parser.parse_args()))
