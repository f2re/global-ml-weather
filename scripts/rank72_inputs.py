"""Export only the initial states from historical joint containers for RANK72."""
from argparse import ArgumentParser
from pathlib import Path

import torch

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, local_path, read_json, sha256
from scripts.anomaly_train import load
from scripts.flow72_validate import revision
from scripts.prepare_qc_retraining import pinned
from scripts.rank72_calendar import PLAN
from scripts.stable72_fit_risk import partitions
from scripts.stable72_train import PLAN as STABLE


def run(work, net, stable):
    plan = read_json(PLAN)
    cfg = pinned(STABLE, plan['stable_plan'])
    meta = pinned(net/'cache/manifest.json', cfg['cache'])
    lock = pinned(stable/'fit/selected.json', plan['choice'])
    out = work/'states'
    out.mkdir()
    samples = []
    for split, windows in partitions(meta, lock).items():
        for i, w in enumerate(windows):
            analysis, _ = load(local_path(net/'cache', w['file']), w['digest'])
            if utc(analysis['issue']) != utc(w['issue']):
                raise ValueError('Wrong initial issue')
            name = f'{split}-{i:03}.pt'
            with (out/name).open('xb') as f:
                torch.save(analysis, f)
            samples.append(dict(issue=w['issue'], split=split, file=name, parent=w['digest'],
                                digest=sha256(out/name)))
    atomic_json(out/'index.json', dict(commit=revision(), plan=sha256(PLAN), cache=cfg['cache'],
                                       labels_exported=False, samples=samples))
    print('States', sha256(out/'index.json'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('work', 'net', 'stable'):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
