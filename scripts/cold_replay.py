"""Issue a frozen cold/both matrix, seal and diagnose it before paired scoring."""
from argparse import ArgumentParser, Namespace
from pathlib import Path

from global_weather.pipeline.io import read_arrays, sha256, atomic_json
from scripts.cold_attribution import audit
from scripts.stability_trace import main as issue
from scripts.stability_score import run
from scripts.stability_check import compare
from scripts.prepare_qc_retraining import pinned
from scripts.score_wind_extremes import verified

REFERENCE = 'dbe923bf1f1d71ae21689ad0c73768375a98f387f6e802e61e79acec8da0a6d4'
MODES = ('base', 'localized', 'fixed_phi', 'terrain', 'column', 'terrain_column', 'joint')


def replay(training, wp, additional, archive, output, modes=MODES):
    old = pinned(archive/'issued.json', REFERENCE)
    output.mkdir(parents=True, exist_ok=False)
    folder = output/'forecasts'
    arms = ('cold', 'both')
    loaded = issue(Namespace(training=training, wp=wp, output=folder, hours=72, arms=arms, modes=modes))
    receipt = sha256(folder/'issued.json')
    new = pinned(folder/'issued.json', receipt)
    comparison = {}
    for arm in arms:
        name = arm + '_base.npz'
        x, y = (read_arrays(verified(path/name, manifest['files'][name]))['profiles']
                for path, manifest in ((archive, old), (folder, new)))
        comparison[arm] = compare(x, y)
    atomic_json(output/'repeat.json', comparison)
    if any(r['above'] for comparison_arm in comparison.values() for r in comparison_arm.values()):
        raise ValueError('First step did not reproduce')
    audit(folder, output/'attribution.json', receipt, [a+'_'+m for a in arms for m in modes])
    print('Sealed, first step and attribution complete', receipt, flush=True)
    run(training, wp, additional, folder, output/'scores.json', receipt, loaded=loaded, matrix=modes)


if __name__ == '__main__':
    parser = ArgumentParser()
    for key in ('training', 'wp', 'additional', 'archive', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument("--waves", action="store_true")
    args = vars(parser.parse_args())
    if args.pop("waves"):
        args["modes"] = ("base", "joint", "wave48", "wave96")
    replay(**args)
