"""Issue the frozen counterfactual matrix before accessing the evaluation archive."""
from argparse import ArgumentParser, Namespace
from pathlib import Path

from global_weather.pipeline.io import sha256
from scripts.aviation_assimilation import ARMS
from scripts.stability_check import check
from scripts.stability_score import run
from scripts.stability_trace import LEGACY_MODES, main as issue


def replay(training, wp, additional, archive, output):
    output.mkdir(parents=True, exist_ok=False)
    folder = output / 'forecasts'
    # Reuse the already authenticated objects so scoring does not instantiate
    # another model. The source manifests are verified again after scoring.
    loaded = issue(Namespace(training=training, wp=wp, output=folder, hours=72,
                             arms=ARMS, modes=LEGACY_MODES))
    receipt = sha256(folder / 'issued.json')
    check(folder, archive, output / 'first-step.json')
    print('First step within tolerance, scoring receipt', receipt, flush=True)
    run(training, wp, additional, folder, output / 'scores.json', receipt, loaded=loaded)


if __name__ == '__main__':
    parser = ArgumentParser()
    for label in ('training', 'wp', 'additional', 'archive', 'output'):
        parser.add_argument(label, type=Path)
    replay(**vars(parser.parse_args()))
