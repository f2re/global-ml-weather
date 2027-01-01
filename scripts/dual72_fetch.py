"""Bounded verification-only download. Never call this from training."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.observations import utc
from global_weather.pipeline.io import read_json
from scripts.gfs_subset import main

PLAN = Path('experiments/measured-profile-scale/dual72.json')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    dates = [utc(s) for s in read_json(PLAN)['gfs']]
    if len(set(dates)) != 4 or any(t.hour not in (0, 12) or t.year != 2022 for t in dates):
        raise ValueError('Expected four fixed 2022 cycles')
    main(parser.parse_args().folder, plan=PLAN, cycles=dates)
