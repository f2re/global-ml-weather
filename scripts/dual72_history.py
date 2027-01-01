"""Split the registered historical releases before reading target winds."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.observations import utc
from global_weather.pipeline.io import read_json, sha256
from scripts.dual72_calendar import calendar, times
from scripts.dual72_fetch import PLAN
from scripts.guard72_history import HISTORY, _prepare
from scripts.prepare_qc_retraining import pinned
from scripts.season72_history import times as previous


def dates(split):
    start, end = {'train': (2005, 2012), 'validation': (2013, 2016), 'test': (2017, 2022)}[split]
    return [t for t in times() if start <= t.year <= end]


def tags():
    return dict(dual72=sha256(PLAN), splits={k: [t.isoformat() for t in dates(k)]
                                           for k in ('train', 'validation', 'test')})


def windows(work, digest, split):
    meta = pinned(work/'samples/index.json', digest)
    names = calendar([utc(r['issue']) for r in meta['windows']], previous())
    if (meta['test_read'] is not False or meta['history'] != HISTORY
            or meta['archives'] != sha256(work/'archives.json')
            or any(meta[k] != v for k, v in tags().items())):
        raise ValueError('Changed historical partition')
    by_name = dict(zip(names, meta['windows'], strict=True))
    result = [by_name[t.isoformat()] for t in dates(split)]
    if any(w['targets'] > (12000 if split == 'train' else 4000) for w in result):
        raise ValueError('Invalid oversampling')
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('work', 'net', 'old', 'train', 'wp', 'add', 'axis', 'inventory'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--stage', choices=('archives', 'samples'), required=True)
    parser.add_argument('--seal')
    if not set(read_json(PLAN)['gfs']) <= set(tags()['splits']['test']):
        raise ValueError('GFS declared outside test')
    _prepare(**vars(parser.parse_args()), dates=times(), check_dates=calendar, tags=tags(),
             extra_lower={t.isoformat(): 4000 for t in dates('train')})
