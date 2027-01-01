"""Second IGRA snapshot for retrospective scoring only. Never add it to training."""
import argparse
from pathlib import Path

from global_weather.pipeline.io import atomic_json, sha256
from global_weather.providers.http import download
from global_weather.providers.igra import BASE, FORMAT_URL

SITES = ('USM00072249', 'USM00072469', 'USM00070273', 'AUM00011035', 'JAM00047646', 'USM00091165')


def fetch(dest, network):
    dest.mkdir(exist_ok=False)
    # Current-year files only. Allow a single attempt per station including failures.
    # 6 x (4.5 MB + 256 KiB) plus format fits the remaining 32 MB reservation.
    fmt = download(FORMAT_URL, dest/'format.txt', network=network, max_bytes=200000)
    receipts, absent = {}, {}
    for site in SITES:
        try:
            receipts[site] = download(BASE+f"data/data-y2d/{site}-data-beg2026.txt.zip", dest/(site+'.zip'),
                                      network=network, max_bytes=4500000, attempts=1)
        except ValueError as e:
            absent[site] = str(e.__cause__ or e)
        print(site, receipts.get(site, {}).get('bytes'), absent.get(site), flush=True)
    if not receipts:
        raise RuntimeError('No additional IGRA observations')
    atomic_json(dest/'index.json', dict(sources=receipts, absent=absent, format=fmt))
    print(sha256(dest/'index.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dest', type=Path)
    p.add_argument('--network', action='store_true', required=True)
    fetch(**vars(p.parse_args()))
