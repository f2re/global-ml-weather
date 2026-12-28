"""Bounded 2005-2022 historical panel. Reuse the one AV20 ledger and archive lock."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
import shutil
import threading
from urllib.error import URLError, HTTPError

from global_weather.pipeline.io import read_json
from global_weather.providers.ghcnh import station_url
from scripts.aviation_archive import checked, AXIS
from scripts.aviation_archive_fetch import acquire, balance, fetch, GIB, MAX_DISK, MAX_SOURCE, YEARS

# Two IGRA identifiers and ten stations spread across regions with coverage in 2023–24 train.
PANEL = ("CHM00050527","NZM00093817","USW00026617","NZM00093887","NOM00001108","NZM00093173",
         "USW00026451","USW00004869","FIM00002939","NEM00091825","USW00014604","ASM00094273")


class Ledger:
    """Serialize complete JSON lines across workers under one process lock."""
    def __init__(self, fp):
        self.fp = fp
        self.lock = threading.Lock()

    def write(self, text):
        with self.lock:
            self.fp.write(text)
            self.fp.flush()

    def flush(self):
        with self.lock:
            self.fp.flush()

    def fileno(self):
        return self.fp.fileno()


def collect(root, digest, cache, network, stations=PANEL):
    parent = read_json(checked(root/"manifest.json", digest))
    if (not network or parent["station_axis_sha256"] != AXIS or not set(stations)<=set(parent["stations"])
            or len(set(stations)) != len(stations) or not (cache/"requests.jsonl").is_file()
            or any(p.is_symlink() for p in (cache,*cache.parents,*cache.iterdir()))):
        raise ValueError("Need approved network, known sites and existing safe ledger")
    ledger = cache/"requests.jsonl"
    with ledger.open("a+",encoding="utf-8") as fp:
        flock(fp,LOCK_EX|LOCK_NB)
        log = Ledger(fp)
        _,absent = balance(fp)
        queue = [(f"GHCNh_{s}_{y}.psv", station_url(s,y)) for y in YEARS for s in stations]
        todo = [(n,u) for n,u in queue if n not in absent and not (cache/(n+".gz")).exists()]

        def obtain(item):
            name,url = item
            try:
                return acquire(cache,name,url,log,MAX_SOURCE)
            except HTTPError:
                raise
            except (URLError, TimeoutError, ConnectionError) as exc:
                print("reserved but unavailable", name, type(exc).__name__,flush=True)
                return None

        with ThreadPoolExecutor(max_workers=6) as pool:
            done = 0
            while todo:
                batch, todo = todo[:6],todo[6:]
                spent,_ = balance(fp)
                room = MAX_DISK - sum(p.stat().st_size for p in cache.iterdir()) - 32*1024**2
                if (len(batch)*MAX_SOURCE > min(24*GIB-spent,room)
                        or shutil.disk_usage(cache).free < 3*GIB):
                    break
                done += sum(r is not None for r in pool.map(obtain,batch))
                print("files",done,"pending",len(todo),"charged",balance(fp)[0],flush=True)
    fetch(root,digest,cache,network=False,max_bytes=24*GIB)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("digest")
    cli.add_argument("cache",type=Path)
    cli.add_argument("--network",action="store_true")
    collect(**vars(cli.parse_args()))
