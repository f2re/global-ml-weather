"""Read-only checks on finished acquisition receipts, without reading temporary downloads."""
from argparse import ArgumentParser
from pathlib import Path

from global_weather.pipeline.io import atomic_json, sha256
from global_weather.providers.ghcnh import station_url
from scripts.aviation_archive_fetch import cached, YEARS
from scripts.aviation_archive_station import decode_year
from scripts.aviation_panel_inputs import station_axis


def check(axis,cache,year,output):
    if year not in YEARS:
        raise ValueError("Only historical extension")
    stations = station_axis(axis)
    files = {}
    for site in stations:
        code = site["id"]
        name = f"GHCNh_{code}_{year}.psv"
        path = cache/(name+".gz")
        if Path(str(path)+".receipt.json").exists():
            item = cached(path,station_url(code,year))
            files[name] = dict(item,year=year,station=code,path=str(path))
    _,mask,_,qc = decode_year(stations,files,year,workers=6)
    rows = [dict(id=s["id"],native=int(mask[:,i,:6].sum()),aviation=int(mask[:,i,6:].sum()))
            for i,s in enumerate(stations)]
    atomic_json(output,dict(year=year,stations=rows,files=list(files),qc=qc))
    print("snapshot",year,len(files),rows,sha256(output))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("axis","cache","year","output"):
        cli.add_argument(key,type=int if key=="year" else Path)
    check(**vars(cli.parse_args()))
