"""Paired AV20U diagnostic. A two-year fit repeats its data to match optimizer steps."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.aviation_profile_history import CHANNELS, LEADS, align, artifact, scores, sources


def paired(root, long, recent, out):
    manifests = [read_json(p/"issued.json") for p in (long, recent)]
    blocks = []
    for i, x, ref in sources(root, read_json(root/"manifest.json"), "test"):
        a, b = [artifact(p, m["files"][str(i)]) for p,m in zip((long,recent),manifests)]
        if any(not np.array_equal(a[k], b[k]) for k in ("time","coord","leads")):
            raise ValueError("Unmatched forecast rows")
        target, dt = align(x,artifact(root,ref))
        blocks.append((target,a["pred"],b["pred"],dt))
    y, p, q, dt = map(np.concatenate,zip(*blocks))
    rows = {}
    for h, lead in enumerate(LEADS):
        rows[str(lead)] = {}
        for j, name in enumerate(CHANNELS):
            idx = (slice(None),h,slice(None),j)
            r = scores(y[idx],p[idx],q[idx],np.full_like(y[idx],np.nan),dt[:,h])
            if not r["n"]:
                raise ValueError("Empty comparison")
            rows[str(lead)][name] = dict(n=r["n"],long_rmse=r["rmse"],recent_rmse=r["persistence"])
    atomic_json(out,dict(issued=[sha256(p/"issued.json") for p in (long,recent)],paired=rows,
                         retrospective=True,scientific_acceptance=False))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("root","long","recent","out"):
        cli.add_argument(k,type=Path)
    paired(**vars(cli.parse_args()))
