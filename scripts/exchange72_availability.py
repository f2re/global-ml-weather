"""Account for station attrition before the frozen wind analysis, without target access."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.energy_issuance import stamp
from scripts.exchange72_calendar import PLAN, schedule
from scripts.flow72_inputs import surface_history
from scripts.prepare_qc_retraining import pinned


def coverage(mask, used):
    """Count distinct sites sequentially. The final gate in station_wind_analysis is norm support."""
    if mask.ndim != 3 or mask.shape[0::2] != (12, 6) or mask.dtype != np.bool_:
        raise ValueError('Unexpected station masks')
    wind = mask[..., 2:4].all(-1)
    pressure = mask[..., 4]
    both = wind & pressure
    any_data = int(mask.any(axis=(0, 2)).sum())
    uv = int(wind.any(0).sum())
    valid = int(both.any(0).sum())
    different_time = int((wind.any(0) & pressure.any(0) & ~both.any(0)).sum())
    if type(used) is not int or not 0 <= used <= valid:
        raise ValueError('Inconsistent station wind support')
    return dict(any_data=any_data, paired_uv=uv, same_hour_uv_ps=valid, eligible=used,
                excluded=dict(no_uv=any_data-uv, no_pressure=uv-valid-different_time,
                              different_hour=different_time, missing_wind_norm=valid-used))


def run(root, initial):
    out = root/'availability.json'
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    a = pinned(root/'initial/index.json', initial)
    s = pinned(root/'surface/index.json', a['surface'])
    dates, _ = schedule(read_json(PLAN))
    if a['test_read'] is not False or a['plan'] != sha256(PLAN):
        raise ValueError('Unexpected analysis provenance')
    windows = {}
    for t in dates:
        key = stamp(t, 'both')
        item = a['cases'][key]
        _, mask = surface_history(root, s, t)
        counts = coverage(mask, item['updates']['stations'])
        if (mask.sum() != item['station_values']
                or s['coverage'][t.strftime('%Y%m%dT%H.npz')]['sites'] != counts['any_data']):
            raise ValueError('Inconsistent analysis and GHCNh counts')
        windows[key] = counts
    atomic_json(out, dict(initial=initial, surface=a['surface'], windows=windows,
                          basis='Distinct sites in 12 hourly bins. Last exclusion inferred from recorded eligibility.'))
    print('Availability', sha256(out))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('initial')
    run(**vars(parser.parse_args()))
