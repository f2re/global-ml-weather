"""Find the maximum-gap seasonal windows in the frozen 2026 calendar."""
from scripts import high72_calendar as high
from scripts.alert_metrics import SEASONS
from scripts.grid72_fresh import PLAN as LATE, GUARD, HOUR, read_json, utc
from global_weather.pipeline.io import atomic_json
from pathlib import Path


def history():
    starts = set().union(*high.history().values())
    for path in (high.PREVIOUS, high.PLAN, LATE):
        starts.update(map(utc, read_json(path)['issues']))
    if len(starts) != 202:
        raise ValueError('Changed prior calendar')
    return sorted(starts)


def candidates():
    old = history()
    first = utc('2026-01-01T00:00:00Z')
    options = {k: [] for k in SEASONS}
    for i in range(359 * 4):
        t = first + 6*i*HOUR
        gap = min(abs(t-s) for s in old)
        if gap > GUARD:
            season = next(k for k, months in SEASONS.items() if t.month in months)
            options[season].append((t, gap/HOUR))
    return {k: max(rows, key=lambda row: row[1]) for k, rows in options.items() if rows}


if __name__ == '__main__':
    import sys
    dates = {k: [t.isoformat(), h] for k, (t, h) in candidates().items()}
    print('Fresh opportunities', dates)
    atomic_json(Path(sys.argv[1])/'calendar.json', dict(prior=202, guard_hours=108, dates=dates))
