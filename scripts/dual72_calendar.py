"""Frozen DUAL72 historical evaluation windows, including GFS-compatible cycles."""
from datetime import datetime, timedelta, timezone

from scripts.anomaly_train import calendar_check
from scripts.guard72_plan import times as guard
from scripts.guard72_short import times as short
from scripts.layer72_calendar import times as layer
from scripts.layer72_confirm import confirmation
from scripts.rank72_calendar import times as rank
from scripts.season72_history import times as season

GAP = timedelta(hours=108)


def times() -> list[datetime]:
    dates = []
    for year in range(2005, 2023):
        for month in range(1, 13):
            day = 8 if month % 2 else 1
            if year < 2021:
                hour = (0, 9, 12, 21)[(year-2005+month-1) % 4]
            else:
                # Match actual cycle hours, without rounding a 09 or 21 UTC issue.
                hour = 12*((year-2021+month-1) % 2)
            dates.append(datetime(year, month, day, hour, tzinfo=timezone.utc))
    return dates


def calendar(dates, previous) -> list[str]:
    """Check every date against the supplied NET72 history and all earlier cohorts."""
    prior = [*previous, *season(), *guard(), *short(), *rank(), *layer(), *confirmation()]
    expected = times()
    if (dates != expected or len(dates) != 216
            or any(t.utcoffset() != timedelta(0) for t in dates)
            or any(b-a <= GAP for a, b in zip(dates, dates[1:]))
            or any(abs(t-u) <= GAP for t in dates for u in prior)):
        raise ValueError('Incomplete, changed or overlapping DUAL72 calendar')
    for t in dates:
        calendar_check(t, 'train', historical=True)  # Archive bounds only, no fit.
    return [t.isoformat() for t in dates]
