"""Reported station quantities in NOAA GHCNh v1 PSV. No inferred clear skies or dry hours."""
import re

from .providers.ghcnh import QC_COMMON, QC_ISD, qc_good

CHANNELS = ("cloud_base_m", "ceiling_m", "visibility_m", "precipitation_1h_mm",
            "precipitation_3h_mm", "precipitation_6h_mm", "cloud_cover_okta", "gust_ms",
            "fog", "rain", "snow", "thunderstorm", "freezing_precip", "hail", "dust", "haze")
UNITS = ("m", "m", "m", "mm", "mm", "mm", "okta", "m s-1") + ("1",)*8
DURATIONS = (0, 0, 0, 1, 3, 6) + (0,)*10
WX = tuple(f"pres_wx_{kind}{i}" for kind in ("MW", "AW", "AU") for i in range(1,4))
COVER = tuple(f"sky_cover_{kind}_{i}" for kind in ("layer", "summation") for i in range(1,5))
PRECIP = ("precipitation", "precipitation_3_hour", "precipitation_6_hour")
FIELDS = ("sky_condition_baseht", "ceiling_height", "visibility", *PRECIP, "sky_condition",
          "wind_gust", *WX, *COVER, "REM")
SOURCES = QC_COMMON | QC_ISD
_SUFFIX = ("", "_Measurement_Code", "_Quality_Code", "_Report_Type", "_Source_Code", "_Source_Station_ID")
_CLEAR = re.compile(r"\bCAVOK\b")
_TOKEN = re.compile(r"(?:MI|BC|PR|TS|SH|FZ)?(?:RA|SN|DZ|SG|IC|PL|GR|GS|UP|FG|DU|SA|HZ|BR|FU|VA|SS|DS|SQ|FC|PO|TS)+")
_VIS_LIMITS = {9.999, 16.093, 16.094, 99.999}


def indices(names):
    """Require complete QC metadata for each represented field, allow missing channels."""
    pos = {n:i for i,n in enumerate(names)}
    if len(pos) != len(names):
        raise ValueError("Duplicate PSV columns")
    result = {}
    for key in FIELDS:
        if key not in pos:
            continue
        i = pos[key]
        if list(names[i:i+6]) != [key+s for s in _SUFFIX]:
            raise ValueError(f"Missing or reordered QC fields for {key}")
        result[key] = i
    if not result:
        raise ValueError("No aviation observations in PSV")
    return result


def _number(raw, upper, counts):
    try:
        value = float(raw)
        if 0 <= value <= upper:
            return value
    except ValueError:
        pass
    counts["outside_numeric_range"] += 1
    return None


def _events(reports, cavok, counts):
    """Explicit current phenomena only. A missing weather field never implies absence."""
    found = set()
    clear = cavok
    for k in WX:
        if k not in reports:
            continue
        tag, _, code = reports[k][0].partition(":")
        if k.startswith("pres_wx_MW") and code in {"00","01","02","03"}:
            clear = True
            continue
        tag = tag.lstrip("+-")
        # Previous hour or vicinity, drifting/blowing snow and unresolved tags are not snowfall.
        if (k.startswith("pres_wx_MW") and code.isdigit() and 20 <= int(code) <= 29
                or not _TOKEN.fullmatch(tag)):
            counts["unresolved_or_noncurrent_weather"] += 1
            continue
        if "FG" in tag:
            found.add(8)
        if "RA" in tag:
            found.add(9)
        if "SN" in tag:
            found.add(10)
        if "TS" in tag:
            found.add(11)
        if "FZRA" in tag or "FZDZ" in tag:
            found.add(12)
        if "GR" in tag:
            found.add(13)
        if any(t in tag for t in ("DU","DS","SS")):
            found.add(14)
        if "HZ" in tag:
            found.add(15)
    if clear and found:
        counts["conflicting_weather"] += 1
        return {}
    return dict.fromkeys(range(8,16), 0.) if clear else dict.fromkeys(found, 1.)


def decode(row, positions, counts):
    """Map exact reports to channel indices. Bounds and traces never become numeric targets."""
    good = {}
    for key, i in positions.items():
        if not row[i]:
            continue
        x, measurement, quality, report, source, station = row[i:i+6]
        if key == "sky_condition":
            quality = quality.split(";")[0]
        if (not station or source not in SOURCES or not qc_good(quality, source)
                or measurement in {"E","D","I"}):
            counts["qc_or_source_rejected_"+key] += 1
            continue
        good[key] = (x, measurement, report, source, station)
    rem = good.get("REM")
    cavok = bool(rem and rem[2] in {"FM15","FM16"} and _CLEAR.search(
        re.split(r"\b(?:RMK|TEMPO|BECMG|PROB[34]0)\b", rem[0], 1)[0]))
    out = _events(good, cavok, counts)
    for i, key in enumerate(FIELDS[:8]):
        if key not in good:
            continue
        raw, method, report, source, station = good[key]
        if i == 6:
            # N (total octas) is the first item. Nh describes only the lower layers.
            raw = raw.split(";")[0]
            if not raw:
                continue
        if key in PRECIP and method:
            counts["trace_"+key if method == "T" else "flagged_"+key] += 1
            continue
        value = _number(raw, (21999,22000,100,500,1000,1500,8,150)[i], counts)
        if value is None:
            continue
        if i == 1:
            # 22000 is unlimited. Some feeds report SCT as a ceiling. Require an
            # actual broken/overcast layer in the same report for finite ceilings.
            if value == 22000:
                counts["unlimited_ceiling"] += 1
                continue
            if not any(k in good and good[k][2:] == (report, source, station)
                       and good[k][0].startswith(("BKN:","OVC:")) for k in COVER):
                counts["unconfirmed_ceiling"] += 1
                continue
        if i == 2:
            if cavok or value in _VIS_LIMITS or method not in {"","N","P"}:
                counts["censored_or_flagged_visibility"] += 1
                continue
            value *= 1000
        if i == 6 and not value.is_integer():
            continue
        out[i] = value
    return out
