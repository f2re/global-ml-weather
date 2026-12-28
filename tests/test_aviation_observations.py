"""Synthetic GHCNh edge cases for AV20."""
from collections import Counter
import csv
import gzip
import hashlib

import pytest

from global_weather.aviation_observations import CHANNELS, DURATIONS, decode, indices
from global_weather.pipeline.io import atomic_json, sha256
from scripts.prepare_aviation_observations import START, HOUR, file_hash, station_hourly


def report(**values):
    fields, row = [], []
    for key, value in values.items():
        fields.extend([key+s for s in ("", "_Measurement_Code", "_Quality_Code", "_Report_Type",
                                      "_Source_Code", "_Source_Station_ID")])
        group = ["","","1","FM15","223","ICAO-ZZZZ"]
        v = value if isinstance(value,tuple) else (value,)
        group[:len(v)] = v
        row.extend(group)
    return fields, row


def parse(**values):
    keys, row = report(**values)
    counts = Counter()
    obs = decode(row, indices(keys), counts)
    return {CHANNELS[i]:v for i,v in obs.items()}, counts


def test_cloud_not_ceiling():
    labels, counts = parse(sky_condition_baseht="300", ceiling_height="900",
                           sky_cover_layer_1="SCT:03", sky_condition=("07;;03","","1;1"))
    assert labels == {"cloud_base_m":300, "cloud_cover_okta":7}
    assert counts["unconfirmed_ceiling"] == 1
    assert parse(ceiling_height="900", sky_cover_summation_2="BKN:07;")[0] == {"ceiling_m":900}
    assert not parse(ceiling_height="22000", sky_condition="09;;", sky_condition_baseht="99999")[0]


def test_censored_report_and_trace_are_not_numeric_targets():
    labels, counts = parse(visibility=("9.999","P"), precipitation=("0.0","T"),
                           precipitation_3_hour="0", precipitation_6_hour="6.5")
    assert labels == {"precipitation_3h_mm":0., "precipitation_6h_mm":6.5}
    assert counts["trace_precipitation"] == counts["censored_or_flagged_visibility"] == 1
    assert DURATIONS[3:6] == (1,3,6)
    assert not parse(visibility="16.093")[0]
    assert parse(visibility=("1.5","P"), wind_gust="25")[0] == {"visibility_m":1500., "gust_ms":25.}


def test_weather_needs_explicit_negative_and_current_observations():
    assert not parse(pres_wx_AW1="", REM="METAR ZZZZ 010000Z RMK CAVOK")[0]
    assert not parse(pres_wx_MW1="RA:21", pres_wx_MW2="DRSN:36", pres_wx_MW3="VCTS:17")[0]
    assert parse(REM="METAR ZZZZ 010000Z CAVOK")[0] == dict.fromkeys(CHANNELS[8:],0.)
    assert parse(pres_wx_AU1="-FZRA:02", pres_wx_MW2="TSGR:99")[0] == {
        "thunderstorm":1, "hail":1, "freezing_precip":1, "rain":1}
    assert not parse(pres_wx_AU1="FG:02", REM="METAR ZZZZ 010000Z CAVOK")[0]


def test_reject_failed_qc_independently():
    labels, _ = parse(visibility=("1","","3"), wind_gust=("4","","1;0"), precipitation="0")
    assert labels == {"precipitation_1h_mm":0}
    with pytest.raises(ValueError):
        indices(["visibility"])


def test_station_time_bins_and_conflict(tmp_path):
    path = tmp_path/"station.psv"
    station = dict(id="ABC",latitude=0.,longitude=3.)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream,delimiter="|")
        writer.writerow(["STATION","DATE","LATITUDE","LONGITUDE",*report(visibility="")[0]])
        for minute,value in [("01:10","0.4"),("01:30","0.6"),("02:30","1.2"),("02:30","1")]:
            writer.writerow(["ABC",f"2023-01-01T{minute}:00",0,3,*report(visibility=value)[1]])
    src = dict(path=str(path),sha256=sha256(path))
    atomic_json(str(path)+".receipt.json",dict(**src,acquired_at="2023-02-01T00:00:00Z"))
    task = station,[(2023,src)],START,START+4*HOUR
    x, at, counts = station_hourly(task)
    assert x[2,2] == 600 and at[2,2] == 9000
    assert at[3,2] == 0 and counts["duplicate_conflict"] == 1
    path.write_text("changed")
    with pytest.raises(ValueError):
        station_hourly(task)


def test_gzip_identity(tmp_path):
    content = b"GHCNh"
    path = tmp_path/"x.psv.gz"
    path.write_bytes(gzip.compress(content))
    assert file_hash(path) == hashlib.sha256(content).hexdigest()
