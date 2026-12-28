"""Synthetic GRIB2 only. No archive or operational forecast qualification."""
import json
from datetime import datetime, timezone

import numpy as np
import pytest

from scripts.alert_gfs import digest, predict

ISSUE = datetime(2026, 1, 5, tzinfo=timezone.utc)


def cycle(root, **overrides):
    ec = pytest.importorskip('eccodes')
    files = []
    for lead in (3, 6):
        path = root/f'f{lead}.grib2'
        with path.open('wb') as stream:
            for pressure in (100000, 25000):
                for number in (2, 3):
                    h = ec.codes_grib_new_from_samples('regular_ll_pl_grib2')
                    try:
                        keys = dict(centre=7, subCentre=0, generatingProcessIdentifier=96,
                                    productionStatusOfProcessedData=0, typeOfGeneratingProcess=2,
                                    dataDate=20260105, dataTime=0, forecastTime=lead, Ni=4, Nj=3,
                                    latitudeOfFirstGridPointInDegrees=90, latitudeOfLastGridPointInDegrees=-90,
                                    longitudeOfFirstGridPointInDegrees=0, longitudeOfLastGridPointInDegrees=270,
                                    iDirectionIncrementInDegrees=90, jDirectionIncrementInDegrees=90,
                                    parameterCategory=2, parameterNumber=number,
                                    scaledValueOfFirstFixedSurface=pressure, uvRelativeToGrid=0)
                        keys.update(overrides)
                        for key, value in keys.items():
                            ec.codes_set(h, key, value)
                        values = np.full(12, float(lead+(pressure == 25000)*10+(number == 3)))
                        if number == 3:
                            ec.codes_set_long(h, 'bitmapPresent', 1)
                            values[5] = ec.codes_get_double(h, 'missingValue')
                        ec.codes_set_values(h, values)
                        ec.codes_write(h, stream)
                    finally:
                        ec.codes_release(h)
        files.append(dict(path=path.name, sha256=digest(path), lead_hours=lead))
    manifest = root/'manifest.json'
    manifest.write_text(json.dumps(dict(product='GFS', files=files, issue=ISSUE.isoformat())))
    return manifest, digest(manifest), ISSUE


def test_paired_winds(tmp_path):
    spec = cycle(tmp_path)
    x = predict(*spec, [[0, 0, 50000, 4.5], [0, -45, 100000, 3], [0, 45, 100000, 3],
                        [0, 0, 100000, 0], [0, 0, 10000, 3], [0, 0, 50000, 7]])
    np.testing.assert_allclose(x[:2], [[9.5, 10.5], [3/np.sqrt(2), 4]])
    assert np.isnan(x[2:]).all()
    with pytest.raises(ValueError, match='manifest digest'):
        predict(spec[0], '0'*64, ISSUE, [])
    (tmp_path/'f3.grib2').write_bytes(b'bad')
    with pytest.raises(ValueError, match='file digest'):
        predict(*spec, [[0, 0, 100000, 3]])


@pytest.mark.parametrize('key,value', [('centre', 98), ('generatingProcessIdentifier', 81),
                                       ('uvRelativeToGrid', 1), ('forecastTime', 0)])
def test_invalid_grib(tmp_path, key, value):
    spec = cycle(tmp_path, **{key: value})
    with pytest.raises(ValueError, match='metadata|basis'):
        predict(*spec, [[0, 0, 100000, 3]])
