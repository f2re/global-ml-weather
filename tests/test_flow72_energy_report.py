import csv
from copy import deepcopy

import pytest

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import flow72_energy_report as report


def test_energy_uses_ratio_of_sums_and_median_over_defined_cosines():
    values = report.aggregate([1., 2., 0., 0.], [1., 8., 1., 0.], [1., -.5, None, None])
    assert values == pytest.approx((3., .3, .25, 2))
    assert report.aggregate([0.], [0.], [None]) == (0., None, None, 0)
    assert report.aggregate([0.], [1.], [None]) == (0., 0., None, 0)
    for invalid in ((0., 0., 0.), (1., 0., None), (1., 1., None), (1., 1., 1.1)):
        with pytest.raises(ValueError):
            report.aggregate(*[[x] for x in invalid])


def case():
    profile = dict(hours=list(report.HOURS), pressure_hpa=list(report.PRESSURE_HPA),
                   supported_cells=[1]*37, checked_steps=24,
                   level_j=[[3.] + [0.]*36 for _ in report.HOURS],
                   alignment_to_initial=[[1.] + [None]*36 for _ in report.HOURS],
                   total_j=[3.]*5, total_alignment=[1.]*5)
    return {k: deepcopy(profile) for k in report.VARIANTS}


@pytest.mark.parametrize('change', ['dates', 'steps', 'total', 'growth', 'support', 'variant'])
def test_reject_inconsistent_variant(change):
    variants = case()
    row = variants['new']
    if change == 'dates':
        row['hours'][-1] = 69
    if change == 'steps':
        row['checked_steps'] = 23
    if change == 'total':
        row['total_j'][1] = 4.
    if change == 'growth':
        row['total_j'][2] = row['level_j'][2][0] = 2.
    if change == 'support':
        row['supported_cells'][0] = 0
    if change == 'variant':
        del variants['full']
    with pytest.raises(ValueError):
        report.summarize({'issue': variants})


def test_report_calendar_hashes_empty_levels_and_duplicate_run(tmp_path, monkeypatch):
    cfg = read_json(report.PLAN)
    folder = tmp_path/'issued'
    keys = [report.stamp(t, 'both') for t in report.schedule(cfg)[0]]
    energy = folder/'energy.json'
    seal = folder/'issued.json'
    atomic_json(energy, {k: case() for k in keys})
    receipt = dict(plan=sha256(report.PLAN), best=cfg['eligible'][0], cache=cfg['cache'],
                   selection=cfg['selection'], test_read=False, energy=sha256(energy),
                   cases={k: dict(files=dict.fromkeys(report.METHODS, 'hash')) for k in keys})
    atomic_json(seal, receipt)
    monkeypatch.setattr(report, 'plot', lambda path, *_: path.write_bytes(b'chart'))
    report.run(tmp_path, sha256(seal))
    out = tmp_path/'budget'
    record = read_json(out/'energy.json')
    assert record['variants']['new']['total_j'] == [27.]*5
    assert record['files']['levels.csv'] == sha256(out/'levels.csv')
    with (out/'levels.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7*37*5
    assert rows[1]['fraction'] == rows[1]['median_alignment'] == ''
    assert rows[1]['alignment_n'] == '0'
    with pytest.raises(FileExistsError):
        report.run(tmp_path, sha256(seal))
    with pytest.raises(ValueError, match='Changed input'):
        report.run(tmp_path, '0'*64)
    atomic_json(energy, {})
    with pytest.raises(ValueError, match='Changed input'):
        report.run(tmp_path, sha256(seal))
    receipt['energy'] = sha256(energy)
    atomic_json(seal, receipt)
    with pytest.raises(ValueError, match='calendar'):
        report.run(tmp_path, sha256(seal))
    atomic_json(seal, dict(receipt, plan='0'*64))
    with pytest.raises(ValueError, match='receipt'):
        report.run(tmp_path, sha256(seal))
