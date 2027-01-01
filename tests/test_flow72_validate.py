import pytest

from scripts.flow72_validate import WEIGHTS, guarded_rows, rank


def test_validation_choice_never_selects_inactive_control():
    cfg = dict(variants=['base', 'fixed', 'a', 'b'], eligible=['b', 'a'])
    row = dict(n=100, rmse=dict(base=1., persistence=.95, fixed=.8, a=.92, b=.92),
               available=dict(base=100, fixed=100, a=100, b=98))
    summary = dict(total=dict.fromkeys(WEIGHTS, row), by_height_m={'gt25': {'v': row}})
    best, ranking = rank(summary, cfg)
    assert best == 'b'
    assert ranking[best]['score'] == pytest.approx(.92/.95)
    assert 'coverage_u' in ranking[best]['flags']
    row['n'] = 0
    with pytest.raises(ValueError):
        rank(summary, cfg)


def test_pressure_from_same_target_required():
    data = dict(rows=[dict(pressure_pa=85000)], target_surface_pa=[85000])
    assert guarded_rows(data) == data['rows']
    for p in ([], [84999], [0], [float('nan')]):
        with pytest.raises(ValueError):
            guarded_rows(dict(data, target_surface_pa=p))
