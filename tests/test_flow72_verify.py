import pytest

from scripts.flow72_verify import METHODS, check_sites


@pytest.mark.parametrize('station', ['main', 'external'])
def test_check_both_panels_even_when_scoring_one(station):
    window = dict(input_sites=['a'], target_sites=['b'])
    cache = dict(windows=[window])
    initial = dict(cases={'cycle': dict(sites=['a'], noaa='hash')})
    files = dict.fromkeys(METHODS, 'hash')
    seal = dict(cases={'cycle': dict(input_sites=['a'], files=files)})

    def check(surface='c'):
        check_sites(['main'], ['external'], cache, [surface], initial, seal)

    check()
    with pytest.raises(ValueError, match='Overlapping'):
        check(station)
    for group in window.values():
        group.append(station)
        with pytest.raises(ValueError, match='Overlapping'):
            check()
        group.pop()
    files['noaa'] = 'wrong'
    with pytest.raises(ValueError, match='Incomplete'):
        check()
    files['noaa'] = 'hash'
    initial['cases']['cycle']['sites'].append(station)
    seal['cases']['cycle']['input_sites'].append(station)
    with pytest.raises(ValueError, match='held-out'):
        check()
