import pytest

from scripts.audit_wind_factors import HOURS, validation


def test_validation_bound_and_invalid_recall():
    rules = {str(h):dict(hits=27, alerts=100, wg_hits=25, wg_alerts=100, events=27) for h in HOURS}
    rules["3"]["alerts"] = 101
    assert validation(rules)==dict(passes=23, best=.02)
    rules["3"]["hits"] = 24
    with pytest.raises(ValueError):
        validation(rules)
