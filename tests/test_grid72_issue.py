import pytest

from global_weather.pipeline.io import sha256
from scripts.grid72_issue import PLAN, frozen


def test_sealed_selection():
    fit = frozen(sha256(PLAN.parent/'grid72/heads.json'))
    assert fit['selected'] in ('grid_bce', 'grid_mixed')
    assert fit['test_read'] is False
    with pytest.raises(ValueError):
        frozen('f'*64)
