import numpy as np
import pytest

from scripts.score_wind_ranking import row


def test_paired_recall_and_exact_gain():
    wg = np.array([0.,75.,2.,25.,41.])
    point = np.array([2.,73.,0.,27.,40.])
    rank = np.array([40.,35.,3.,24.,41.])
    result = row(dict(wg=wg,point=point,rank=rank))
    assert result["vs_wg"]["point"]["pass"]
    assert not result["vs_wg"]["rank"]["pass"]
    with pytest.raises(ValueError):
        row(dict(wg=wg,point=point,rank=rank+1))
