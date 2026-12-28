import numpy as np
import pytest

from scripts.aviation_thresholds import cutoff, counts


def test_cutoff_preserves_ties():
    p = np.array([.75,.1,.1,.05])
    y = np.array([1,1,0,0])
    t = cutoff(p,y)
    assert t==.1
    assert counts(p,y,t)["csi"] == 2/3
    assert counts(p,y,.9)["far"] is None
    with pytest.raises(ValueError):
        cutoff(p,np.ones(4))
