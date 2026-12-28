import numpy as np
import pytest

from scripts.aviation_uncertainty import intervals, sums


def test_paired_bootstrap_uses_common_support_and_counts():
    cases = np.ones((4,2,1))
    a = cases*2
    a[0,1] = np.nan
    table = sums(cases,a,cases*3,1)
    summary = intervals(table,["test"])["test"]
    assert summary["n"]==7
    assert summary["low"]==summary["high"]==summary["improvement"]==50
    with pytest.raises(ValueError):
        intervals(table[:1],["test"])
