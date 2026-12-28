import numpy as np
from scripts.cold_peaks import extrema


def test_peak_stencil_and_column_transitions_are_separate():
    x = np.zeros((3, 2, 2, 6))
    x[1, 0, 1, 2] = 151.
    x[0, 1, 0, 4] = np.nan
    x[2, 1, 1, 3] = np.nan
    result = extrema(x, np.array([[0, 1], [1, 0]]), np.zeros((2, 2)), [1e5, 100.])
    assert result['stencil_transitions'] == 1
    assert result['column_transitions'] == 2
    assert result['hour'] == 3 and result['pressure_hpa'] == 1.
    assert result['snapshots'][1]['complete']
    assert not result['snapshots'][2]['complete']
