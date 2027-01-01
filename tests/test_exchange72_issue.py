import numpy as np
import torch

from scripts.exchange72_issue import PAIR, evolve, fuse
from scripts.exchange72_train import model
from test_exchange72_train import fixture


@torch.no_grad()
def test_independent_trajectories_share_initial_and_rebuild_omega():
    grid, shared, parent, analysis, _ = fixture()
    thermal, control = evolve(model(grid, shared, parent, 0.), analysis)
    wind, mixed = evolve(model(grid, shared, parent, .04), analysis)
    assert PAIR['new'] == ('expanded', 'thermal')
    assert mixed['exchange']['hours'] == list(range(3, 73, 3))
    assert sum(mixed['exchange']['dissipation_j']) > 0
    for stats in (mixed, control):
        energy = np.asarray(stats['total_j'])
        assert (energy[1:] <= energy[:-1]*(1+1e-6)).all()
    assert not np.array_equal(wind[1:, ..., 2:4], thermal[1:, ..., 2:4])
    np.testing.assert_equal(wind[0], thermal[0])
    thermal[..., 5] = 12345.
    merged, diag = fuse(wind, thermal, grid, parent.terrain.numpy())
    assert diag['max_abs_omega'] < 12345.
    assert np.isfinite(merged[1:, ..., 5]).any()
    assert (thermal[..., 5] == 12345.).all()
    for indices, expected in (([2, 3], wind), ([0, 1, 4], thermal)):
        valid = np.isfinite(merged[..., indices])
        assert valid.any()
        np.testing.assert_equal(merged[..., indices][valid], expected[..., indices][valid])
