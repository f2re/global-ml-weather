"""Synthetic controls for the diagnostic U row intervention."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from global_weather.grid import build_grid, latlon
from global_weather.observations import utc
from global_weather.stable_exchange import StableCore, evolve
from scripts.cross72_rollback import checksum, collocate, forecast, revert, scores, summarize
from scripts.recal72_pairs import wind
from test_exchange72_train import fixture


@torch.no_grad()
def test_revert_only_u_keeps_mask_and_reproduces_reference():
    grid, shared, _, a, _ = fixture()
    stable = StableCore(grid, shared, .04).eval()
    old, _ = evolve(stable, a)
    uv = old[..., 2:4].copy()
    uv[10, 1, 2, :] = np.nan
    core = deepcopy(stable)
    core.change.weight[2] += .5
    core.change.bias[2] -= .1
    assert checksum(forecast(core, a, uv)) != checksum(uv)
    revert(core, stable)
    actual = forecast(core, a, uv)
    np.testing.assert_array_equal(actual, uv)
    assert not actual.flags.writeable
    core.change.bias[3] = 1.
    core.feedback.weight[0] = 2.
    revert(core, stable)
    assert core.change.bias[3] == 1. and (core.feedback.weight[0] == 2.).all()
    uv[0, 0, 0, 0] += 1.
    with pytest.raises(ValueError, match='initial'):
        forecast(core, a, uv)


def test_profile_replay_temporal_brackets_and_tampering():
    t = utc('2026-05-22T12:00:00Z')
    grid = build_grid(1)
    centres = latlon(grid.xyz)
    current = np.zeros((25, grid.n_cells, 37, 6), dtype=np.float32)
    current[..., 2:4] = [7., -4.]
    uv = current[..., 2:4].copy()
    uv[..., 0] += np.arange(25)[:, None, None]
    coords = np.array([[*centres[2], 50000., 3.], [*centres[4], 25500., 4.5]])
    ref = np.array([[7., -4.], [7., -4.]])
    expected, _ = wind(grid, t, current, current, coords, ref)
    batch = dict(coords=coords, obs=ref, stable=ref)
    sealed = dict(u=ref[:, 0], v=ref[:, 1], stable_u=ref[:, 0], stable_v=ref[:, 1],
                  new_u=expected[:, 0], new_v=expected[:, 1], lat=coords[:, 0],
                  pressure=coords[:, 2]/100., lead=np.array([3, 6]))
    result = collocate(grid, t, uv, current, batch, sealed)
    np.testing.assert_allclose(result['rollback'], [[8., -4.], [8.5, -4.]], atol=2.e-6)
    with pytest.raises(ValueError, match='sample'):
        collocate(grid, t, uv, current, batch, dict(sealed, lead=np.array([3, 3])))
    with pytest.raises(ValueError, match='vector'):
        collocate(grid, t, uv, current, batch, dict(sealed, new_v=expected[:, 1]+1.))
    uv[0, 0, 1, 1] = np.nan
    with pytest.raises(ValueError, match='mask'):
        collocate(grid, t, uv, current, batch, sealed)


def test_pooled_rms_not_mean_of_rms_and_empty_leads():
    sample = dict(lead=np.array([24, 24, 48]), obs=np.zeros((3, 2)), stable=np.zeros((3, 2)),
                  recal=np.array([[3., 4.], [0., -1.], [0., 2.]]), rollback=np.ones((3, 2)))
    a = {k: v[:1] for k, v in sample.items()}
    b = {k: v[1:] for k, v in sample.items()}
    samples = {(cohort, cohort+'_a'): a for cohort in ('exchange', 'high', 'late')}
    samples['exchange', 'b'] = b
    rows, empty = summarize(samples)
    exchange = {r['lead']: r for r in rows if r['cohort'] == 'exchange'}
    total = exchange['all']
    assert total['n'] == 3 and total['issues'] == 2
    assert total['recal_minus_stable']['rmse_u'] == pytest.approx(np.sqrt(3.))
    assert total['rollback_minus_recal']['rmse_u'] == pytest.approx(1.-np.sqrt(3.))
    assert total['recal']['bias_v'] == 5./3
    assert exchange[48]['issues'] == 1
    assert 72 not in exchange and scores(sample, 72) is None
    assert any(r['lead'] == 48 and r['missing'] == ['exchange_a'] for r in empty)
