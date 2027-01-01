"""Synthetic mechanism checks. No training, weather files or station archives."""
import numpy as np
import pytest
import torch

from global_weather.grid import build_grid, latlon
from global_weather.observations import utc
from global_weather.stable_exchange import StableCore, evolve
from scripts.rank72_momentum import TERMS, advect, collocate, interval, replay, summarize
from scripts.recal72_pairs import wind
from test_exchange72_train import fixture


def test_rotated_advection_disabled_for_v_only():
    grid, shared, _, x, _ = fixture()
    net = StableCore(grid, shared, .04).eval()
    # The donor wind (u,v)=(3,4) is rotated 90 degrees to (-4,3).
    x['rotation'][..., 0] = 0
    x['rotation'][..., 1] = 1
    delta = torch.zeros_like(x['delta'])
    delta[..., 2:4] = torch.tensor([3., 4.])
    old = advect(net, delta, x, False)
    off = advect(net, delta, x, True)
    torch.testing.assert_close(old[..., 2], torch.full_like(old[..., 2], 3.-7./16.))
    torch.testing.assert_close(old[..., 3], torch.full_like(old[..., 3], 4.-1./16.))
    assert torch.equal(off[..., 3], delta[..., 3])
    assert torch.equal(off[..., [0, 1, 2, 4]], old[..., [0, 1, 2, 4]])


@torch.no_grad()
def test_fixed_support_exact_replay_and_upper_mass_budget():
    grid, shared, _, x, _ = fixture()
    core = StableCore(grid, shared, .04).eval()
    # On a toy mesh tiny fixture winds would leave near-identity stencils.
    # Force a detectable meridional contribution for both replay paths.
    x['rotation'][..., 0] = 0
    x['rotation'][..., 1] = 1
    x['background'] = x['background'].clone()
    x['background'][..., 3] += torch.arange(25)[:, None, None]*.125
    raw, _ = evolve(core, x)
    uv = raw[..., 2:4].copy()
    uv[9, 0, 0, :] = np.nan
    stable, normal, b = replay(core, x, grid.areas_m2, uv, False)
    alt, off, c = replay(core, x, grid.areas_m2, uv, True)
    np.testing.assert_array_equal(stable, uv)
    np.testing.assert_array_equal(np.isnan(stable), np.isnan(alt))
    np.testing.assert_array_equal(stable[0], alt[0])
    assert b['checked_steps'] == c['checked_steps'] == 24
    assert max(b['closure_ms'], c['closure_ms']) < 1.e-10
    assert normal['p_le_100'][:, -1].max() > 0.
    assert not off['p_le_100'][:, -1].any()
    for traces in (normal, off):
        for table in traces.values():
            assert table.shape == (24, len(TERMS)+1)
            np.testing.assert_allclose(table[:, :-2].sum(1), table[:, -2], atol=1.e-11)
            assert table[-1, TERMS.index('background')] == pytest.approx(3.)
    uv[-1, 0, 0, 1] += .1
    with pytest.raises(ValueError, match='replay'):
        replay(core, x, grid.areas_m2, uv, False)
    core.advection = 0.
    with pytest.raises(ValueError, match='operator'):
        replay(core, x, grid.areas_m2, uv, False)


def test_sampling_checks_reference_and_rejects_a_different_mask():
    grid = build_grid(0)
    t = utc('2026-05-01T00:00:00Z')
    coords = np.array([[*latlon(grid.xyz)[0], 50000., 4.5]])
    z = np.array([np.nan])
    ref = np.zeros((25, grid.n_cells, 37, 6), dtype=np.float32)
    ref[..., 2:4] = [8., 4.]
    baseline, _ = wind(grid, t, ref, ref, coords, np.array([[8., 4.]]))
    x = dict(lead=np.array([6]), pressure=coords[:, 2]/100., stable_u=baseline[:, 0],
             stable_v=baseline[:, 1], v=np.array([2.]))
    uv = ref[..., 2:4].copy()
    uv[1, ..., 1] += 2.
    result = collocate(grid, t, x, ref, uv, coords, z)
    np.testing.assert_allclose(result['no_v_transport'], [5.], atol=1.e-6)
    with pytest.raises(ValueError, match='sampling'):
        collocate(grid, t, dict(x, stable_v=x['stable_v']+1.e-6), ref, uv, coords, z)
    uv[-1, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='mask'):
        collocate(grid, t, x, ref, uv, coords, z)


def test_measured_height_not_pressure_and_paired_issue_bootstrap():
    x = dict(z=np.array([np.nan, 25000., 25001.]), pressure=np.array([10., 10., 10.]),
             lead=np.array([6, 24, 72]), obs=np.array([0., 0., 0.]), season=np.full(3, 'MAM'),
             stable=np.array([0., 0., -2.]), no_v_transport=np.array([0., 0., -1.]))
    groups = {(k, 'test'): x for k in ('exchange', 'high', 'late')}
    groups['exchange', 'test'] = dict(x, gfs=x['obs'])
    groups['high', 'test'] = dict(x, gfs=x['obs'])
    rows, intervals, gate = summarize(groups)
    summary = {(r['cohort'], r['slice'], r['lead']): r for r in rows}
    assert all(gate.values())
    assert summary['all', 'p_le_100', 'all']['n'] == 9
    upper = summary['all', 'above_25km', 'all']
    assert upper['n'] == 3 and 'gfs' not in upper
    assert upper['stable']['bias_v'] == -2. and upper['stable']['rmse_v'] == 2.
    assert summary['all', 'above_25km', 3]['no_v_transport']['rmse_v'] is None
    assert intervals['all']['above_25km']['abs_bias_v'] == [-1., -1.]
    assert interval([x], True) is None
    assert not summarize({k: dict(v, no_v_transport=np.array([20., 0., 0.]))
                          for k, v in groups.items()})[2]['all']
