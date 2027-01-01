"""FLOW72 keeps the NET72 weights, the 3 h step and the initial mass mask."""
import pytest
import torch

from global_weather.anomaly_transport import transport
from global_weather.flow_core import FlowCore, prepare_flow
from test_anomaly_core import example


def setup_flow(**factors):
    torch.manual_seed(461)
    base, grid, (a, _, _) = example()
    shared = {k: getattr(base, k) for k in ('std', 'terrain', 'surface_std', 'pressure', 'cells', 'xyz')}
    for k in ('dynamic', 'surface', 'tendency'):
        shared[k] = getattr(base, k).state_dict()
    flow = FlowCore(grid, shared, **factors)
    flow.load_state_dict(base.state_dict(), strict=True)
    return base, flow, grid, a


@torch.no_grad()
def test_default_is_exact_net72_for_all_steps():
    base, flow, _, a = setup_flow()
    assert base.state_dict().keys() == flow.state_dict().keys()
    state = current = a['state']
    delta = actual = a['delta']
    for _ in range(24):
        state, delta = base.step(state, delta, a)
        current, actual = flow.step(current, actual, a)
        assert torch.equal(state, current) and torch.equal(delta, actual)


@pytest.mark.parametrize('decay', [0., .25, 1.])
def test_only_damping_uses_hours_and_leaves_tau_unchanged(decay):
    _, flow, _, a = setup_flow(decay=decay, tendency=0.)
    before = a['tau'].clone()
    _, result = flow.step(a['state'], a['delta'], a)
    assert torch.equal(a['tau'], before)
    torch.testing.assert_close(result, a['delta'] * torch.exp(-3*decay/before), rtol=0, atol=0)


def test_transport_uses_only_initial_wind_and_preserves_masks_and_feedback():
    base, flow, grid, a = setup_flow(decay=0., tendency=0., advection=.25)
    a['background'] = a['background'].clone()
    a['background'][0, :, :, 2] = 140.
    a['background'][0, 0, 0, 4] = -10.
    a['background'][1:] = torch.nan
    prepared = prepare_flow(grid, a, flow.terrain)
    assert prepared['tau'] is a['tau'] and 'weight' not in a
    assert not (prepared['weight'][1:, 0][prepared['donor'][1:, 0] == 0] > 0).any()
    state, result = flow.step(a['state'], a['delta'], prepared)
    assert torch.equal(state, base.step(a['state'], a['delta'], a)[0])
    x = a['delta']
    advected = transport(x, prepared)
    assert not torch.equal(advected[..., 0], x[..., 0])
    torch.testing.assert_close(result[..., 0], .75*x[..., 0] + .25*advected[..., 0])
    torch.testing.assert_close(result[0, 0], x[0, 0])


def test_transport_gain_is_capped_against_pre_transport_energy():
    _, flow, grid, a = setup_flow(decay=0., tendency=0., advection=1.)
    a['delta'].zero_()
    a['delta'][0, :, 2] = 3.
    prepared = prepare_flow(grid, a, flow.terrain)
    # Force all destinations to sample one cell on the same isobar.
    prepared['donor'][:] = torch.arange(37)[None, :, None]
    prepared['rotation'][..., 0] = 1.
    prepared['rotation'][..., 1] = 0.
    mass = flow.supported_mass(a)

    def energy(x):
        return (x[..., 2:4].double().square().sum(-1) * mass).sum(0)

    initial = energy(a['delta'])
    assert (energy(transport(a['delta'], prepared)) > initial).all()
    _, result = flow.step(a['state'], a['delta'], prepared)
    assert (energy(result) <= initial).all() and (energy(result) > 0.).all()


def test_tendency_is_scaled_before_projection_and_backpropagates():
    _, flow, grid, a = setup_flow(decay=0., tendency=.5, advection=.25)
    a['delta'].requires_grad_()
    prepared = prepare_flow(grid, a, flow.terrain)
    state, result = flow.step(a['state'], a['delta'], prepared)
    carried = .75*a['delta'] + .25*transport(a['delta'], prepared)
    change = .02*torch.tanh(flow.change(state))
    torch.testing.assert_close(result[..., 0], carried[..., 0] + change[..., 0])
    result.square().mean().backward()
    for t in (a['delta'], flow.feedback.weight, flow.dynamic.weight, flow.change.weight):
        assert torch.isfinite(t.grad).all() and t.grad.norm() > 0


@pytest.mark.parametrize('kwargs', [dict(decay=-1), dict(tendency=float('nan')), dict(advection=1.01),
                                    dict(advection=-.01), dict(decay=True), dict(tendency=float('inf'))])
def test_invalid_factors(kwargs):
    with pytest.raises(ValueError):
        setup_flow(**kwargs)


def test_missing_stencil_and_invalid_timescale():
    _, flow, grid, a = setup_flow(advection=.25)
    with pytest.raises(ValueError, match='stencil'):
        flow.step(a['state'], a['delta'], a)
    a['tau'][0, 0] = 0.
    with pytest.raises(ValueError, match='tau'):
        prepare_flow(grid, a, flow.terrain)
