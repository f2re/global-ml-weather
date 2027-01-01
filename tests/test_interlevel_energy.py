import pytest
import torch

from global_weather.anomaly_energy import regulate
from global_weather.interlevel_energy import interlevel
from global_weather.joint_forecast_physics import G0
from global_weather.vertical import PRESSURE_HPA


def test_unequal_isolated_pair_with_closed_boundaries():
    mass = torch.zeros(1, 37, dtype=torch.double)
    mass[0, :2] = torch.tensor([1., 3.])
    wind = torch.zeros(1, 37, 2, dtype=torch.double)
    wind[0, :2] = torch.tensor([[10., -3.], [-2., 5.]])
    expected = wind.clone()
    expected[0, :2] = torch.tensor([[9.64, -2.76], [-1.88, 4.92]], dtype=torch.double)
    torch.testing.assert_close(interlevel(wind, mass), expected, atol=1e-14, rtol=0)
    assert interlevel(wind, mass, 0) is wind


def test_masked_gap_does_not_couple_columns_or_wrap_top_to_bottom():
    wind = torch.zeros(2, 37, 2, dtype=torch.double)
    mass = torch.ones(2, 37)
    mass[0, 1] = 0
    mass[1] = 0
    wind[0, 0] = 1
    wind[0, 1] = float('nan')
    wind[0, 2:] = -5
    wind[1] = float('nan')
    wind.requires_grad_()
    out = interlevel(wind, mass, .5)
    torch.testing.assert_close(out, wind, equal_nan=True, rtol=0, atol=0)
    out[mass > 0].sum().backward()
    torch.testing.assert_close(wind.grad, (mass > 0)[..., None].expand_as(wind).double())


def test_after_projection_only_one_additional_calm_layer_activates_per_step():
    assert tuple(PRESSURE_HPA[-5:]) == (7, 5, 3, 2, 1)
    mass = torch.ones(1, 37, dtype=torch.double)
    wind = torch.zeros(1, 37, 2)
    wind[0, -5] = torch.tensor([8., -4.])
    for step in range(1, 5):
        projected = regulate(wind, wind, mass)
        wind = interlevel(projected, mass)
        assert wind.dtype == torch.float32
        torch.testing.assert_close(wind[0, -5 + step], torch.tensor([8., -4.]) * .02**step,
                                   rtol=1e-6, atol=0)
        assert not wind[0, 33 + step:].any()


@pytest.mark.parametrize('fraction', [.04, .5])
def test_closed_momentum_and_energy_budget_for_all_24_steps(fraction):
    rng = torch.Generator().manual_seed(461)
    mass = torch.exp(torch.randn(5, 37, generator=rng, dtype=torch.double) * 3)
    mass[1, 9:11] = 0
    mass[2, ::3] = 0
    wind = torch.randn(5, 37, 2, generator=rng, dtype=torch.double)
    m = mass[..., None] / G0
    reduced = m[:, :-1] * m[:, 1:] / (m[:, :-1] + m[:, 1:]).clamp_min(1e-100)
    momentum = (m * wind).sum(1)
    for _ in range(24):
        out = interlevel(wind, mass, fraction)
        torch.testing.assert_close((m * out).sum(1), momentum, atol=1e-10, rtol=1e-12)
        shear = wind.diff(dim=1)
        work = (fraction * reduced * shear.square()).sum((1, 2))
        correction = (m * (out - wind).square()).sum((1, 2)) / 2
        loss = (m * (wind.square() - out.square())).sum((1, 2)) / 2
        assert (loss >= 0).all()
        torch.testing.assert_close(loss, work - correction, atol=1e-10, rtol=1e-10)
        wind = out


def test_jacobian_and_gradient_through_neighbour():
    wind = torch.linspace(-2., 2., 74, dtype=torch.double).view(1, 37, 2).requires_grad_()
    mass = torch.ones(1, 37, dtype=torch.double)
    assert torch.autograd.gradcheck(lambda x: interlevel(x, mass), (wind,), fast_mode=True)
    interlevel(wind, mass)[0, 8, 0].backward()
    expected = torch.zeros_like(wind)
    expected[0, 7:10, 0] = torch.tensor([.02, .96, .02], dtype=torch.double)
    torch.testing.assert_close(wind.grad, expected)


@pytest.mark.parametrize('fraction', [-.01, .501, float('nan'), float('inf'), True])
def test_reject_unstable_or_invalid_fraction(fraction):
    with pytest.raises(ValueError, match='fraction'):
        interlevel(torch.ones(1, 37, 2), torch.ones(1, 37), fraction)


def test_invalid_physical_inputs():
    mass, wind = torch.ones(1, 37), torch.ones(1, 37, 2)
    for x, m in ((wind[..., :1], mass), (wind[:, :30], mass[:, :30]), (wind, -mass),
                 (wind.long(), mass), (wind, mass.long()), (wind, mass * float('nan')),
                 (wind * float('inf'), mass)):
        with pytest.raises(ValueError):
            interlevel(x, m)
