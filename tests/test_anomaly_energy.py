import pytest
import torch

from global_weather.anomaly_energy import regulate


def test_weighted_projection_keeps_direction_and_allows_local_growth():
    old = torch.tensor([[[3., 4.], [6., 8.]], [[0., 0.], [2., 3.]]], dtype=torch.double)
    new = torch.tensor([[[0., 0.], [3., 4.]], [[-9., 12.], [2., 3.]]], dtype=torch.double)
    weights = torch.tensor([[4., 2.], [1., 1.]])
    expected = new.clone()
    expected[1, 0] = torch.tensor([-6., 8.])
    torch.testing.assert_close(regulate(old, new, weights), expected)
    assert regulate(old, new, weights, enabled=False) is new


def test_zero_budget_zero_proposal_and_excluded_cells():
    old = torch.zeros(2, 3, 2, requires_grad=True)
    new = torch.tensor([[[0., 0.], [2., 1.], [3., 4.]],
                        [[float('nan'), 1.], [5., 6.], [7., 8.]]], requires_grad=True)
    weights = torch.tensor([[1., 1., 0.], [0., 1., 0.]])
    out = regulate(old, new, weights)
    assert not out[weights > 0].any()
    torch.testing.assert_close(out[weights == 0], new[weights == 0], equal_nan=True)
    out[weights > 0].sum().backward()
    assert torch.isfinite(old.grad).all() and torch.isfinite(new.grad).all()
    torch.testing.assert_close(new.grad[0, 0], torch.ones(2))


def test_projection_gradients_and_autoregressive_budget():
    generator = torch.Generator().manual_seed(19)
    old = torch.randn(3, 2, 2, dtype=torch.double, generator=generator).requires_grad_()
    new = (old.detach() * 2).requires_grad_()
    weights = torch.tensor([[1., 2.], [3., 1.], [1., 1.]])
    assert torch.autograd.gradcheck(lambda a, b: regulate(a, b, weights), (old, new))
    wind = old.detach().float()
    for _ in range(24):
        trial = torch.randn(wind.shape, generator=generator) * 5
        updated = regulate(wind, trial, weights)
        before = (weights * wind.double().square().sum(-1)).sum(0)
        after = (weights * updated.double().square().sum(-1)).sum(0)
        assert (after <= before).all()
        wind = updated
    with pytest.raises(ValueError):
        regulate(old, new, weights[:, :1])
