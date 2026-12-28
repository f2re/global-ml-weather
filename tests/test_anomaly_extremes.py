import pytest
import torch

from global_weather.anomaly_extremes import extreme_loss


def pair(name, u, v):
    fields = dict(profile_id=name, observed_at='2024-03-20T00:00:00Z', latitude=10.,
                  longitude=20., pressure_pa=50000., units='m s-1')
    return [dict(fields, variable='u', value=u), dict(fields, variable='v', value=v)]


def test_event_inclusive_and_false_alarm_gradients():
    rows = pair('event', 18., 24.) + pair('quiet', 10., 0.)
    pred = torch.tensor([0., 0., 30., 0.], requires_grad=True)
    valid = torch.ones(4, dtype=torch.bool)
    loss, n, events = extreme_loss(pred, valid, rows)
    assert (n, events) == (2, 1)
    # Huber(3) + .25 * mean(Huber(1.8), Huber(2.4)) + Huber(.1)
    assert loss.item() == pytest.approx(2.905)
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert (pred.grad[:2] < 0).all() and pred.grad[2] > 0 and pred.grad[3] == 0
    exact = torch.tensor([18., 24., 10., 0.])
    assert extreme_loss(exact, valid, rows)[0].item() == 0.


def test_strict_collocation_rejects_ambiguous_and_missing_pairs():
    rows = pair('dup', 2., 1.)
    rows.append(rows[0].copy())
    rows += pair('other', 2., 1.)
    rows[-1]['pressure_pa'] += 1.
    rows += pair(None, 2., 1.) + pair('masked', 3., 4.) + pair('missing', 5., 6.)[:1]
    valid = torch.ones(len(rows), dtype=torch.bool)
    valid[2] = valid[-2] = False
    pred = torch.full((len(rows),), 35.)
    pred[~valid] = torch.nan
    pred.requires_grad_()
    loss, n, events = extreme_loss(pred, valid, rows)
    assert (loss.item(), n, events) == (0., 0, 0)
    loss.backward()
    assert torch.equal(pred.grad, torch.zeros_like(pred))


def test_reversed_components_and_masked_nan_do_not_dilute_single_class():
    rows = pair('a', 0., 40.)[::-1] + pair('b', 0., 9.)
    pred = torch.tensor([25., 0., 1., torch.nan], requires_grad=True)
    loss, n, events = extreme_loss(pred, torch.isfinite(pred), rows)
    assert (n, events) == (1, 1)
    assert loss.item() == pytest.approx(0.18 + 0.125)
    loss.backward()
    assert pred.grad[0] < 0 and torch.equal(pred.grad[1:], torch.zeros(3))
    with pytest.raises(FloatingPointError):
        extreme_loss(pred, torch.ones(4, dtype=torch.bool), rows)


def test_no_events_and_close_to_threshold():
    rows = pair('n', 29.5, 0.)
    valid = torch.ones(2, dtype=torch.bool)
    loss, n, events = extreme_loss(torch.tensor([29.5, 0.]), valid, rows)
    assert (loss.item(), n, events) == (0., 1, 0)
    rows[0]['units'] = 'kt'
    with pytest.raises(ValueError):
        extreme_loss(torch.tensor([29.5, 0.]), valid, rows)
