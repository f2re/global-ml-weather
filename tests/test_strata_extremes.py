from datetime import datetime, timedelta, timezone

import pytest
import torch

from global_weather.strata_extremes import G0, prepare_pairs, strata_loss

ISSUE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def wind(name='a', hour=6, u=30., v=0., z=None):
    common = dict(profile_id=name, latitude=21., longitude=32., pressure_pa=2000.,
                  observed_at=(ISSUE+timedelta(hours=hour)).isoformat())
    rows = [dict(common, variable=k, units='m s-1', value=x) for k, x in [('u', u), ('v', v)]]
    if z is not None:
        rows.append(dict(common, variable='geopotential', units='m2 s-2', value=z*G0))
    return rows


def predict(rows, values):
    x = torch.tensor(values, dtype=torch.float32, requires_grad=True)
    loss, counts = strata_loss(x, torch.isfinite(x), prepare_pairs(rows, ISSUE))
    loss.backward()
    assert torch.isfinite(x.grad).all()
    return loss.item(), counts, x.grad


def test_all_leads_inclusive_threshold_and_known_height():
    rows = sum((wind(str(h), h, 18., 24., z=25000.+h) for h in range(3, 73, 3)), [])
    loss, counts, grad = predict(rows, [r['value'] for r in rows])
    assert torch.equal(counts, torch.ones(24, 3, dtype=torch.long))
    assert loss == 0. and not grad.any()
    rows = wind(hour=2.99)+wind('b', 3.001, 29.9999999, z=25000.)
    pairs = prepare_pairs(rows, ISSUE)
    assert pairs.lead.tolist() == [1]
    assert not pairs.event.any() and not pairs.high.any()


def test_nearby_false_alarms_and_misses_receive_opposite_gradients():
    rows = wind('p', u=32.) + wind('n', u=29.) + wind('other', hour=9, u=29.) + wind('far', u=24.)
    pairs = prepare_pairs(rows, ISSUE)
    assert pairs.ranking.tolist() == [[0, 1]]
    loss, counts, grad = predict(rows, [29., 0., 31., 0., 29., 0., 24., 0.])
    assert counts[1].tolist() == [3, 1, 0] and counts[2].tolist() == [1, 0, 0]
    assert grad[0] < 0 < grad[2] and not grad[4:].any()
    # Positive class, worst lead, quiet class and same-lead ranking margin.
    assert loss == pytest.approx(1.25*(.5*.2**2+.1*.25*.3**2)+.5*.4**2/4+.25*.5*.8**2)


def test_weak_forecast_gradient_and_equal_weight_per_supported_lead():
    rows = wind(hour=3)+wind('b', hour=6)
    ref, _, grad = predict(rows, [0., 0., 30., 0.])
    repeated = rows+wind('c', hour=6)+wind('d', hour=6)
    other, _, _ = predict(repeated, [0., 0.]+[30., 0.]*3)
    assert grad[0] < 0. and ref == other


def test_only_unique_observed_geopotential_qualifies_high_v():
    rows = wind('a', u=0., v=10., z=25001.)+wind('b', u=0., v=10., z=25000.)
    rows += wind('c', u=0., v=10., z=26000.)
    rows.append(rows[-1].copy())
    loss, counts, grad = predict(rows, [0., 5., 0.]*3+[0.])
    assert counts[1].tolist() == [3, 0, 1] and loss == pytest.approx(.25)
    assert grad[1] < 0 and torch.count_nonzero(grad) == 1


def test_duplicate_or_missing_wind_and_masked_nan_do_not_recover_pairs():
    rows = wind('a')
    rows.append(rows[0].copy())
    rows += wind('b') + wind('c')[:1] + wind(None)
    loss, counts, grad = predict(rows, [0., 0., torch.nan, 1., torch.nan, 0., 1., 0.])
    assert not counts.any() and loss == 0. and not grad.any()
    loss, counts, grad = predict([], [])
    assert loss == 0. and not counts.any() and grad.numel() == 0


def test_reversed_components_and_masked_ranking_endpoint():
    rows = wind('p', u=0., v=31.)[::-1] + wind('n', u=29.)
    loss, counts, grad = predict(rows, [30., 0., torch.nan, 0.])
    assert counts[1].tolist() == [1, 1, 0]
    assert grad[0] < 0. and not grad[1:].any()
    assert loss == pytest.approx(predict(rows[:2], [30., 0.])[0])


def test_reject_misaligned_inputs_bad_units_and_invalid_forecast_times():
    rows = wind()
    with pytest.raises(ValueError):
        strata_loss(torch.ones(2), torch.ones(2), prepare_pairs(rows, ISSUE))
    rows[0]['units'] = 'kt'
    with pytest.raises(ValueError, match='finite observation'):
        prepare_pairs(rows, ISSUE)
    for h in (0, 72.001):
        with pytest.raises(ValueError, match='horizon'):
            prepare_pairs(wind(hour=h), ISSUE)
