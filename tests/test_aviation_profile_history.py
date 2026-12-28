import numpy as np
import pytest
import torch

from scripts.aviation_profile_history import Changes, LEADS, align, climate_mean, inputs, scores, summed_error


def source():
    return dict(time=np.array([0]), coord=np.array([[40., -75.]]), offset=np.zeros((1, 37)),
                x=np.ones((1, 37, 5), dtype=np.float32))


def test_issuance_uses_masked_inputs_only():
    x = source()
    x["x"][0, 0] = np.nan
    mean, std = np.zeros((37, 5)), np.ones((37, 5))
    a = inputs(x, mean, std)
    x["offset"][0, 0] = 72000
    np.testing.assert_array_equal(a, inputs(x, mean, std))
    assert Changes(mean, std)(torch.from_numpy(a)).shape == (1, 4, 37, 5)
    x["offset"][0, 1] = 72000
    with pytest.raises(ValueError, match="unavailable"):
        inputs(x, mean, std)


def test_matching_rechecks_time_location_and_target_pressure():
    x = source()
    x["x"][0, 3, 4] = np.nan
    dst = dict(time=LEADS*3600, coord=np.repeat(x["coord"], 4, axis=0), offset=np.zeros((4, 37)),
               ps=np.array([99000, 0, 100000, 100000]), y=np.ones((4, 37, 5)))
    dst["offset"][2] = 3601
    dst["coord"][3, 0] += 1
    y, _ = align(x, dst)
    assert np.isfinite(y[0, 0]).sum() == 36*5-1
    assert np.isnan(y[0, 1:]).all()
    assert np.isnan(y[0, 0, 3, 4])
    dst["time"][1] = dst["time"][0]
    with pytest.raises(ValueError, match="duplicate"):
        align(x, dst)


def test_train_normal_counts_shared_target_once():
    y = np.full((2, 4, 37, 5), np.nan)
    y[:, 0, 1, 0] = [4., 6.]
    y[0, 1, 1, 0] = 6.
    climate = climate_mean(np.array([0, 43200]), y)
    assert climate[0, 1, 0] == 5.
    assert np.isnan(climate[1:]).all()


def test_masked_loss_and_skill_do_not_treat_missing_as_zero():
    pred = torch.tensor([3., 42.], requires_grad=True)
    y = torch.tensor([2., torch.nan])
    loss, n = summed_error(pred, y)
    loss.backward()
    assert loss.item() == 1 and n.item() == 1
    assert pred.grad.tolist() == [2., 0.]
    score = scores(y.numpy(), pred.detach().numpy(), np.zeros(2), np.full(2, np.nan), np.array([120, 30]))
    assert score == dict(n=1, rmse=1., persistence=2., offset_minutes=2.)
