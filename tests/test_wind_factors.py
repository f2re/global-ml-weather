import numpy as np
import pytest
import torch

from global_weather.wind_factors import CODES, ENDS, FEATURES, Factors, choose, objective, profiles


def test_validation_ties_and_recall():
    p = np.array([.8, .5, .5, .2, .1])
    y = np.array([1, 1, 0, 0, 0], bool)
    rule = choose(p, y, y.astype(float), .4)
    assert rule["hits"] == rule["wg_hits"] == 2
    assert rule["cut"] == .5 and rule["alerts"] == 3
    with pytest.raises(ValueError):
        choose(p, y, p, .9)


def test_identical_initial_state_for_shared_weights():
    torch.manual_seed(19)
    reference = Factors(4, "111").state_dict()
    for code in CODES:
        torch.manual_seed(19)
        for name, p in Factors(4, code).state_dict().items():
            assert torch.equal(p, reference[name][:len(p)])


def test_profile_masked_statistics():
    a = np.ones((3, len(FEATURES)), np.float32)
    a[-1, ENDS] = 0
    a[-1, 0] = 999
    z, norm = profiles(a)
    assert not z[-1].any() and not z[:, 0].any()
    assert profiles(a[:1], norm)[0][0, 0] == 0


@pytest.mark.parametrize("code", CODES)
def test_active_branches_and_conditional_mask(code):
    torch.manual_seed(5)
    head = Factors(4, code)
    x = torch.randn(6, 4)
    b = torch.rand(6, len(FEATURES))
    c = torch.rand(6, 4, 16)
    out = head(x, b, c, torch.zeros(6))
    y = torch.eye(6, 3).repeat(1, 2)
    mask = torch.ones_like(y[:, :3], dtype=torch.bool)
    loss = objective(out, y, mask)
    if code[0]=="1":
        assert (torch.diff(out[-1], dim=-1)>0).all()
        y2 = y.clone()
        y2[3:, 3:] = 999
        assert objective(out, y2, mask) == loss
    else:
        assert out[-1] is None
    loss.backward()
    assert head.active().all()
