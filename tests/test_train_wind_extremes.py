from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts.train_wind_extremes import KINDS, create, event_cutoffs, objective, step


def test_csi_uses_only_supported_targets_and_requires_both_classes():
    forecasts = np.repeat([[.01], [.2], [.3]], 3, axis=1)
    truth = np.repeat([[False], [True], [False]], 3, axis=1)
    mask = np.ones_like(truth)
    mask[2] = False
    assert event_cutoffs(forecasts, truth, mask) == [.05]*3
    mask[0] = False
    with pytest.raises(ValueError, match="positives"):
        event_cutoffs(forecasts, truth, mask)


def test_masked_target_and_exact_event_weight():
    data = dict(y=torch.zeros(2, 6), valid=torch.ones(2, 6, dtype=torch.bool),
                event=torch.zeros(2, 3, dtype=torch.bool), support=torch.ones(2, 3, dtype=torch.bool))
    data["event"][0, 0] = True
    data["valid"][1, 0] = False
    x = torch.zeros(2, 6)
    x[0, 0], x[1, 0] = 2., 1000.
    assert objective("local", x, None, data, torch.ones(6)) == pytest.approx(4/7)
    # T and Td in the extreme row each receive three additional weights.
    assert objective("tail", x, None, data, torch.ones(6)) == pytest.approx(16/(7 + 3 + 3))


@pytest.mark.parametrize("kind", KINDS)
def test_exact_restoration_of_training_step(kind):
    torch.manual_seed(1)
    model = create(kind, 6)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    if kind == "wind":
        sample = dict(x=torch.randn(16, 12, 6), weights=torch.randn(16, 12, 2), y=torch.randn(16),
                      damped=torch.randn(16), scale=torch.ones(16), v=torch.arange(16) % 2 == 1,
                      pressure=torch.arange(16)*1000.+100)
    else:
        sample = dict(x=torch.randn(16, 6), base=torch.randn(16, 6)+270., y=torch.randn(16, 6)+270.,
                      valid=torch.ones(16, 6, dtype=torch.bool), event=torch.randn(16, 3) > 0,
                      support=torch.ones(16, 3, dtype=torch.bool))

    def iteration():
        idx = torch.randperm(16)
        step(model, opt, kind, {k: v[idx] for k, v in sample.items()}, torch.ones(6))

    iteration()
    weights, state, rng = deepcopy(model.state_dict()), deepcopy(opt.state_dict()), torch.get_rng_state()
    iteration()
    result = deepcopy(model.state_dict())
    model.load_state_dict(weights)
    opt.load_state_dict(state)
    torch.set_rng_state(rng)
    iteration()
    for name, x in model.state_dict().items():
        assert torch.equal(result[name], x)


def test_audit_requires_first_minimum_and_checks_unselected_weights(tmp_path):
    from global_weather.pipeline.io import atomic_json, sha256
    from scripts.audit_wind_extremes import verify_epochs
    rows = []
    for i, loss in enumerate((.8, .1, .1), 1):
        path = tmp_path / f"epoch-{i:04d}.pt"
        path.write_bytes(bytes([i]))
        row = dict(epoch=i, gradients=True, train=.2, validation=dict(loss=loss), sha256=sha256(path))
        atomic_json(path.with_suffix(".json"), row)
        rows.append(row)
    selected = dict(best=rows[1], final=rows[2])
    assert verify_epochs(tmp_path, 3, selected) == rows
    with pytest.raises(ValueError, match="Incorrect best"):
        verify_epochs(tmp_path, 3, dict(best=rows[2], final=rows[2]))
    (tmp_path / "epoch-0001.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Failed epoch"):
        verify_epochs(tmp_path, 3, selected)
