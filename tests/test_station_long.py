"""Synthetic checks of the station-only readout and forecast/target separation."""
import pytest
import torch

from scripts import station_long as station
from scripts.anomaly_train import params, restore
from test_anomaly_core import example


def fixture():
    torch.manual_seed(461)
    model, _, item = example()
    model.controlled = False
    return model, item


def test_frozen_features_match_direct_rollout():
    model, (a, _, _) = fixture()
    a['age'][0] = 12
    station.isolate(model)
    cached = station.features(model, a)
    assert not cached['x'].requires_grad
    expected = torch.stack([s for _, s, _ in model.rollout(a)])
    torch.testing.assert_close(station.predict(model, cached), expected)
    cached['latest'][0] = 1000
    torch.testing.assert_close(station.predict(model, cached), expected)


def test_missing_station_targets_and_climate_are_not_supervised():
    model, item = fixture()
    a, b, _ = item
    b['mask'][0, 0, 0] = False
    a['covered'][2, 0, 1] = False
    first = station.batch(model, item)
    assert first[3] == b['y'].numel()-2
    loss = float(station.error(model, first).detach())
    b['y'][0, 0, 0] = float('nan')
    b['y'][1, 0, 1] = float('nan')
    assert float(station.error(model, station.batch(model, item)).detach()) == loss
    b['y'][2, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='nonfinite'):
        station.batch(model, item)


def test_early_stop_preserves_earliest_tied_epoch_and_frozen_weights(tmp_path, monkeypatch):
    model, item = fixture()
    initial = params(model)
    monkeypatch.setattr(station, 'PATIENCE', 2)
    monkeypatch.setattr(station, 'validate', lambda *_: 1.)
    digest = station.fit(model, dict(train=[item], validation=[item]), tmp_path)
    receipt = station.pinned(tmp_path/'selected.json', digest)
    assert receipt['selected']['epoch'] == 0
    assert receipt['last']['epoch'] == 2
    for name, value in params(model).items():
        assert torch.equal(value, initial[name])
    last = receipt['last']
    state = station.load(tmp_path/last['file'], last['sha256'])['parameters']
    assert torch.equal(state['dynamic.weight'], initial['dynamic.weight'])
    assert not torch.equal(state['surface.2.weight'], initial['surface.2.weight'])
    assert not torch.equal(state['log_station_tau'], initial['log_station_tau'])


def test_readout_restart_after_one_update(tmp_path):
    model, item = fixture()
    batch = station.batch(model, item)

    def optimizer(net):
        return torch.optim.AdamW(station.isolate(net), lr=.001, weight_decay=.01)

    def update(net, opt):
        opt.zero_grad(set_to_none=True)
        (station.error(net, batch)/batch[3]).backward()
        torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params'], 1., error_if_nonfinite=True)
        opt.step()

    opt = optimizer(model)
    update(model, opt)
    path = tmp_path/'first.pt'
    torch.save((params(model), opt.state_dict()), path)
    checksum = station.sha256(path)
    update(model, opt)
    resumed, _ = fixture()
    weights, state = station.load(path, checksum)
    restore(resumed, weights)
    restarted = optimizer(resumed)
    restarted.load_state_dict(state)
    update(resumed, restarted)
    for key, value in params(model).items():
        assert torch.equal(value, params(resumed)[key])
