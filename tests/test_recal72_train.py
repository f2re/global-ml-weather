"""Invariants for matched wind fine tuning and validation-only selection."""
from copy import deepcopy

import pytest

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts.recal72_train import BRANCHES, STABLE, check_baseline, check_loss, verify


def test_loss_preserves_validation_and_wind_support():
    cfg = read_json(STABLE)
    parent = read_json(STABLE.parent/'stable72/fit/selected.json')
    baseline = parent['selected']['new']['validation']
    check_baseline(baseline, parent, cfg)
    with pytest.raises(ValueError, match='support'):
        check_baseline(dict(baseline, events=baseline['events']+1), parent, cfg)
    shifted = dict(baseline, profile=baseline['profile']+.01, objective=baseline['objective']+.01)
    with pytest.raises(ValueError, match='reproduce'):
        check_baseline(shifted, parent, cfg)
    changed = dict(baseline, objective=baseline['objective']-.1*baseline['tail'])
    check_loss(changed, baseline, .1, cfg['extra'])
    with pytest.raises(ValueError, match='objective'):
        check_loss(changed, baseline, cfg['tail'], cfg['extra'])


def test_selection_checks_lineage_gradients_updates_and_both_checkpoints(tmp_path):
    cfg = read_json(STABLE)
    parent = read_json(STABLE.parent/'stable72/fit/selected.json')
    plan = dict(epochs=2, tail=.1, extra=cfg['extra'])
    baseline = parent['selected']['new']['validation']
    history = deepcopy(parent['history']['new'])
    for row in history:
        row['train']['objective'] -= .1*row['train']['tail']
        row['validation'] = baseline
        assert set(row['drift']) == set(BRANCHES)
        path = tmp_path/row['file']
        path.write_bytes(row['file'].encode())
        row['sha256'] = sha256(path)
    atomic_json(tmp_path/'history.json', history)
    ident = {'commit': 'test'}
    record = dict(identity=ident, test_targets_read=False, baseline=baseline, history=history,
                  gradients=parent['gradients']['new'], selected=history[0])

    def check(**changes):
        verify(tmp_path, dict(record, **changes), parent, ident, plan, cfg)

    check()
    for changes in (dict(test_targets_read=True), dict(gradients={}), dict(identity={}),
                    dict(selected=history[1])):
        with pytest.raises(ValueError, match='provenance'):
            check(**changes)
    path.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='Changed archive'):
        check()
    history[0]['order'].reverse()
    atomic_json(tmp_path/'history.json', history)
    with pytest.raises(ValueError, match='schedule'):
        check()
