from collections import Counter
from copy import deepcopy

import pytest

from global_weather.observations import utc
from global_weather.pipeline.io import atomic_json, digest, read_json, sha256
from global_weather.stable_weighting import effective_size
from scripts.stable72_issue import METHODS, NEW, REPLAY, risk_receipt, verify_training
from scripts.stable72_train import ARMS, PLAN, subset
from scripts.stable72_verify import risk_models
from test_stable72_fit_risk import calendar


def test_arm_inventory_and_split_after_reordering():
    cfg = read_json(PLAN)
    assert METHODS == tuple(cfg['variants'])
    assert set(REPLAY).isdisjoint(NEW) and set(REPLAY) | set(NEW) == set(METHODS)
    _, lock = calendar()
    dates = list(map(utc, lock['dates'][::-1]))
    for name in ARMS:
        idx, weights = subset(dates, name)
        assert len(idx) == (168 if name == 'aux' else 240)
        if name == 'aux':
            assert min(dates[i].year for i in idx) == 2023
        if name == 'new':
            assert min(weights) < 1 < max(weights)
        assert weights.sum() == pytest.approx(len(idx))
    dates[-1] = dates[0]
    with pytest.raises(ValueError):
        subset(dates, 'aux')


def test_forecast_receipts_bound_to_the_same_historical_and_validation_samples():
    meta, lock = calendar()
    dates = list(map(utc, lock['dates']))
    lock['selected'] = {k: dict(sha256=k) for k in ARMS}
    for arm in ARMS:
        idx, w = subset(dates, arm)
        lock['history'][arm] = [dict(order=idx.tolist(), weights=w.tolist(), clipped=0, updates=len(idx)//4,
                                     by_year=dict(Counter(str(dates[i].year) for i in idx)),
                                     unique_windows=len(idx), effective_dates=effective_size(w))]
    forecasts = dict(train=[], validation=[])
    for i, w in enumerate(meta['windows']):
        w['digest'] = str(i)
        if w['split'] == 'train' and i >= 72:
            continue
        checkpoints = dict(new='new', aux='aux') if i < 72 else dict(new='new', base='flow')
        forecasts[w['split']].append(dict(issue=w['issue'], window=str(i), checkpoints=checkpoints,
                                          uv_sha256=dict(checkpoints), pairs=1, raw_pairs=1, events=0))
    scores = dict(train=dict(n=72, events=0), validation=dict(n=16, events=0))
    prob = dict(forecasts=forecasts, metrics=scores, diagnostic=dict(metrics=deepcopy(scores)))
    cfg = dict(checkpoint='flow')
    verify_training(meta, lock, prob, cfg)
    for k, v in [('checkpoints', dict(new='new', aux='new')), ('issue', lock['dates'][104]), ('window', '6')]:
        bad = deepcopy(prob)
        bad['forecasts']['train'][0][k] = v
        with pytest.raises(ValueError, match='Unpaired'):
            verify_training(meta, lock, bad, cfg)
    prob['diagnostic']['metrics']['train']['events'] += 1
    with pytest.raises(ValueError, match='classifier sample'):
        verify_training(meta, lock, prob, cfg)
    lock['history']['new'][0]['unique_windows'] = 239
    with pytest.raises(ValueError, match='coverage'):
        verify_training(meta, lock, prob, cfg)


def test_frozen_threshold_and_provenance_for_both_classifiers(tmp_path):
    def rec(core, threshold):
        model = dict(threshold=threshold)
        return dict(training=dict(core=core, core_held_out=core == 'aux'), model=model, risk_model=digest(model))

    prob = dict(plan=sha256(PLAN), choice='c', test_read=False, forecasts=dict(train=[1]*72, validation=[1]*16),
                diagnostic=rec('new', .7), **rec('aux', .6))
    path = tmp_path/'probability.json'
    atomic_json(path, prob)
    seal = dict(probability=sha256(path), choice='c', plan=sha256(PLAN), risk_model=prob['risk_model'], threshold=.6,
                diagnostic_model=prob['diagnostic']['risk_model'], diagnostic_threshold=.7)
    assert risk_models(tmp_path, seal) == (dict(threshold=.6), dict(threshold=.7))
    with pytest.raises(ValueError):
        risk_models(tmp_path, dict(seal, diagnostic_threshold=.6))
    with pytest.raises(ValueError):
        risk_receipt(tmp_path, sha256(path), 'd')
    prob['training']['core_held_out'] = False
    atomic_json(path, prob)
    with pytest.raises(ValueError):
        risk_receipt(tmp_path, sha256(path), 'c')
