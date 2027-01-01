"""Synthetic tests of the LAYER72 decision on fixed, already issued alerts."""
import csv
import json

import numpy as np
import pytest

from scripts.layer72_gate import evaluate


def panel():
    # Four layers per lead. Each has one hit, a miss and a removable false alarm.
    issue = np.tile(np.repeat(np.arange(4), 3), 24)
    event = np.tile([True, True, False], 96)
    base = np.tile([True, False, True], 96)
    return dict(event=event, base=base, issue=issue, lead=np.repeat(np.arange(3, 73, 3), 12),
                pa=np.array([10000., 30000., 70000., 100000.])[issue],
                month=np.array([12, 3, 6, 9])[issue], exact3=np.arange(len(issue)) == 0,
                scores={'layer_near': np.full(len(issue), .5)}, alerts={'layer_near': base & event})


def read(folder, name):
    with (folder/name).open(newline='') as f:
        return list(csv.DictReader(f))


def test_all_slices_paired_no_rethreshold_and_whole_issue_intervals(tmp_path):
    result = evaluate(tmp_path, panel())
    json.dumps(result, allow_nan=False)
    model = result['models']['layer_near']
    assert result['target_met'] and model['cells_with_events'] == 96
    assert model['passed'] == list(range(3, 73, 3))
    assert model['total']['auc'] == .5 and model['total']['brier'] == .25
    assert model['total']['far'] == 0 and model['total']['pod'] == .5
    assert result['control']['false'] == 96
    far, pod = result['bootstrap']['intervals']
    assert far['low'] == far['high'] == 50 and pod['low'] == pod['high'] == 0
    assert len(read(tmp_path, 'summary.csv')) == 2
    cells = read(tmp_path, 'lead_layer.csv')
    assert len(cells) == 192 and all(r['n'] == '3' for r in cells)
    assert len(read(tmp_path, 'calibration.csv')) == 50
    rows = read(tmp_path, 'metrics.csv')
    exact, = (r for r in rows if r['axis'] == 'level_time' and r['model'] == 'layer_near')
    assert exact['n'] == '1' and exact['auc'] == ''
    assert len([r for r in rows if r['axis'] == 'season']) == 8
    with pytest.raises(FileExistsError):
        evaluate(tmp_path, panel())


def test_opposing_swaps_hidden_by_both_lead_and_layer_marginals(tmp_path):
    data = panel()
    alert = data['alerts']['layer_near']
    alert[[0, 15]] = False
    alert[[4, 13]] = True
    result = evaluate(tmp_path, data)
    model = result['models']['layer_near']
    assert len(model['passed']) == 24 and not model['lost_layers']
    assert model['lost_cells'] == ['3/p_le_100', '6/p_100_300']
    assert model['total']['lost'] == model['total']['gained'] == 2
    assert not result['target_met'] and model['verdict'] == 'fail'
    cell, = (r for r in read(tmp_path, 'lead_layer.csv')
             if r['label'] == '3/p_le_100' and r['model'] == 'layer_near')
    assert cell['far'] == '' and cell['change'] == '-50.0'


def test_missing_events_in_one_layer_cannot_pass(tmp_path):
    data = panel()
    data['event'][data['pa'] > 70000.] = False
    result = evaluate(tmp_path, data)
    model = result['models']['layer_near']
    assert len(model['passed']) == 24 and model['cells_with_events'] == 72
    assert not result['target_met'] and model['missing_layers'] == ['p_gt_700']
    assert model['verdict'] == 'unverified'


def test_undefined_far_blocks_primary_despite_passing_alternative(tmp_path):
    data = panel()
    data['scores']['other'] = data['scores']['layer_near']
    data['alerts']['other'] = data['alerts']['layer_near'].copy()
    data['alerts']['layer_near'][:12] = False
    result = evaluate(tmp_path, data)
    assert result['models']['other']['success'] and not result['target_met']
    assert result['models']['layer_near']['undefined'] == [3]
    assert result['models']['layer_near']['verdict'] == 'unverified'
    assert result['models']['layer_near']['lost_hits'] == [3]


@pytest.mark.parametrize('key', ['month', 'issue', 'pa', 'lead', 'exact3', 'scores', 'alerts', 'event', 'base'])
def test_malformed_or_unpaired_support_rejected_before_writing(tmp_path, key):
    data = panel()
    if key == 'scores':
        data[key]['layer_near'][0] = np.nan
    elif key == 'alerts':
        data[key]['layer_near'] = data[key]['layer_near'][:-1]
    elif key == 'base':
        data[key] = np.ma.array(data[key], mask=data[key])
    elif key == 'event':
        data[key] = data[key].astype(int)
    elif key == 'exact3':
        data[key][-1] = True
    else:
        data[key][0] = dict(month=1, issue=5, pa=0., lead=1)[key]
    with pytest.raises(ValueError):
        evaluate(tmp_path, data)
    assert not list(tmp_path.iterdir())
