import csv

import pytest

from global_weather.pipeline.io import atomic_json, sha256
from scripts.season72_report import hazards, SEASONS


def make_events(root):
    for name in ('hazards', 'context', 'aircheck'):
        folder = root/name
        folder.mkdir()
        (folder/'predictions.npz').write_bytes(b'forecast')
        source = root/'context' if name == 'aircheck' else folder
        if folder == source:
            atomic_json(folder/'selection.json', {'source': name})
        atomic_json(folder/'issued.json', dict(selection=sha256(source/'selection.json'),
                    predictions=sha256(folder/'predictions.npz'), future_targets_read=False))

        def score(n):
            return dict(issues=n, events=n, n=n, model=dict(n=n, tp=n, fp=0, fn=0, pod=1.,
                        far=0., csi=1., threshold=.5, brier=.2))
        days = {'72': score(4)}
        if name == 'aircheck':
            days['seasons'] = {k: {'72': score(1)} for k in SEASONS}
        data = dict(issued=sha256(folder/'issued.json'), channels={'fog': days})
        atomic_json(folder/'summary.json', data)
    return data


def test_event_season_totals(tmp_path):
    make_events(tmp_path)
    hazards(tmp_path, tmp_path)
    with (tmp_path/'events.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7
    assert rows[2]['archive'] == 'aircheck' and rows[2]['pairs'] == '4'


def test_event_season_corruption_rejected(tmp_path):
    data = make_events(tmp_path)
    data['channels']['fog']['seasons']['SON']['72']['model']['fp'] = 1
    atomic_json(tmp_path/'aircheck/summary.json', data)
    with pytest.raises(ValueError, match='season mismatch'):
        hazards(tmp_path, tmp_path)


def test_changed_selection_rejected(tmp_path):
    make_events(tmp_path)
    atomic_json(tmp_path/'context/selection.json', {'source': 'different'})
    with pytest.raises(ValueError, match='Changed input'):
        hazards(tmp_path, tmp_path)
