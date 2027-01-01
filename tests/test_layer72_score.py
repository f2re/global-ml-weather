import numpy as np
import torch

from global_weather.joint_forecast_physics import G0
from scripts.layer72_controls import masks
from scripts.layer72_policy import ARMS
from scripts.layer72_score import changes


def test_terrain_persistence_stays_masked_as_level_emerges():
    field = torch.ones(2, 1, 1, 6)
    field[0, ..., 4] = G0*9
    field[1, ..., 4] = G0*11
    terrain = torch.tensor([10.])
    assert masks(field, terrain)[:, 0, 0, 2].tolist() == [False, True]
    assert not masks(field[:1].expand_as(field), terrain).any()
    field[0, ..., 4] = float('nan')
    assert not masks(field[:1], terrain).any()


def test_preserve_all_groups_and_count_replacements():
    data = dict(event=np.array([True, True, False]), base=np.array([True, False, True]),
                alerts={k: np.array([False, True, False]) for k in ARMS},
                pa=np.array([10000.]*3), lead=np.array([3]*3))
    from scripts.layer72_policy import cells
    cuts = {k: {g: dict(cut=.5, reason='validated', n=30, events=12)
                for g, _ in cells(data['lead'], data['pa'])} for k in ARMS}
    rows = changes(data, cuts)
    assert len(rows) == 4*96
    assert rows[0]['changed'] == 3 and not rows[0]['delta_hits'] and rows[0]['delta_false'] == -1
