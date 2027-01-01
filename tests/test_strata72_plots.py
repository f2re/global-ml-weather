import csv
from copy import deepcopy

import pytest

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import strata72_plots as plots


def fit(cfg):
    def metrics(profile, extra_weight):
        return dict(profile=profile, station=.4, tail=.8, extra=1.,
                    objective=profile+.2+.8*cfg['tail']+extra_weight, by_lead=[[10, 2, 1]]*24)

    history = {}
    for arm in plots.ARMS:
        weight = cfg['extra'] if arm == 'new' else 0.
        history[arm] = [dict(epoch=i, train=metrics(.3/i, weight),
                             validation=metrics(.2 if arm == 'standard' else .2/i, cfg['extra']))
                        for i in (1, 2)]
    selected = dict(standard=history['standard'][0], new=history['new'][1])
    identity = dict(plan=sha256(plots.PLAN), manifest=cfg['cache'], checkpoint=cfg['checkpoint'],
                    selection=cfg['selection'])
    return dict(identity=identity, history=history, selected=deepcopy(selected), test_targets_read=False)


def test_common_validation_loss_first_tie_and_support():
    cfg = read_json(plots.PLAN)
    assert plots.selected_epochs(fit(cfg), cfg) == dict(standard=1, new=2)
    swapped = fit(cfg)
    swapped['selected']['standard'] = swapped['history']['standard'][1]
    with pytest.raises(ValueError, match='earliest'):
        plots.selected_epochs(swapped, cfg)
    unmatched = fit(cfg)
    unmatched['history']['new'][0]['train']['by_lead'][0][0] += 1
    with pytest.raises(ValueError, match='support'):
        plots.selected_epochs(unmatched, cfg)
    for split in ('train', 'validation'):
        wrong = fit(cfg)
        wrong['history']['standard'][0][split]['objective'] += cfg['extra']
        with pytest.raises(ValueError, match='objective'):
            plots.selected_epochs(wrong, cfg)


def case():
    entry = dict(hours=list(plots.HOURS), pressure_hpa=list(plots.PRESSURE_HPA),
                 supported_cells=[1]*37, checked_steps=24, total_j=[1.]*5, total_alignment=[1.]*5,
                 level_j=[[1.]+[0.]*36 for _ in plots.HOURS],
                 alignment_to_initial=[[1.]+[None]*36 for _ in plots.HOURS])
    return {name: deepcopy(entry) for name in plots.VARIANTS}


def test_budget_requires_all_six_variants_and_all_24_steps():
    values = case()
    values['moving']['checked_steps'] = 23
    with pytest.raises(ValueError, match='budget'):
        plots.summarize({'t': values}, variants=plots.VARIANTS)
    del values['moving']
    with pytest.raises(ValueError, match='variants'):
        plots.summarize({'t': values}, variants=plots.VARIANTS)


def test_sealed_plot_inputs_and_undefined_energy(tmp_path, monkeypatch):
    cfg = read_json(plots.PLAN)
    keys = [plots.stamp(t, 'both') for t in plots.schedule(cfg)[0]]
    energy = tmp_path/'issued/energy.json'
    selection = tmp_path/'fit/selected.json'
    source = tmp_path/'issued/issued.json'
    atomic_json(energy, {k: case() for k in keys})
    atomic_json(selection, fit(cfg))
    seal = dict(test_read=False, plan=sha256(plots.PLAN), energy=sha256(energy), choice=sha256(selection),
                cases={k: dict(files=dict.fromkeys(cfg['variants'], 'test')) for k in keys})
    atomic_json(source, seal)
    for name in ('plot_training', 'plot_energy'):
        monkeypatch.setattr(plots, name, lambda path, *_: path.write_bytes(b'chart'))
    plots.run(tmp_path, sha256(source))
    out = tmp_path/'plots'
    budget = read_json(out/'energy.json')
    assert budget['choice'] == sha256(selection)
    assert budget['selected_epochs'] == dict(standard=1, new=2)
    assert set(budget['variants']) == set(cfg['variants'])-{'persistence', 'noaa'}
    assert budget['variants']['base']['total_j'] == [float(len(keys))]*5
    assert budget['files'] == {k: sha256(out/k) for k in ('levels.csv', 'training.png', 'energy.png')}
    with (out/'levels.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6*37*5
    assert rows[1]['fraction'] == rows[1]['median_alignment'] == ''
    with pytest.raises(FileExistsError):
        plots.run(tmp_path, sha256(source))
    atomic_json(selection, {})
    with pytest.raises(ValueError, match='Changed input'):
        plots.run(tmp_path, sha256(source))
    atomic_json(source, dict(seal, test_read=True))
    with pytest.raises(ValueError, match='receipt'):
        plots.run(tmp_path, sha256(source))
