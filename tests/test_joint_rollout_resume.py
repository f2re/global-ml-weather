from copy import deepcopy

import pytest

from global_weather.joint_observation_training import (
    MESH8_72H_RESUME_SOURCE_SHA256,
    WIND_PILOT_EPOCH_2,
    WIND_PILOT_SOURCE_COMMIT,
    WIND_PILOT_TRAINER_SHA256,
    _is_authorized_mesh8_72h_resume,
    _is_authorized_wind_pilot_resume,
    _joint_source_hashes,
)


@pytest.fixture
def reviewed_transition():
    previous = {
        'epoch': 4500,
        'best_epoch': 4500,
        'identity': {
            'experiment_id': 'joint-mesh8-training-4500',
            'experiment_role': 'mesh8_research_training',
            'grid_level': 8,
            'config': {'rollout_hours': 3, 'learning_rate': 1e-4},
        },
    }
    ref = {'epoch': 4500, 'sha256': MESH8_72H_RESUME_SOURCE_SHA256}
    expected = {
        'experiment_id': 'joint-mesh8-training-72h',
        'experiment_role': 'mesh8_research_training',
        'grid_level': 8,
        'config': {'rollout_hours': 72, 'learning_rate': 5e-5},
    }
    return previous, ref, expected


def test_allows_only_the_reviewed_mesh8_3h_to_72h_checkpoint(reviewed_transition):
    assert _is_authorized_mesh8_72h_resume(*reviewed_transition)


@pytest.mark.parametrize(
    ('path', 'value'),
    [
        (('identity', 'config', 'rollout_hours'), 6),
        (('identity', 'experiment_id'), 'joint-mesh8-training-4000'),
        (('epoch',), 4499),
        (('best_epoch',), 4499),
    ],
)
def test_rejects_other_source_horizons_and_epochs(reviewed_transition, path, value):
    previous, ref, expected = deepcopy(reviewed_transition)
    target = previous
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert not _is_authorized_mesh8_72h_resume(previous, ref, expected)


@pytest.mark.parametrize(
    ('path', 'value'),
    [
        (('config', 'rollout_hours'), 48),
        (('config', 'learning_rate'), 1e-5),
        (('experiment_id',), 'joint-mesh8-training-1000'),
        (('experiment_role',), 'mesh8_end_to_end_qualification'),
        (('grid_level',), 7),
    ],
)
def test_rejects_other_target_experiments(reviewed_transition, path, value):
    previous, ref, expected = deepcopy(reviewed_transition)
    target = expected
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert not _is_authorized_mesh8_72h_resume(previous, ref, expected)


def test_rejects_a_different_checkpoint_hash(reviewed_transition):
    previous, ref, expected = deepcopy(reviewed_transition)
    ref['sha256'] = '0' * 64
    assert not _is_authorized_mesh8_72h_resume(previous, ref, expected)


def test_resume_schedule_keys_allow_edge_chunk_size(reviewed_transition):
    previous, ref, expected = deepcopy(reviewed_transition)
    previous['identity']['config']['edge_chunk_size'] = 32768
    expected['config']['edge_chunk_size'] = 16384
    assert _is_authorized_mesh8_72h_resume(previous, ref, expected)


@pytest.fixture(params=['control', 'direct'])
def wind_transition(request):
    experiment = 'measured-profile-mesh4-241-wind-training-' + request.param
    config = {'epochs': 2, 'patience': 2, 'learning_rate': 2e-4,
              'physical_policy': {'bias_weight': 0.15}, 'direct_wind_momentum': request.param == 'direct'}
    expected = {
        'experiment_id': experiment, 'commit': 'continuation', 'config': {**config, 'epochs': 10, 'patience': 10},
        'joint_source_sha256': _joint_source_hashes(config), 'station_climatology_path': 'copy/station.npz',
        'station_climatology_sha256': 'station-hash', 'norm_sha256': 'norm-hash', 'device': 'cuda',
    }
    prior = {**expected, 'commit': WIND_PILOT_SOURCE_COMMIT, 'config': config,
             'station_climatology_path': 'original/station.npz',
             'joint_source_sha256': {**expected['joint_source_sha256'],
                                     'joint_observation_training.py': WIND_PILOT_TRAINER_SHA256}}
    return {'identity': prior, 'epoch': 2, 'best_epoch': 2}, {'epoch': 2, 'sha256': WIND_PILOT_EPOCH_2[experiment]}, expected


def test_allows_copied_wind_checkpoint_and_unchanged_training_recipe(wind_transition):
    assert _is_authorized_wind_pilot_resume(*wind_transition)


@pytest.mark.parametrize('field', ['device', 'norm_sha256', 'station_climatology_sha256'])
def test_wind_resume_rejects_changed_numerical_identity(wind_transition, field):
    previous, ref, expected = wind_transition
    expected[field] = 'changed'
    assert not _is_authorized_wind_pilot_resume(previous, ref, expected)


def test_wind_resume_pins_archived_checkpoint_and_other_sources(wind_transition):
    previous, ref, expected = wind_transition
    assert not _is_authorized_wind_pilot_resume(previous, {**ref, 'sha256': '0' * 64}, expected)
    previous['identity']['joint_source_sha256']['joint_observation_model.py'] = '0' * 64
    assert not _is_authorized_wind_pilot_resume(previous, ref, expected)


def test_wind_resume_rejects_schedule_that_changes_optimizer_or_loss(wind_transition):
    previous, ref, expected = wind_transition
    assert not _is_authorized_wind_pilot_resume(
        previous, ref, {**expected, 'config': {**expected['config'], 'learning_rate': 1e-3}})
    expected['config']['physical_policy'] = {'bias_weight': 0.0}
    assert not _is_authorized_wind_pilot_resume(previous, ref, expected)

