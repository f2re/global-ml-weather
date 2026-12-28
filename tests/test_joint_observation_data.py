"""Causality and chronological windows for the joint observation adapter."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from global_weather.joint_observation_data import (
    BOUNDARIES, JointObservationDataset, START, common_windows, _validate_issue,
)
from global_weather.observations import utc


@pytest.mark.parametrize('horizon', [72, 240])
def test_windows_preserve_full_declared_horizon_and_profile_guards(horizon):
    rows = common_windows(horizon)
    assert {row['split'] for row in rows} == set(BOUNDARIES)
    for row in rows:
        begin, end = BOUNDARIES[row['split']]
        issue = utc(row['issue'])
        assert issue - timedelta(hours=54) >= begin
        assert issue + timedelta(hours=horizon + 42) < end
        assert _validate_issue(issue, horizon)[1] == row['split']


@pytest.mark.parametrize('horizon', [0, 1, 73, 241, True])
def test_invalid_horizon_rejected(horizon):
    with pytest.raises(ValueError):
        common_windows(horizon)


def test_old_short_window_cannot_be_reused_at_longer_horizon():
    _, end = BOUNDARIES['train']
    issue = end - timedelta(hours=140)
    _validate_issue(issue, 72)
    with pytest.raises(ValueError, match='crosses'):
        _validate_issue(issue, 240)


def _adapter(profile):
    dataset = JointObservationDataset.__new__(JointObservationDataset)
    dataset.boundaries = BOUNDARIES
    dataset.surface_start = START
    dataset.horizon_hours = 72
    dataset.lead_hours = list(range(3, 73, 3))
    values = np.ones((200, 1, 6), dtype=np.float32)
    mask = np.ones_like(values, dtype=bool)
    available = np.zeros_like(values)
    dataset.surface = SimpleNamespace(values=values, mask=mask, available=available)
    dataset.profile = profile
    return dataset


def test_forecast_only_reads_past_and_masks_late_surface_measurement():
    issue = START + timedelta(hours=60)
    calls = []

    class Profile:
        def records(self, begin, end, **kwargs):
            calls.append((begin, end, kwargs))
            assert end <= issue
            assert kwargs['issue'] == issue
            return []

    dataset = _adapter(Profile())
    dataset.surface.available[60, 0, 0] = 61 * 3600
    dataset.surface.values[61:] = np.nan
    values, mask, profiles = dataset.forecast_history(issue)
    assert values.shape == (12, 1, 6)
    assert values[-1, 0, 0] == 0
    assert not mask[-1, 0, 0]
    assert np.isfinite(values).all()
    assert profiles == []
    assert calls == [(issue - timedelta(hours=12), issue, {'issue': issue})]


def test_profile_scalar_actual_pressure_time_and_identity_preserved():
    issue = START + timedelta(hours=60)
    measurement = {'pressure_pa': 84231.0, 'variable': 'temperature',
                   'observation_id': 'real-scalar-id',
                   'observed_at': (issue + timedelta(minutes=17)).isoformat()}

    class Profile:
        def records(self, begin, end, **kwargs):
            return [] if kwargs.get('issue') else [measurement]

    dataset = _adapter(Profile())
    x, xm, y, ym, profile_inputs, profile_targets = dataset.sample(issue)
    assert x.shape == xm.shape == (12, 1, 6)
    assert y.shape == ym.shape == (24, 1, 6)
    assert profile_inputs == []
    assert profile_targets == [measurement]
    assert profile_targets[0] is measurement


def test_forecast_refuses_fractional_hour_instead_of_rounding():
    dataset = _adapter(None)
    with pytest.raises(ValueError, match='integer-hour'):
        dataset.forecast_history(START + timedelta(hours=60, minutes=17))


@pytest.fixture
def native_archive(tmp_path, monkeypatch):
    from global_weather import joint_observation_data as joint
    from global_weather.observation_data import campaign_bounds

    def make(campaign='extended_2023_2026'):
        surface_root = tmp_path / 'surface'
        surface_root.mkdir(exist_ok=True)
        (surface_root / 'dataset.json').write_text('{}')
        start, _, _, _, hours = campaign_bounds(campaign)
        values = np.zeros((hours, 1, 6), dtype=np.float32)
        surface = SimpleNamespace(
            root=surface_root, campaign=campaign, values=values,
            mask=np.zeros_like(values, dtype=bool), available=np.zeros_like(values),
            manifest={'hourly_sha256': 'surface-hours', 'norm_sha256': 'surface-norm',
                      'operator': 'native', 'availability': 'recorded'},
        )
        profile = SimpleNamespace(root=tmp_path / 'profile', manifest_sha256='profile-manifest',
                                  manifest={'database_sha256': 'profile-data'},
                                  records=lambda *args, **kwargs: [])
        monkeypatch.setattr(joint, 'ObservationDataset', lambda path: surface)
        monkeypatch.setattr(joint, 'ProfileDataset', lambda path: profile)
        monkeypatch.setattr(joint.JointObservationDataset, 'verify', lambda self: None)
        return surface, profile, start

    return make


def _custom_boundaries():
    return {
        'train': (utc('2023-08-01T00:00:00Z'), utc('2024-07-01T00:00:00Z')),
        'validation': (utc('2024-07-01T00:00:00Z'), utc('2025-07-01T00:00:00Z')),
        'test': (utc('2025-07-01T00:00:00Z'), utc('2026-10-01T00:00:00Z')),
    }


@pytest.mark.parametrize('campaign', ['legacy_2021_2022', 'extended_2023_2026'])
def test_dataset_defaults_follow_native_campaign(native_archive, campaign):
    from global_weather.observation_data import campaign_bounds

    surface, profile, start = native_archive(campaign)
    _, train_end, _, _, _ = campaign_bounds(campaign)
    dataset = JointObservationDataset(surface.root, profile.root)
    provenance = dataset.station_climatology_provenance()
    assert provenance['train_utc'] == [start.isoformat(), train_end.isoformat()]
    assert provenance['native_rows'] == [1, (train_end - start) // timedelta(hours=1)]
    assert dataset.fingerprint['boundaries_utc']['train'] == provenance['train_utc']


def test_native_row_zero_does_not_enter_station_climatology(native_archive, tmp_path):
    from global_weather.joint_observation_training import _station_climatology

    surface, profile, _ = native_archive()
    surface.values[:3, 0, :] = np.array([100, 10, 12])[:, None]
    surface.mask[:3, 0, :] = True
    dataset = JointObservationDataset(surface.root, profile.root)
    station = _station_climatology(dataset, tmp_path / 'station_climatology.npz', allow_fit=True)
    np.testing.assert_array_equal(station.monthly[0, 0], 11)
    np.testing.assert_array_equal(station.std, 1)


def test_custom_split_uses_archive_indices_and_train_only_station_climatology(native_archive, tmp_path):
    from global_weather.joint_observation_training import _station_climatology

    surface, profile, archive_start = native_archive()
    boundaries = _custom_boundaries()
    dataset = JointObservationDataset(surface.root, profile.root, boundaries=boundaries)

    def write(when, value):
        index = (utc(when) - archive_start) // timedelta(hours=1)
        surface.values[index] = value
        surface.mask[index] = True

    write('2023-08-01T00:00:00Z', 100)   # Trailing bin overlaps the pre-train period.
    write('2023-08-05T00:00:00Z', 10)
    write('2023-08-06T00:00:00Z', 12)
    write('2024-07-01T00:00:00Z', 101)   # The shared cutoff belongs to validation.
    write('2024-08-01T00:00:00Z', 30)    # Native campaign used this value to fit.
    issue = utc('2023-08-05T00:00:00Z')
    x, xm, *_ = dataset.sample(issue)
    h, hm, _ = dataset.forecast_history(issue)
    assert xm[-1].all() and hm[-1].all()
    np.testing.assert_array_equal(x[-1], 10)
    np.testing.assert_array_equal(h[-1], x[-1])
    first = dataset.samples[0]
    assert first['hour'] == (utc(first['issue']) - archive_start) // timedelta(hours=1)

    path = tmp_path / 'station_climatology.npz'
    climatology = _station_climatology(dataset, path, allow_fit=True)
    assert climatology.monthly[7, 0, 0] == 11
    np.testing.assert_array_equal(climatology.std, 1)
    assert climatology.metadata['joint_train_provenance'] == dataset.station_climatology_provenance()

    frozen = _station_climatology(dataset, path, allow_fit=False)
    np.testing.assert_array_equal(frozen.monthly, climatology.monthly)
    boundaries['train'] = (boundaries['train'][0], utc('2024-07-02T00:00:00Z'))
    boundaries['validation'] = (boundaries['train'][1], boundaries['validation'][1])
    changed = JointObservationDataset(surface.root, profile.root, boundaries=boundaries)
    assert changed.fingerprint != dataset.fingerprint
    with pytest.raises(ValueError, match='provenance'):
        _station_climatology(changed, path, allow_fit=True)


@pytest.mark.parametrize('change', ['overlap', 'fractional', 'outside', 'naive'])
def test_dataset_rejects_invalid_splits(native_archive, change):
    surface, profile, _ = native_archive()
    boundaries = _custom_boundaries()
    if change == 'overlap':
        boundaries['validation'] = (utc('2024-06-30T00:00:00Z'), boundaries['validation'][1])
    elif change == 'fractional':
        boundaries['train'] = (utc('2023-08-01T00:30:00Z'), boundaries['train'][1])
    elif change == 'outside':
        boundaries['test'] = (boundaries['test'][0], utc('2026-10-01T01:00:00Z'))
    else:
        boundaries['train'] = ('2023-08-01T00:00:00', boundaries['train'][1])
    with pytest.raises(ValueError, match='split|Timezone-aware'):
        JointObservationDataset(surface.root, profile.root, boundaries=boundaries)


def test_station_climatology_requires_provenance_for_reuse_and_frozen_load(native_archive, tmp_path):
    from global_weather.joint_observation_training import _frozen_station_climatology, _station_climatology
    from global_weather.station_climatology import StationClimatology

    surface, profile, _ = native_archive()
    dataset = JointObservationDataset(surface.root, profile.root)
    path = tmp_path / 'station_climatology.npz'
    with pytest.raises(ValueError, match='missing'):
        _station_climatology(dataset, path, allow_fit=False)
    StationClimatology(np.ones((12, 1, 6)), np.ones(6)).save(path)
    with pytest.raises(ValueError, match='provenance'):
        _station_climatology(dataset, path, allow_fit=True)
    with pytest.raises(ValueError, match='provenance'):
        _frozen_station_climatology(dataset, {'station_climatology_path': str(path)})


def test_historical_dataset_manifest_still_loads_when_archive_indices_match(native_archive, tmp_path):
    import json

    from global_weather.joint_observation_data import prepare_joint

    surface, profile, _ = native_archive('legacy_2021_2022')
    bundle = tmp_path / 'bundle'
    manifest = prepare_joint(surface.root, profile.root, bundle)
    manifest['fingerprint'].pop('boundaries_utc')
    (bundle / 'dataset.json').write_text(json.dumps(manifest))
    restored = JointObservationDataset(bundle)
    assert restored.fingerprint['boundaries_utc'] == manifest['boundaries']
    assert prepare_joint(surface.root, profile.root, bundle) == manifest


def test_frozen_joint_rejects_missing_and_unknown_source_paths():
    from global_weather.joint_observation_model import ARCHITECTURE
    from global_weather.joint_observation_training import _restore_joint_checkpoint

    for sources in ({}, {'../outside.py': '0' * 64}):
        identity = {'architecture': ARCHITECTURE, 'joint_source_sha256': sources}
        with pytest.raises(ValueError, match='source map'):
            _restore_joint_checkpoint('must-not-read-dataset', identity, {'identity': identity}, '0' * 64)



def test_joint_warm_start_binds_checkpoint_and_rejects_other_training_lineage(tmp_path):
    import torch

    from global_weather.joint_observation_training import _load_joint_warm_start
    from global_weather.observation_training import digest
    from global_weather.pipeline.io import digest as digest_payload

    path = tmp_path / 'state.pt'
    expected = {
        'architecture': 'joint-measured-physical-v2',
        'joint_fingerprint': {'archive': 'expected'},
        'joint_source_sha256': {'decoder.py': 'expected'},
        'grid_fingerprint': 'grid',
        'norm_sha256': 'profile',
        'station_climatology_provenance': {'train_utc': ['first', 'last']},
        'station_climatology_sha256': 'station',
        'climatology_sha256': None,
        'static_fingerprint': None,
    }
    torch.save({'identity': expected, 'epoch': 4}, path)
    _, lineage = _load_joint_warm_start(path, expected, 'cpu')
    assert lineage == {'checkpoint_sha256': digest(path), 'identity_sha256': digest_payload(expected), 'epoch': 4}
    for key in ('joint_fingerprint', 'joint_source_sha256'):
        torch.save({'identity': {**expected, key: {}}, 'epoch': 4}, path)
        with pytest.raises(ValueError, match='Warm-start joint source, data or normalization'):
            _load_joint_warm_start(path, expected, 'cpu')


def test_dataset_sample_segments_profile_targets_over_multi_segment_horizon():
    issue = START + timedelta(hours=60)
    dense = [{'pressure_pa': 50000.0, 'variable': 'temperature', 'observation_id': f'dense-{i}',
              'observed_at': (issue + timedelta(hours=1)).isoformat()} for i in range(60)]
    sparse = [{'pressure_pa': 50000.0, 'variable': 'temperature', 'observation_id': 'rare-seg5',
               'observed_at': (issue + timedelta(hours=33)).isoformat()}]

    class Profile:
        def records(self, begin, end, **kwargs):
            return [] if kwargs.get('issue') else dense + sparse

    dataset = _adapter(Profile())
    *_, profile_targets = dataset.sample(issue, limit=1, target_limit=10)
    assert len(profile_targets) == 10
    assert any(r['observation_id'] == 'rare-seg5' for r in profile_targets)


def test_segmented_rollout_loss_averages_active_profile_segments(monkeypatch):
    import torch
    from global_weather import joint_observation_training as jtrain
    from global_weather.grid import build_pyramid
    from global_weather.joint_observation_model import JointObservationModel
    from global_weather.profile_physics import parse_policy

    class Norm:
        humidity_transform = 'identity'
        def arrays(self):
            return np.tile([270., .003, 0., 0., 30000.], (37, 1)), np.tile([10., .003, 10., 10., 10000.], (37, 1)), np.ones((37, 5), bool)
        def at(self, variable, pressure):
            return 0., 1., True
        def normalize(self, variable, value, pressure):
            return np.asarray(float(value) / 100.)

    net = JointObservationModel(build_pyramid(0)[0], Norm(), [[0., 0.]], np.ones(6), np.ones((12, 1, 6)), hidden=8)
    net.physical_policy = parse_policy({'architecture': 'hydrostatic_flow'})
    net.train()
    issue = START + timedelta(hours=60)
    target_seg0 = [{'variable': 'temperature', 'pressure_pa': 85000., 'value': 270.,
                    'latitude': 0., 'longitude': 0., 'observed_at': (issue + timedelta(hours=3)).isoformat(),
                    'available_at': issue.isoformat()}]
    target_seg1 = [{'variable': 'temperature', 'pressure_pa': 85000., 'value': 271.,
                    'latitude': 0., 'longitude': 0., 'observed_at': (issue + timedelta(hours=9)).isoformat(),
                    'available_at': issue.isoformat()}]

    class StubDataset:
        def __init__(self, t_list):
            self.t_list = t_list
        def sample(self, *args, **kwargs):
            x = np.zeros((12, 1, 6), np.float32); m = np.ones_like(x, bool)
            y = np.zeros((24, 1, 6), np.float32); ym = np.ones_like(y, bool)
            return x, m, y, ym, [], self.t_list

    monkeypatch.setattr(
        jtrain, 'objective',
        lambda m, frames, rows: (
            frames[-1].profiles[..., :5].sum() * 0 + (2.0 if rows[0]['value'] == 270. else 4.0),
            [1, 0, 0, 0, 0],
        ),
    )
    p_single, *_ = jtrain._batch(net, StubDataset(target_seg0), issue, 100, 12, do_backward=True)
    p_both, _, counts, *_ = jtrain._batch(net, StubDataset(target_seg0 + target_seg1), issue, 100, 9,
                                        do_backward=True)
    assert float(p_single) == pytest.approx(2.0, abs=1e-6)
    assert float(p_both) == pytest.approx(3.0, abs=1e-6)
    assert counts.tolist() == [2, 0, 0, 0, 0]
    net.eval()
    with torch.no_grad():
        p_eval, *_ = jtrain._batch(net, StubDataset(target_seg0 + target_seg1), issue, 100, 9,
                                  segmented_validation=True)
    assert float(p_eval) == pytest.approx(float(p_both), abs=1e-6)


def test_joint_prescreens_full_level_before_sampling_and_keeps_pairs():
    from global_weather.joint_observation_data import admitted_profiles
    from global_weather.profile_physics import parse_policy

    def scalar(name, value, p=50000):
        return dict(profile_id='launch', latitude=60., longitude=20., observed_at=START.isoformat(),
                    variable=name, observation_id=f'{name}/{p}', value=value, pressure_pa=p)

    policy = parse_policy({'humidity_min_pressure_pa': 30000.})
    rows = [scalar('temperature', 245.), scalar('specific_humidity', .05),
            scalar('specific_humidity', .001, 29000), scalar('temperature', 290., 101000),
            scalar('u', 5.), scalar('v', 6.)]
    report = {}
    admitted = admitted_profiles(rows, 3, policy=policy, report=report)
    assert sorted(row['variable'] for row in admitted) == ['temperature', 'u', 'v']
    assert report['outside_pressure_axis'] == 1
    assert report['reasons']['humidity_paired_thermodynamic_gross_error'] == 1
    assert report['reasons']['humidity_explicit_pressure_sensitivity_exclusion'] == 1
    assert admitted_profiles(rows[-2:], 1, policy=policy) == []
    rows = [scalar('temperature', 285.), scalar('specific_humidity', .003)] + rows[-2:]
    for limit in (2, 3):
        result = admitted_profiles(rows, limit, policy=policy)
        assert {r['variable'] for r in result} in ({'u', 'v'}, {'temperature', 'specific_humidity'})
