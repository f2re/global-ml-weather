"""Frozen common windows for native GHCNh and actual-pressure IGRA scalars.

No measurements are interpolated onto standard levels, and inference reads only
past observations. Preparation references immutable admitted datasets; it neither
copies nor changes their observations or normalization statistics.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile

import numpy as np

from .observation_data import (
    ObservationDataset,
    START,
    TRAIN_END,
    VAL_END,
    END,
    EXTENDED_START,
    EXTENDED_TRAIN_END,
    EXTENDED_VAL_END,
    EXTENDED_END,
    UNITS as SURFACE_UNITS,
    campaign_bounds,
)
from .observation_training import digest, save
from .observations import utc
from .profile_training import ProfileDataset, bounded_records
from .profile_physics import _collocation, screen_humidity

BOUNDARIES = {'train': (START, TRAIN_END), 'validation': (TRAIN_END, VAL_END),
              'test': (VAL_END, END)}
BOUNDARIES_2023_2026 = {
    'train': (EXTENDED_START, EXTENDED_TRAIN_END),
    'validation': (EXTENDED_TRAIN_END, EXTENDED_VAL_END),
    'test': (EXTENDED_VAL_END, EXTENDED_END),
}
SCHEMA = 'joint-measured-observation-windows-1'
HOUR = timedelta(hours=1)


def _archive_boundaries(boundaries, archive_start, archive_end):
    if not isinstance(boundaries, Mapping) or set(boundaries) != set(BOUNDARIES):
        raise ValueError('Expected train, validation and test splits.')
    ordered = {}
    previous_end = archive_start
    for split in BOUNDARIES:
        interval = boundaries[split]
        if (not isinstance(interval, (tuple, list)) or len(interval) != 2
                or not all(isinstance(value, (datetime, str)) for value in interval)):
            raise ValueError('Each joint split needs two UTC endpoints.')
        begin, end = map(utc, interval)
        if not previous_end <= begin < end <= archive_end:
            raise ValueError('Joint splits overlap, are empty, or leave the native archive.')
        if (begin - archive_start) % HOUR or (end - archive_start) % HOUR:
            raise ValueError('Joint split endpoints must align with native hourly bins.')
        ordered[split] = (begin, end)
        previous_end = end
    return ordered


def common_windows(horizon_hours=72, issue_stride_hours=24, boundaries=None, *, archive_start=None):
    """Keep entire histories/targets inside frozen parts and IGRA group guards."""
    if (type(horizon_hours) is not int or horizon_hours < 3 or horizon_hours > 240
            or horizon_hours % 3 or type(issue_stride_hours) is not int
            or issue_stride_hours < 1):
        raise ValueError('Need a 3-hour horizon within 3..240 and positive issue stride.')
    if boundaries is None:
        boundaries = BOUNDARIES
    start_time = boundaries['train'][0] if archive_start is None else archive_start
    rows = []
    for split, (begin, end) in boundaries.items():
        # Existing IGRA admission excludes 42 hours beside every split boundary.
        issue = begin + timedelta(hours=54)
        while issue + timedelta(hours=horizon_hours + 42) < end:
            rows.append({'issue': issue.isoformat(), 'split': split,
                         'hour': (issue - start_time) // HOUR})
            issue += timedelta(hours=issue_stride_hours)
    return rows


def _validate_issue(issue, horizon_hours, *, guarded=True, boundaries=None, archive_start=None):
    if boundaries is None:
        boundaries = BOUNDARIES
    issue = utc(issue)
    start_time = boundaries['train'][0] if archive_start is None else archive_start
    offset = issue - start_time
    if offset % HOUR:
        raise ValueError('Native hourly dataset requires an integer-hour issue.')
    for split, (begin, end) in boundaries.items():
        if begin <= issue < end:
            guard = 42 if guarded else 0
            if (issue - timedelta(hours=12 + guard) < begin
                    or issue + timedelta(hours=horizon_hours + guard) >= end):
                raise ValueError('Joint forecast window crosses split/group guard.')
            return issue, split, offset // HOUR
    raise ValueError('Issue lies outside frozen observation archive.')


def admitted_profiles(rows, limit, *, policy=None, report=None, **segments):
    """Screen full causal scalars before sampling. Keep co-located T/q and U/V together."""
    if policy is None:
        return bounded_records(rows, limit, **segments)
    supported = [r for r in rows if 100 <= r['pressure_pa'] <= 100000]
    retained, qc = screen_humidity(supported, policy)
    candidates = bounded_records(retained, limit, **segments)
    if len(retained) > limit:
        pairs = {'temperature': 'specific_humidity', 'specific_humidity': 'temperature',
                 'u': 'v', 'v': 'u'}
        partners = {}
        for row in retained:
            if row['variable'] in pairs:
                key = (_collocation(row), row['variable'])
                if key[0] is not None:
                    partners[key] = row if key not in partners else None
        selected = {}
        for row in candidates:
            if row['observation_id'] in selected:
                continue
            key = _collocation(row) if row['variable'] in pairs else None
            peer = partners.get((key, pairs.get(row['variable'])))
            if peer is not None and partners.get((key, row['variable'])) is row:
                if len(selected) + 2 > limit:
                    continue
                selected[peer['observation_id']] = peer
            selected[row['observation_id']] = row
            if len(selected) == limit:
                break
        candidates = list(selected.values())
    if report is not None:
        report.update(qc, original_count=len(rows), outside_pressure_axis=len(rows) - len(supported),
                      sampled_count=len(candidates))
    return candidates


class JointObservationDataset:
    """Paired sources with a new horizon-specific, chronologically guarded index."""

    def __init__(self, path, profile_root=None, *, horizon_hours=72, issue_stride_hours=24, boundaries=None):
        self.bundle_path = None
        if profile_root is None:
            self.bundle_path = Path(path) / 'dataset.json'
            if self.bundle_path.is_symlink():
                raise ValueError('Joint manifest symlink is forbidden.')
            self.bundle_hash = digest(self.bundle_path)
            self.manifest = json.loads(self.bundle_path.read_text())
            if self.manifest.get('schema') != SCHEMA or self.manifest.get('data_kind') != 'real':
                raise ValueError('Wrong joint dataset schema or source kind.')
            horizon_hours = self.manifest['horizon_hours']
            issue_stride_hours = self.manifest['issue_stride_hours']
            path = self.manifest['surface_root']
            profile_root = self.manifest['profile_root']
            if boundaries is not None:
                raise ValueError('Cannot override the splits of a frozen joint manifest.')
            boundaries = self.manifest.get('boundaries')
        else:
            self.manifest = None
        self.surface = ObservationDataset(path)
        self.surface_start, train_end, validation_end, archive_end, _ = campaign_bounds(self.surface.campaign)
        if boundaries is None:
            boundaries = {'train': (self.surface_start, train_end),
                          'validation': (train_end, validation_end),
                          'test': (validation_end, archive_end)}
        self.boundaries = _archive_boundaries(boundaries, self.surface_start, archive_end)
        self.samples = common_windows(horizon_hours, issue_stride_hours, boundaries=self.boundaries,
                                      archive_start=self.surface_start)
        self.horizon_hours = horizon_hours
        self.lead_hours = list(range(3, horizon_hours + 1, 3))
        self.issue_stride_hours = issue_stride_hours
        self.profile = ProfileDataset(profile_root)
        self.fingerprint = {
            'surface_dataset_sha256': digest(self.surface.root / 'dataset.json'),
            'profile_dataset_sha256': self.profile.manifest_sha256,
            'surface_hourly_sha256': self.surface.manifest['hourly_sha256'],
            'surface_norm_sha256': self.surface.manifest['norm_sha256'],
            'profile_database_sha256': self.profile.manifest['database_sha256'],
            'horizon_hours': horizon_hours, 'issue_stride_hours': issue_stride_hours,
        }
        legacy_fingerprint = dict(self.fingerprint)
        self.fingerprint['boundaries_utc'] = {
            split: [begin.isoformat(), end.isoformat()]
            for split, (begin, end) in self.boundaries.items()
        }
        if self.manifest is not None:
            if (self.manifest.get('fingerprint') not in (self.fingerprint, legacy_fingerprint)
                    or self.manifest.get('samples') != self.samples):
                raise ValueError('Joint frozen identity or windows changed.')
        self.verify()

    def station_climatology_provenance(self):
        """Identify the exact eligible native hourly rows and their parent source."""
        begin, end = self.boundaries['train']
        # The bin ending at train start spans the preceding hour. Native
        # row zero may also contain earlier sub-hour measurements.
        first = (begin - self.surface_start) // HOUR + 1
        stop = (end - self.surface_start) // HOUR
        if first >= stop:
            raise ValueError('Joint train split has no complete hourly bins for station climatology.')
        return {
            'policy': 'joint-train-native-trailing-hourly-v2',
            'train_utc': self.fingerprint['boundaries_utc']['train'],
            'archive_origin_utc': self.surface_start.isoformat(),
            'native_rows': [first, stop],
            'surface_dataset_sha256': self.fingerprint['surface_dataset_sha256'],
            'surface_hourly_sha256': self.fingerprint['surface_hourly_sha256'],
            'station_admission_sha256': self.surface.manifest.get('admission_sha256'),
            'units': list(SURFACE_UNITS),
        }

    def verify(self):
        self.profile.verify()
        if self.surface.root.is_symlink():
            raise ValueError('Surface dataset symlink is forbidden.')
        if digest(self.surface.root / 'dataset.json') != self.fingerprint['surface_dataset_sha256']:
            raise ValueError('Surface dataset manifest changed.')
        for filename, key in (('hourly.npz', 'hourly_sha256'), ('norm.json', 'norm_sha256'),
                              ('observations.sqlite', 'records_sha256')):
            if ((self.surface.root / filename).is_symlink()
                    or digest(self.surface.root / filename) != self.surface.manifest[key]):
                raise ValueError('Surface dataset artifact changed.')
        for source in self.surface.manifest['sources']:
            if Path(source['path']).is_symlink() or digest(source['path']) != source['sha256']:
                raise ValueError('Surface source changed.')
        if self.bundle_path is not None and digest(self.bundle_path) != self.bundle_hash:
            raise ValueError('Joint manifest changed.')

    def issues(self, split, limit=None):
        if split not in self.boundaries:
            raise ValueError('Unknown joint dataset split.')
        rows = [utc(row['issue']) for row in self.samples if row['split'] == split]
        if limit is not None:
            if type(limit) is not int or limit < 1:
                raise ValueError('Issue limit must be a positive integer.')
            if len(rows) > limit:
                rows = [rows[i] for i in np.linspace(0, len(rows) - 1, limit, dtype=int)]
        return rows

    def forecast_history(self, issue, limit=2000, *, policy=None, report=None):
        """Return raw surface history/masks and scalars; never query future targets."""
        if type(limit) is not int or limit < 1:
            raise ValueError('Profile scalar limit must be a positive integer.')
        issue = utc(issue)
        hour, remainder = divmod(issue - self.surface_start, HOUR)
        if remainder or not 11 <= hour < len(self.surface.values):
            raise ValueError('Forecast history requires a supported integer-hour issue.')
        hours = np.arange(hour - 11, hour + 1)
        mask = self.surface.mask[hours] & (self.surface.available[hours] <= hour * 3600)
        values = np.where(mask, self.surface.values[hours], 0).astype(np.float32)
        profiles = admitted_profiles(self.profile.records(issue - timedelta(hours=12), issue, issue=issue),
                                     limit, policy=policy, report=report)
        return values, mask.copy(), profiles

    def sample(self, issue, limit=2000, *, target_horizon_hours=None, target_limit=None, policy=None, report=None):
        """Raw surface inputs/targets plus unmodified actual-pressure profile scalars."""
        if type(limit) is not int or limit < 1:
            raise ValueError('Profile scalar limit must be a positive integer.')
        target_limit = limit if target_limit is None else target_limit
        if type(target_limit) is not int or target_limit < 1:
            raise ValueError('Profile target limit must be a positive integer.')
        target_horizon = self.horizon_hours if target_horizon_hours is None else target_horizon_hours
        if type(target_horizon) is not int or not 3 <= target_horizon <= self.horizon_hours or target_horizon % 3:
            raise ValueError('Target horizon must fit the guarded joint forecast window.')
        issue, split, hour = _validate_issue(issue, self.horizon_hours, boundaries=self.boundaries,
                                             archive_start=self.surface_start)
        hours = np.arange(hour - 11, hour + 1)
        mask = self.surface.mask[hours] & (self.surface.available[hours] <= hour * 3600)
        inputs = np.where(mask, self.surface.values[hours], 0).astype(np.float32)
        target_hours = hour + np.asarray(self.lead_hours)
        targets = self.surface.values[target_hours].copy()
        target_mask = self.surface.mask[target_hours].copy()
        profile_inputs = admitted_profiles(
            self.profile.records(issue - timedelta(hours=12), issue, issue=issue, split=split),
            limit, policy=policy, report=report.setdefault('history', {}) if report is not None else None)
        profile_targets = admitted_profiles(
            self.profile.records(issue, issue + timedelta(hours=target_horizon), split=split),
            target_limit, policy=policy, report=report.setdefault('target', {}) if report is not None else None,
            segment_origin=issue if target_horizon > 6 else None,
            segment_hours=6 if target_horizon > 6 else None,
        )
        return inputs, mask.copy(), targets, target_mask, profile_inputs, profile_targets


def prepare_joint(surface_root, profile_root, output, *, horizon_hours=72, issue_stride_hours=24, boundaries=None):
    """Atomically publish a reference bundle; reuse only exactly matching inputs."""
    output = Path(output)
    dataset = JointObservationDataset(surface_root, profile_root, horizon_hours=horizon_hours,
                                      issue_stride_hours=issue_stride_hours, boundaries=boundaries)
    manifest = {'schema': SCHEMA, 'data_kind': 'real',
                'surface_root': str(dataset.surface.root.resolve()),
                'profile_root': str(dataset.profile.root.resolve()),
                'horizon_hours': horizon_hours, 'issue_stride_hours': issue_stride_hours,
                'boundaries': dataset.fingerprint['boundaries_utc'],
                'fingerprint': dataset.fingerprint, 'samples': dataset.samples,
                'input_hours': 12, 'lead_hours': dataset.lead_hours,
                'profile_operator': 'actual scalar pressure/location/time; no fabricated standard-level targets',
                'surface_operator': dataset.surface.manifest['operator'],
                'availability': dataset.surface.manifest['availability'],
                'scientific_acceptance': False, 'omega_supervision': False}
    if output.exists():
        existing = JointObservationDataset(output)
        comparable = {**existing.manifest, 'fingerprint': existing.fingerprint}
        comparable.setdefault('boundaries', existing.fingerprint['boundaries_utc'])
        if comparable != manifest:
            raise ValueError('Joint preparation differs; use a new dataset ID.')
        return existing.manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.joint-prepare-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'dataset'
        stage.mkdir()
        save(stage / 'dataset.json', manifest)
        dataset.verify()
        stage.rename(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface', required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--horizon-hours', type=int, default=72)
    parser.add_argument('--issue-stride-hours', type=int, default=24)
    parser.add_argument('--campaign', choices=('legacy_2021_2022', 'extended_2023_2026'), default='legacy_2021_2022')
    args = parser.parse_args(argv)
    boundaries = BOUNDARIES_2023_2026 if args.campaign == 'extended_2023_2026' else None
    prepare_joint(args.surface, args.profile, args.output, horizon_hours=args.horizon_hours,
                  issue_stride_hours=args.issue_stride_hours, boundaries=boundaries)


if __name__ == '__main__':
    main()
