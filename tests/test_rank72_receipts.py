"""Verify the historical manifests opened dynamically by both RANK72 replays."""
import pytest

from global_weather.pipeline.io import sha256
from scripts.cross72_audit import BASE, PREVIOUS
from scripts.prepare_qc_retraining import pinned


@pytest.mark.parametrize('cohort,digest', [
    ('exchange', '25e627cf18600002d7b206a6e4ee1aeec1bc5563de53a59ab73bca3fce24e42c'),
    ('late', '534e54b4aab4749500323bd959a73e802bbef3db1ade2a4d2fc2cef1ba5a93a7'),
    ('high', 'b6fcc5545b989173dec67749c33dd33257ecca153ecc1bfa2945eb5dd09c8812'),
])
def test_panel_manifest_matches_original_issuance(cohort, digest):
    folder = BASE/PREVIOUS[cohort]
    record = pinned(folder/'results.json', digest)
    origin = folder.parent if cohort == 'high' else folder
    assert record['issued'] == sha256(origin/'issued/issued.json')
    refs = record['panel_hashes' if cohort == 'high' else 'panels_sha256']
    assert {'main', 'external', 'previous', 'fresh'} <= refs.keys()
    assert all(len(bytes.fromhex(h)) == 32 for h in refs.values())
