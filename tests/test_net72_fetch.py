"""Offline contract tests for IGRA sampling, quota and restart."""
from types import SimpleNamespace
import zipfile

import pytest

from scripts import net72_fetch as fetch


@pytest.mark.parametrize('sites', [
    [], ['XXM00000999'] * 2, ['../unsafe'], ['USM00072403'],
    ['AEM00041217'], ['USM00072451'], ['XXM00000998'],
])
def test_excludes_reused_or_invalid_sites(sites):
    with pytest.raises(ValueError):
        fetch.roster({'new_sites': sites}, ['XXM00000998'])


@pytest.fixture
def offline(tmp_path, monkeypatch):
    root = tmp_path / 'input'
    plan = tmp_path / 'plan.json'
    site = 'XXM00000999'
    fetch.atomic_json(plan, {'budget': {'igra_bytes': 130000000}, 'new_sites': [site]})
    monkeypatch.setattr(fetch, 'PLAN', plan)
    monkeypatch.setattr(fetch.shutil, 'disk_usage', lambda _: SimpleNamespace(free=2**40))
    fmt = tmp_path / 'fmt'
    fmt.write_bytes(b'format')
    monkeypatch.setattr(fetch, 'FORMAT', fetch.sha256(fmt))
    calls = []

    def download(url, path, *, network, max_bytes, attempts=1):
        if not path.exists():
            assert network and attempts == 1
            assert url.startswith(fetch.igra.BASE)
            calls.append(url)
            if url == fetch.igra.FORMAT_URL:
                path.write_bytes(fmt.read_bytes())
            else:
                with zipfile.ZipFile(path, 'x') as archive:
                    archive.writestr(site + '-data.txt', f'#{site} 2026 01 01\n')
        assert path.stat().st_size <= max_bytes
        return dict(url=url, bytes=path.stat().st_size, sha256=fetch.sha256(path))

    monkeypatch.setattr(fetch, 'download', download)
    return root, calls


def test_resume_does_not_repeat_requests_and_checks_hash(offline):
    root, calls = offline
    with pytest.raises(ValueError, match='network'):
        fetch.acquire(root, network=False)
    fetch.acquire(root, network=True)
    fetch.acquire(root, network=True)
    assert len(calls) == 3
    assert '/data-y2d/' in calls[1] and '/data-por/' in calls[2]
    assert fetch.read_json(root / 'history/index.json')['sources']['XXM00000999']['url'] == calls[2]
    data = root / 'y2d/XXM00000999.zip'
    data.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed archived'):
        fetch.acquire(root, network=True)
    assert len(calls) == 3


def test_budget_prevents_request_and_empty_history_fails(offline):
    root, calls = offline
    cfg = fetch.read_json(fetch.PLAN)
    cfg['budget']['igra_bytes'] = 12_000_000
    fetch.atomic_json(fetch.PLAN, cfg)
    with pytest.raises(ValueError, match='No usable archives'):
        fetch.acquire(root, network=True)
    assert len(calls) == 2
    assert 'budget' in fetch.read_json(root / 'history/index.json')['absent']['XXM00000999']
    book = fetch.read_json(root / 'igra-ledger.json')
    assert sum(x['charged'] for x in book['records'].values()) <= book['limit']


def test_resume_after_lost_process_conservatively_charges_unsettled_request(offline):
    root, calls = offline
    sites, banned = fetch.roster(fetch.read_json(fetch.PLAN), [])
    pending = f'y2d/{sites[0]}.zip'
    amount = fetch.LIMITS['y2d'] + fetch.BLOCK
    fetch.atomic_json(root / 'igra-ledger.json', dict(plan=fetch.sha256(fetch.PLAN),
                      excluded=banned, limit=130000000, records={pending: dict(pending=True, charged=amount)}))
    with pytest.raises(ValueError, match='No usable archives'):
        fetch.acquire(root, network=True)
    assert len(calls) == 2 and '/data-por/' in calls[-1]
    entry = fetch.read_json(root / 'igra-ledger.json')['records'][pending]
    assert entry['charged'] == amount and 'Interrupted' in entry['error']
