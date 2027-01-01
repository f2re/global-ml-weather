"""Offline checks for station selection, freeze-before-fetch and isolated accounting."""
from types import SimpleNamespace
import zipfile

import pytest

from global_weather.pipeline.io import atomic_json, read_json, sha256
from scripts import net72_fetch, strata72_panel as panel


def station(i, **changes):
    return dict(dict(id=f'XXM{i:08d}', first_year=2005, last_year=2026,
                     latitude=-89 + 15*(i//24), longitude=-179 + 15*(i % 24)), **changes)


def test_rank_by_cell_keep_first_eligible_id_and_never_fill_missing_cells():
    rows = [station(i) for i in range(51)]
    rows += [station(0, id='AAM00000000', first_year=2006), station(0, id='ABM00000001', last_year=2025),
             station(0, id='ACX00000000'), station(0, id='ZZM00000000')]
    actual = panel.select(reversed(rows), [station(1)['id']])
    assert actual['eligible_cells'] == 50
    # The 48 floored ranks in [0,49] skip ranks 24 and 48.
    assert actual['ids'] == [station(i)['id'] for i in range(51) if i not in (1, 25, 49)]
    with pytest.raises(ValueError, match='Insufficient'):
        panel.select(rows[:48], [station(1)['id']])


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root, net, upper = [tmp_path/k for k in ('root', 'net', 'upper')]
    for path in (root, net, upper):
        path.mkdir()
    for name in ('PLAN', 'NET', 'PANEL'):
        monkeypatch.setattr(panel, name, tmp_path/(name+'.json'))
    monkeypatch.setattr(panel.shutil, 'disk_usage', lambda _: SimpleNamespace(free=2**40))
    ids = [station(i)['id'] for i in range(54)]
    atomic_json(panel.NET, dict(holdout=[ids[0]], new_sites=[ids[1]]))
    cache = net/'cache/manifest.json'
    atomic_json(cache, dict(config=sha256(panel.NET), test_read=False,
                            windows=[dict(input_sites=[ids[2]], target_sites=[ids[3]])]))
    atomic_json(panel.PLAN, dict(budget=dict(igra_bytes=500_000_000), cache=sha256(cache)))
    inventory = upper/'igra2-station-list.txt'
    inventory.write_bytes(b'inventory')
    listing = net/'independent-final.json'
    atomic_json(listing, dict(inventory=sha256(inventory), ids=[ids[4]], excluded=[ids[5], 'ABC-DEF']))
    atomic_json(panel.PANEL, dict(roster_sha=sha256(listing)))
    monkeypatch.setattr(panel, 'external_sites', lambda _: [ids[4]])
    monkeypatch.setattr(panel.igra, 'station_inventory', lambda _: [station(i) for i in range(54)])
    fmt = net/'igra-format.txt'
    fmt.write_bytes(b'format')
    monkeypatch.setattr(panel, 'FORMAT', sha256(fmt))
    receipt = dict(url=panel.igra.FORMAT_URL, bytes=fmt.stat().st_size, sha256=sha256(fmt))
    atomic_json(net/'igra-ledger.json', dict(records={'igra-format.txt': dict(receipt=receipt)}))
    calls = []

    def download(url, path, *, network, max_bytes, attempts=1):
        assert read_json(root/'fresh/roster.json')['ids'] == ids[6:]
        assert url == panel.igra.BASE+f'data/data-y2d/{path.stem}-data-beg2026.txt.zip'
        if not path.exists():
            assert network and attempts == 1
            calls.append(path.stem)
            if path.stem == ids[6] and calls.count(path.stem) == 1:
                raise ValueError('No archive')
            with zipfile.ZipFile(path, 'x') as archive:
                archive.writestr(path.stem+'-data.txt', f'#{path.stem} 2026 01 01\n')
        assert path.stat().st_size <= max_bytes
        return dict(url=url, bytes=path.stat().st_size, sha256=sha256(path))

    monkeypatch.setattr(net72_fetch, 'download', download)
    return root, net, upper, calls


def test_roster_before_network_and_no_substitution_or_duplicate_billing(inputs, capsys):
    root, net, upper, calls = inputs
    old = sha256(net/'igra-ledger.json')
    panel.acquire(root, net, upper, network=True)
    folder = root/'fresh'
    index = folder/'holdout/index.json'
    assert capsys.readouterr().out.splitlines()[-1] == 'Fresh '+sha256(index)
    assert set(read_json(index)['absent']) == {station(6)['id']}
    assert len(read_json(index)['sources']) == 47
    assert panel.validate_sites(root, net) == sorted(calls)
    ledger = folder/'ledger.json'
    digest = sha256(ledger)
    assert sum(r['charged'] for r in read_json(ledger)['records'].values()) <= 500_000_000
    panel.acquire(root, net, upper, network=True)
    assert len(calls) == 48 and sha256(ledger) == digest and sha256(net/'igra-ledger.json') == old
    atomic_json(folder/'roster.json', dict(ids=[]))
    with pytest.raises(ValueError, match='Changed sealed'):
        panel.acquire(root, net, upper, network=True)
    assert len(calls) == 48


def test_invalid_inventory_or_permission_stops_before_fetch(inputs):
    root, net, upper, calls = inputs
    with pytest.raises(ValueError, match='network'):
        panel.acquire(root, net, upper, network=False)
    (upper/'igra2-station-list.txt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed IGRA inventory'):
        panel.acquire(root, net, upper, network=True)
    assert not calls and not (root/'fresh').exists()


def test_retry_only_absent_preserves_ledger_and_index(inputs, capsys):
    root, net, upper, calls = inputs
    panel.acquire(root, net, upper, network=True)
    parent = root/'fresh'
    index = parent/'holdout/index.json'
    original = sha256(index)
    ledger = sha256(parent/'ledger.json')
    missing = next(iter(read_json(index)['absent']))
    panel.acquire(root, net, upper, network=True, retry=original)
    recovered = parent/'holdout/recovered.json'
    child = read_json(recovered)
    assert child['parent'] == original and not child['absent'] and len(child['sources']) == 48
    assert child['roster'] == read_json(index)['roster']
    assert panel.validate_sites(root, net, recovered=True) == sorted(set(calls))
    assert capsys.readouterr().out.splitlines()[-1] == 'Recovered '+sha256(recovered)
    book = read_json(parent/'retry-ledger.json')
    assert set(book['records']) == {missing+'.zip'}
    assert book['base_charged'] == sum(r['charged'] for r in read_json(parent/'ledger.json')['records'].values())
    assert book['base_charged'] + book['limit'] == 500_000_000
    assert sum(r['charged'] for r in book['records'].values()) <= book['limit']
    panel.acquire(root, net, upper, network=True, retry=original)
    assert len(calls) == 49 and calls[-1] == missing
    assert sha256(index) == original and sha256(parent/'ledger.json') == ledger
    child['sources'].pop(missing)
    atomic_json(recovered, child)
    with pytest.raises(ValueError, match='recovered panel'):
        panel.validate_sites(root, net, recovered=True)


@pytest.mark.parametrize('changed', ['ledger', 'roster', 'parent', 'archive'])
def test_refuse_changed_inputs_before_retry(inputs, changed):
    root, net, upper, calls = inputs
    panel.acquire(root, net, upper, network=True)
    parent = root/'fresh'
    index = parent/'holdout/index.json'
    original = sha256(index)
    site = next(iter(read_json(index)['sources']))
    if changed == 'ledger':
        book = read_json(parent/'ledger.json')
        book['records'][site+'.zip']['charged'] -= 1
        atomic_json(parent/'ledger.json', book)
    if changed == 'roster':
        atomic_json(parent/'roster.json', dict(ids=[]))
    if changed == 'parent':
        original = '0'*64
    if changed == 'archive':
        (parent/'holdout'/(site+'.zip')).write_bytes(b'changed')
    with pytest.raises(ValueError):
        panel.acquire(root, net, upper, network=True, retry=original)
    assert len(calls) == 48
    assert not (parent/'holdout/recovered.json').exists()
