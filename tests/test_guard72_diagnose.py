"""Post-hoc threshold ceiling and verification provenance."""
import numpy as np
import pytest

from scripts.guard72_diagnose import attainable, link


def test_tied_labels_cannot_be_split_and_precisely_five_points_passes():
    y = np.arange(20) < 19
    base = np.ones(20, dtype=bool)
    assert attainable(y, base, np.ones(20)) is False
    assert attainable(y, base, y.astype(float)) is True
    assert attainable(y, y, y.astype(float)) is None
    assert attainable(y, base, np.arange(20.)) is False
    with pytest.raises(ValueError):
        attainable(y, base, np.full(20, np.nan))


def test_single_successful_issuance_log(tmp_path):
    log = tmp_path/'issue.log'
    cases = {str(i): {'maps': {'expanded_guard': 'sha'}} for i in range(22)}
    log.write_text('commit\n' + ''.join(f'Issued {key} sha\n' for key in cases)
                   + 'Issued GUARD72 a\n' + ''.join(f'Matched {key}\n' for key in cases) + 'Retrospective b 123\n')
    log.with_suffix('.rc').write_text('0\n')
    audit = dict(issued='a', retrospective='b', heads='c')
    issued = dict(commit='commit', heads='c', cases=cases)
    link(log, audit, issued)
    with pytest.raises(ValueError):
        link(log, dict(audit, retrospective='x'), issued)
    log.with_suffix('.rc').write_text('124\n')
    with pytest.raises(ValueError):
        link(log, audit, issued)
