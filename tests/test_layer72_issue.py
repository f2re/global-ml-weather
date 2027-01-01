import numpy as np
import pytest

from scripts.layer72_calendar import times
from scripts.layer72_issue import issue, validate_panel


@pytest.mark.parametrize('split', ['validation', 'test'])
def test_require_all_issues_and_identical_order(split):
    dates = times(split)
    cases = {t.isoformat(): dict(pairs=1, events=1) for t in dates}
    data = dict(month=np.array([t.month for t in dates]), issue=np.arange(len(dates)), event=np.ones(len(dates), bool))
    validate_panel(data, cases, split)
    with pytest.raises(ValueError):
        validate_panel(data, dict(reversed(cases.items())), split)
    with pytest.raises(ValueError):
        validate_panel(dict(data, issue=data['issue']*0), cases, split)
    with pytest.raises(ValueError):
        validate_panel(dict(data, event=~data['event']), cases, split)


def test_test_requires_prior_seal_and_rejects_replay(tmp_path):
    args = (tmp_path, *([None]*7))
    with pytest.raises(ValueError, match='sealed policy'):
        issue(*args, split='test')
    with pytest.raises(ValueError, match='sealed policy'):
        issue(*args, split='validation', policy_sha='a'*64)
    (tmp_path/'test.npz').touch()
    with pytest.raises(FileExistsError):
        issue(*args, split='test', policy_sha='a'*64)
