import pytest
import torch

from global_weather.column_balance import reconcile
from global_weather.profile_physics import EPSILON, RD


def test_joint_projection_closes_and_respects_buried_levels():
    p = torch.tensor([100000., 80000., 50000., 10000.], dtype=torch.float64)
    st, sp = torch.ones_like(p)*5, torch.ones_like(p)*500
    t = torch.full((2, 4), 270., dtype=p.dtype)
    q = torch.ones_like(t)*.003
    thick = RD*270*(1+(1/EPSILON-1)*.003)*torch.log(p[:-1]/p[1:])
    phi = torch.nn.functional.pad(thick.cumsum(-1), (1, 0)).repeat(2, 1)
    mask = torch.ones_like(t, dtype=torch.bool)
    mask[1, 0] = False
    phi[1, 0] = -900000.
    x, y = reconcile(t, q, phi, p, st, sp, mask)
    torch.testing.assert_close(x, t)
    torch.testing.assert_close(y[1], y[0])
    phi[:, -1] += 1000.
    x, y = reconcile(t, q, phi, p, st, sp, mask)
    assert (x[:, -1] > t[:, -1]).all()
    tv = x*(1+(1/EPSILON-1)*q)
    torch.testing.assert_close(y.diff(), RD*.5*(tv[:, :-1]+tv[:, 1:])*torch.log(p[:-1]/p[1:]))
    mask[0, 2] = False
    with pytest.raises(ValueError):
        reconcile(t, q, phi, p, st, sp, mask)
