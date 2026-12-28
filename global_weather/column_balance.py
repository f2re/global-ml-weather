"""Research-only joint projection of decoded temperature and geopotential."""
from contextlib import contextmanager
from unittest.mock import patch

import torch

from .profile_physics import EPSILON, RD
from .joint_forecast_physics import G0


def reconcile(t, q, raw_phi, pressure, std_t, std_phi, above):
    """Minimise squared standardized changes at fixed q subject to hydrostatics.

    Each row of C enforces Phi[i+1]-Phi[i] = h[i]*(Tv[i]+Tv[i+1]).
    For X=(T,Phi), solve X' = X-S² Cᵀ(C S² Cᵀ)⁻¹ C X. S denotes
    model scales, not observation uncertainties. Masked lower levels do not
    enter the normal equations. Extrapolate their *model* Phi downwards for
    the internal decoder only, without adding any observed targets.
    """
    if (t.ndim != 2 or t.shape != q.shape or t.shape != raw_phi.shape
            or above.shape != t.shape or above.dtype != torch.bool
            or any(v.shape != (t.shape[1],) for v in (pressure, std_t, std_phi))
            or t.shape[1] < 2 or not above[:, -1].all() or (above[:, :-1] & ~above[:, 1:]).any()):
        raise ValueError("Expected contiguous atmospheric columns")
    if (not all(torch.isfinite(v).all() for v in (t, q, raw_phi, pressure, std_t, std_phi))
            or (pressure <= 0).any() or (pressure[1:] >= pressure[:-1]).any()
            or (std_t <= 0).any() or (std_phi <= 0).any() or (t <= 0).any()
            or ((q < 0) | (q >= 1)).any()):
        raise ValueError("Invalid thermodynamic column or scales")
    p = pressure.double()
    h = RD * .5 * torch.log(p[:-1] / p[1:])
    virtual = 1 + (1 / EPSILON - 1) * q.double()
    active = above[:, :-1]
    left, right = h * virtual[:, :-1], h * virtual[:, 1:]
    var_t, var_phi = std_t.double().square(), std_phi.double().square()
    diag = (left.square()*var_t[:-1] + right.square()*var_t[1:]
            + var_phi[:-1] + var_phi[1:])
    off = (right[:, :-1]*left[:, 1:]*var_t[1:-1] - var_phi[1:-1]) * active[:, :-1]
    matrix = (torch.diag_embed(torch.where(active, diag, 1.))
              + torch.diag_embed(off, 1) + torch.diag_embed(off, -1))
    rhs = raw_phi.double().diff() - left*t[:, :-1] - right*t[:, 1:]
    dual = torch.linalg.solve(matrix, (rhs * active).unsqueeze(-1)).squeeze(-1)
    pad = torch.nn.functional.pad
    new_t = t.double() + var_t * (pad(left * dual, (0, 1)) + pad(right * dual, (1, 0)))
    phi = raw_phi.double() + var_phi * (pad(dual, (0, 1)) - pad(dual, (1, 0)))
    tv = new_t * virtual
    thickness = pad((h * (tv[:, :-1] + tv[:, 1:])).cumsum(-1), (1, 0))
    start = above.long().argmax(-1, keepdim=True)
    phi = torch.where(above, phi, thickness + (phi-thickness).gather(1, start))
    if not torch.isfinite(phi).all() or not (new_t > 0).all():
        raise FloatingPointError("Invalid joint projection")
    return new_t.to(t.dtype), phi.to(raw_phi.dtype)


@contextmanager
def joint_column(model):
    """Apply the same projection at analysis, each physical step and publication."""
    # The direct step calls super()._decode, whereas publication invokes
    # model._decode. Intercept their shared parent, only for this instance.
    from .joint_observation_model import JointObservationModel
    original = JointObservationModel._decode

    def decode(instance, state, issue, lead):
        frame = original(instance, state, issue, lead)
        if instance is not model:
            return frame
        fields = frame.profiles
        raw = model.head(state[..., :model.hidden])[..., 4]*model.std[:, 4] + model.mean[:, 4]
        support = fields[..., 4] >= G0 * model.terrain_elevation_m[:, None]
        t, phi = reconcile(fields[..., 0], fields[..., 1], raw, model.pressure_pa,
                           model.std[:, 0], model.std[:, 4], support)
        frame.profiles = torch.cat((t[..., None], fields[..., 1:4], phi[..., None], fields[..., 5:]), -1)
        return frame

    with patch.object(JointObservationModel, '_decode', decode):
        yield model
