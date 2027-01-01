"""STABLE72. Modulate HIGH72 anomaly exchange by initial bulk stability."""
from numbers import Real

import numpy as np
import torch

from .exchange_core import ExchangeCore
from .exchange_diagnostics import exchange_diagnostics
from .flow_core import FlowCore
from .interlevel_energy import exchange_start, interlevel
from .joint_forecast_physics import CP_DRY, G0
from .profile_physics import EPSILON, RD
from .vertical import PRESSURE_HPA


def _boundary(fraction, upper_hpa):
    if (not isinstance(fraction, Real) or isinstance(fraction, bool)
            or not 0 <= fraction <= .04):
        raise ValueError('Expected a maximum mixing fraction in [0, 0.04]')
    start = exchange_start(upper_hpa)
    if PRESSURE_HPA[start] > 100:
        raise ValueError('STABLE72 exchange cannot extend below the 100 hPa surface')
    return start


@torch.no_grad()
def stability_fractions(profile, mass, fraction=.04, *, upper_hpa=100, mask=None):
    """Compute time-independent fractions for all 36 adjacent interfaces.

    Inputs are the physical initial analysis T [K], q [kg/kg], U and V
    [m/s], Phi [m²/s²], and layer weights A*dp [m² Pa]. An optional
    per-channel analysis mask can close interfaces even for finite fields.
    A forecast cell is a model estimate, not a measured profile.

    With upward differences, dz = dPhi/g, theta_v = T (1+(1/eps-1)q)
    (1000 hPa/p)^(Rd/cp), N² = g dtheta_v / (mean(theta_v) dz) and
    S² = (dU²+dV²)/dz², both frequencies squared are in s^-2.
    Multiply both by dz² before forming the dimensionless ratio. The
    hypothesis is a smooth suppression 1/(1+4 Ri) for stable layers,
    where Ri = N²/S². The factor four gives half the cap at Ri = 1/4.
    Overturning permits the full cap. With zero shear, neutral or stable
    interfaces stay closed. Missing, subterranean or inverted pairs close.
    """
    start = _boundary(fraction, upper_hpa)
    if (mass.ndim != 2 or mass.shape[1] != len(PRESSURE_HPA)
            or profile.shape != (*mass.shape, 5) or profile.device != mass.device
            or not mass.is_floating_point() or not profile.is_floating_point()):
        raise ValueError('Expected aligned analysis and weights on the 37-level grid')
    if mask is not None and (mask.shape != profile.shape or mask.dtype != torch.bool
                             or mask.device != profile.device):
        raise ValueError('Expected a Boolean mask per analysis channel')
    x = profile[:, start:].double()
    m = mass[:, start:]
    t, q, u, v, phi = x.unbind(-1)
    valid = torch.isfinite(x).all(-1) & torch.isfinite(m) & (m > 0) & (t > 0) & (q >= 0) & (q < 1)
    if mask is not None:
        valid &= mask[:, start:].all(-1)
    p = x.new_tensor(PRESSURE_HPA[start:])
    theta = t * (1 + (1/EPSILON - 1)*q) * (1000/p)**(RD/CP_DRY)
    dphi = phi.diff()
    mean = .5*(theta[:, :-1] + theta[:, 1:])
    buoyancy = dphi * theta.diff() / mean
    shear = u.diff().square() + v.diff().square()
    opened = (valid[:, :-1] & valid[:, 1:] & (dphi > 0)
              & torch.isfinite(buoyancy) & torch.isfinite(shear))
    denom = shear + 4*buoyancy.clamp_min(0)
    ratio = torch.where(buoyancy < 0, 1., shear / torch.where(denom > 0, denom, 1.))
    edges = torch.where(opened, fraction * ratio, 0.)
    # Full indexing gives zero immediately below the lower open boundary.
    return torch.nn.functional.pad(edges, (start, 0))


class StableCore(ExchangeCore):
    """Exchange projected wind anomalies only. No thermal or mass feedback."""

    def __init__(self, grid, shared, fraction, *, upper_hpa=100):
        _boundary(fraction, upper_hpa)
        super().__init__(grid, shared, fraction, upper_hpa=upper_hpa)

    @torch.no_grad()
    def fractions(self, a):
        """Use the initial pre-readout analysis, never a later forecast or target."""
        bg, d = a['background'][0], a['delta']
        x = bg + d
        # Invert the stored log ratio. Invalid q closes the edge before any
        # decoder clamping or column projection can hide the invalid input.
        x[..., 1] = (bg[..., 1] + .0001)*d[..., 1].exp() - .0001
        support = self.supported_mass(a) * (x[..., 4] >= G0*self.terrain[:, None])
        return stability_fractions(x, support, self.fraction, upper_hpa=self.upper_hpa,
                                   mask=a.get('analysis_mask'))

    def advance(self, state, delta, a):
        state, projected = FlowCore.step(self, state, delta, a)
        before = projected[..., 2:4]
        after = interlevel(before, self.supported_mass(a), self.fraction,
                           upper_hpa=self.upper_hpa, edge_fraction=self.fractions(a))
        return state, torch.cat((projected[..., :2], after, projected[..., 4:]), -1), before


@torch.no_grad()
def evolve(net, analysis):
    """Issue 25 fields and audit all 24 steps against the initial coefficients."""
    state, d = analysis['state'], analysis['delta']
    winds, regulated, profiles = [d[..., 2:4]], [], []
    for i in range(25):
        if i:
            state, d, pre = net.advance(state, d, analysis)
            regulated.append(pre)
            winds.append(d[..., 2:4])
        profiles.append(net.decode(state, d, analysis, i)[0])
    x = torch.stack(profiles).cpu().numpy()
    if (not np.isfinite(x[..., :5]).all() or (x[..., 0] <= 0).any()
            or (x[..., 1] < 0).any() or (x[..., 1] >= 1).any()):
        raise FloatingPointError('Invalid trajectory')
    edges = net.fractions(analysis) if isinstance(net, StableCore) else None
    budget = exchange_diagnostics(net.supported_mass(analysis), winds, regulated, net.fraction,
                                  upper_hpa=net.upper_hpa, edge_fraction=edges)
    if edges is not None:
        values = edges[:, exchange_start(net.upper_hpa):].cpu()
        budget['exchange']['stability'] = dict(
            scheme='initial_bulk_ri', interfaces=values.numel(),
            active=int((values > 0).sum()), at_cap=int(((values > 0) & (values == net.fraction)).sum()),
            mean_fraction=float(values.mean()) if values.numel() else None,
            max_fraction=float(values.max()) if values.numel() else None)
    return x, budget
