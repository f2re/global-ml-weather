"""Independent controls for the NET72 three-hour anomaly update."""
from math import isfinite
from numbers import Real

import torch

from .anomaly_core import AnomalyCore
from .anomaly_energy import regulate
from .anomaly_transport import stencil, transport
from .joint_forecast_physics import G0


def prepare_flow(grid, a, terrain):
    """Build a fixed-flow stencil once on CPU, before moving the analysis.

    Level winds in m/s are the sum of the initial background and increment.
    Trace each departure 10 800 s back along the sphere. The initial background
    geopotential (m²/s²) and terrain (m) define the same support as supported_mass.
    This mask never supplies a target pressure. Neither the analysis nor its
    decay times in hours are changed.
    """
    bg, delta, tau = a['background'][0], a['delta'], a['tau']
    if any(x.device.type != 'cpu' for x in (bg, delta, tau)):
        raise ValueError('Prepare the flow stencil on the CPU analysis')
    if (bg.shape != (grid.n_cells, 37, 5) or delta.shape != bg.shape
            or terrain.shape != (grid.n_cells,)):
        raise ValueError('Expected a global 37-level initial profile and aligned terrain')
    if tau.shape != (37, 5) or not torch.isfinite(tau).all() or not (tau > 0).all():
        raise ValueError('Expected finite positive tau in hours')
    terrain = terrain.detach().cpu()
    if not torch.isfinite(terrain).all() or not torch.isfinite(bg[..., 4]).all():
        raise ValueError('Nonfinite flow support')
    above = bg[..., 4] >= G0*terrain[:, None]
    winds = bg[..., 2:4].detach() + delta[..., 2:4].detach()
    return dict(a, **stencil(grid, winds.numpy(), above.numpy()))


class FlowCore(AnomalyCore):
    """Factor the free evolution into advection, decay, learned change and projection.

    For A = (1-alpha) delta + alpha transport(delta), the proposal is
    A exp(-3 decay/tau) + 0.04 tendency scale tanh(change(state_next)).
    Alpha mixes the stationary and transported fields on each isobar. The
    resulting transport is diffusive and does not enforce tracer conservation.
    Scales are in K, log humidity ratio, m/s, m/s and m²/s² respectively.
    The wind projection removes any gain in mass-weighted anomaly energy
    relative to the beginning of the step, including gains from transport.
    """

    def __init__(self, grid, shared, *, decay=1., tendency=1., advection=0.):
        for value in (decay, tendency, advection):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError('Flow controls must be finite nonnegative numbers')
        if advection > 1:
            raise ValueError('Expected a convex advection fraction')
        super().__init__(grid, shared, controlled=True)
        self.decay = float(decay)
        self.tendency_scale = float(tendency)
        self.advection = float(advection)

    def latent_step(self, state, delta, a):
        """Advance the original latent graph using the unmodified incoming anomaly."""
        std = self.std
        scale = torch.cat((std[:, :1], torch.ones_like(std[:, 1:2]), std[:, 2:]), 1)
        signal = self.feedback(torch.tanh(delta/scale))
        vertical = .5*(torch.cat((state[:, :1], state[:, :-1]), 1)
                       + torch.cat((state[:, 1:], state[:, -1:]), 1))
        inputs = torch.cat((state, self.graph.neighbours(state), vertical, a['forcing']+signal), -1)
        state = state + .1*self.tendency(torch.tanh(self.dynamic(inputs)))
        return state, scale

    def step(self, state, delta, a):
        if self.advection and not {'donor', 'weight', 'rotation'}.issubset(a):
            raise ValueError('Missing frozen flow stencil')
        state, scale = self.latent_step(state, delta, a)
        proposed = delta
        if self.advection:
            proposed = (1-self.advection)*delta + self.advection*transport(delta, a)
        if self.decay:
            proposed = proposed*torch.exp((-3*self.decay)/a['tau'])
        if self.tendency_scale:
            proposed = proposed + (.04*self.tendency_scale)*scale*torch.tanh(self.change(state))
        wind = regulate(delta[..., 2:4], proposed[..., 2:4], self.supported_mass(a))
        return state, torch.cat((proposed[..., :2], wind, proposed[..., 4:]), -1)
