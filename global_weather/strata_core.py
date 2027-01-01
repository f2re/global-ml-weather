"""STRATA72. Pressure-dependent graph tendencies and current-wind advection."""
import numpy as np
import torch
from torch import nn

from .anomaly_energy import regulate
from .anomaly_transport import transport
from .flow_core import FlowCore
from .joint_forecast_physics import G0
from .updated_transport import UpdatedTransport


class StrataCore(FlowCore):
    """Use the instantaneous predicted wind, with no access to later observations.

    Linear interpolation in log pressure controls two dimensionless amplitudes:
    tendency and the fraction of the advected field. Both have bounded learned
    corrections. The top-knot correction is tied to the last supported band.
    """

    def __init__(self, grid, shared, config, *, height=True, moving=True):
        super().__init__(grid, shared, decay=0., tendency=.125, advection=.0625)
        p = np.array(config['pressure_hpa'], dtype=float)
        gain = np.array([config['tendency'], config['advection']]).T
        if (p.shape != (5,) or gain.shape != (5, 2) or not np.isfinite(gain).all()
                or not (np.diff(p) < 0).all() or p[0] != 1000 or p[-1] != 1
                or (gain <= 0).any() or (gain[:, 1]*np.exp(.5) > 1).any()):
            raise ValueError('Invalid log-pressure knots or advection fraction')
        if not height:
            gain[:] = [.125, .0625]
        coord = -np.log(self.pressure.detach().cpu().numpy().astype(float)/100.)
        weights = np.stack([np.interp(coord, -np.log(p), v) for v in np.eye(len(p))], axis=1)
        self.register_buffer('blend', torch.as_tensor(weights, dtype=torch.float32), persistent=False)
        self.register_buffer('gain', torch.as_tensor(gain, dtype=torch.float32), persistent=False)
        self.adjustment = nn.Parameter(torch.zeros(4, 2), requires_grad=height)
        self.advector = UpdatedTransport(grid) if moving else None

    def amplitudes(self):
        adjust = torch.cat((self.adjustment, self.adjustment[-1:]), 0)
        return self.blend @ (self.gain * torch.exp(.5*torch.tanh(adjust)))

    def step(self, state, delta, a, index):
        """Index 0 uses the analysis wind, 23 uses the +69 h wind."""
        if type(index) is not int or not 0 <= index < 24:
            raise ValueError('Expected the beginning of a three-hour interval')
        state, scale = self.latent_step(state, delta, a)
        b, alpha = self.amplitudes().unsqueeze(-1).unbind(1)
        mass = self.supported_mass(a)
        if self.advector is None:
            moved = transport(delta, a)
        else:
            uv = a['background'][index, ..., 2:4] + delta[..., 2:4]
            moved = self.advector(delta, uv, mass > 0)
        proposal = (1-alpha)*delta + alpha*moved + .04*b*scale*torch.tanh(self.change(state))
        wind = regulate(delta[..., 2:4], proposal[..., 2:4], mass)
        return state, torch.cat((proposal[..., :2], wind, proposal[..., 4:]), -1)

    def rollout(self, a):
        state, delta = a['state'], a['delta']
        mass = self.supported_mass(a)
        for i in range(25):
            if i:
                state, delta = self.step(state, delta, a, i-1)
            frame, stations = self.decode(state, delta, a, i)
            energy = (delta[..., 2:4].double().square().sum(-1)*mass).sum(0)/(2*G0)
            yield frame, stations, energy
