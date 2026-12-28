"""Joint spherical evolution of profile and station anomalies, three-hour steps."""
import numpy as np
import torch
from torch import nn

from .anomaly_energy import regulate
from .column_balance import reconcile
from .joint_forecast_physics import G0
from .joint_observation_model import JointObservationModel
from .model import GraphOps
from .profile_physics import EPSILON, RD, pressure_layer_thickness


def project(x, pressure, std, terrain):
    """Joint projection through 10 hPa, then upward model thickness only."""
    edge = 31
    terrain_phi = G0*terrain[:, None]
    # Lower disconnected pieces cannot constrain the contiguous upper column.
    above = torch.flip(torch.cummin((x[..., 4] >= terrain_phi).flip(1).int(), 1).values, (1,)).bool()
    s = slice(None, edge+1)
    t, phi = reconcile(x[:, s, 0], x[:, s, 1], x[:, s, 4], pressure[s],
                       std[s, 0], std[s, 4], above[:, s])
    temp = torch.cat((t, x[:, edge+1:, 0]), 1)
    tv = temp[:, edge:].double()*(1+(1/EPSILON-1)*x[:, edge:, 1].double())
    p = pressure[edge:].double()
    dz = .5*RD*(tv[:, :-1]+tv[:, 1:])*torch.log(p[:-1]/p[1:])
    geopotential = torch.cat((phi, (phi[:, -1:].double()+dz.cumsum(1)).to(x.dtype)), 1)
    return torch.cat((temp[..., None], x[..., 1:4], geopotential[..., None]), -1)


class AnomalyCore(nn.Module):
    """Train the original dynamic and tendency maps in a new anomaly recurrence."""

    def __init__(self, grid, shared, controlled):
        super().__init__()
        self.controlled = controlled
        self.graph = GraphOps(grid)
        h = shared['dynamic']['weight'].shape[0]
        self.dynamic = nn.Linear(4*h, h)
        self.tendency = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.Tanh())
        self.surface = nn.Sequential(nn.Linear(2*h+3, h), nn.GELU(), nn.Linear(h, 6))
        for name in ('dynamic', 'tendency', 'surface'):
            getattr(self, name).load_state_dict(shared[name])
        self.feedback = nn.Linear(5, h, bias=False)
        self.change = nn.Linear(h, 5)
        nn.init.normal_(self.change.weight, std=.003)
        nn.init.zeros_(self.change.bias)
        for name in ('std', 'pressure', 'terrain', 'surface_std', 'cells', 'xyz'):
            self.register_buffer(name, shared[name].cpu(), persistent=False)
        if (self.pressure.shape != (37,) or self.pressure[31] != 1000 or self.std.shape != (37, 5)
                or not (self.std > 0).all() or not (self.surface_std > 0).all()):
            raise ValueError('Incompatible levels or scales')
        widths = pressure_layer_thickness(self.pressure.numpy())
        mass = torch.tensor(grid.areas_m2[:, None]*np.asarray(widths)[None, :], dtype=torch.float64)
        if not torch.isfinite(mass).all() or (mass <= 0).any():
            raise ValueError('Invalid spherical quadrature')
        self.register_buffer('mass', mass, persistent=False)
        self.log_station_tau = nn.Parameter(torch.tensor([12.,24.,9.,9.,36.,36.]).log())

    def supported_mass(self, a):
        """Use the same analysis-time geometric support throughout each trajectory."""
        return self.mass * (a['background'][0, ..., 4] >= G0*self.terrain[:, None])

    def step(self, state, delta, a):
        """A latent graph update with vertical exchange and physical-unit anomaly feedback."""
        std = self.std
        scale = torch.cat((std[:, :1], torch.ones_like(std[:, 1:2]), std[:, 2:]), 1)
        signal = self.feedback(torch.tanh(delta/scale))
        vertical = .5*(torch.cat((state[:, :1], state[:, :-1]), 1)
                       + torch.cat((state[:, 1:], state[:, -1:]), 1))
        inputs = torch.cat((state, self.graph.neighbours(state), vertical, a['forcing']+signal), -1)
        state = state + .1*self.tendency(torch.tanh(self.dynamic(inputs)))
        # Additive anomalies except for specific humidity (log ratio).
        proposed = delta*torch.exp(-3/a['tau']) + .04*scale*torch.tanh(self.change(state))
        wind = regulate(delta[..., 2:4], proposed[..., 2:4], self.supported_mass(a), enabled=self.controlled)
        return state, torch.cat((proposed[..., :2], wind, proposed[..., 4:]), -1)

    def decode(self, state, delta, a, index, columns=None):
        bg = a['background'][index]
        x = bg + delta
        humidity = ((bg[..., 1]+.0001)*delta[..., 1].exp()-.0001).clamp_min(0)
        raw = torch.cat((x[..., :1], humidity[..., None], x[..., 2:]), -1)
        # Training can solve just the columns queried by H. This is a readout,
        # not a crop of the global prognostic state or feedback from any target.
        if columns is None:
            result = project(raw, self.pressure, self.std, self.terrain)
        else:
            selected = project(raw[columns], self.pressure, self.std, self.terrain[columns])
            result = torch.zeros_like(raw).index_copy(0, columns, selected)
        profiles = torch.cat((result, torch.full_like(result[..., :1], torch.nan)), -1)
        ctx = torch.cat((state.mean(1)[self.cells], state[self.cells, 0], self.xyz), -1)
        forecast = self.surface(ctx)
        blend = torch.exp(-(3*index+a['age'])/self.log_station_tau.exp())*(a['age'] < 12)
        station = a['monthly'][index]+self.surface_std*(forecast+blend*(a['latest']-forecast))
        return profiles, JointObservationModel._physical_surface(station)

    def rollout(self, a):
        state, delta = a['state'], a['delta']
        for i in range(25):
            if i:
                state, delta = self.step(state, delta, a)
            frame, stations = self.decode(state, delta, a, i)
            yield frame, stations, (delta[..., 2:4].double().square().sum(-1)*self.supported_mass(a)).sum(0)/(2*G0)
