"""Fixed-flow, three-hour semi-Lagrangian transport for the METEO72 experiment."""
import numpy as np
import torch

from .anomaly_core import AnomalyCore
from .anomaly_energy import regulate
from .grid import EARTH_RADIUS_M
from .joint_forecast_physics import G0
from .profile_innovation import basis


def stencil(grid, winds, above):
    """Backtrack along a great circle with the initial flow in m/s.

    Rotate tangent vectors from the three donor cells to the destination.
    Log humidity and scalar anomalies use the same convex weights. No
    extrapolation through terrain. Zero flow leaves the field unchanged.
    """
    r = grid.xyz
    local = basis(r, np.arctan2(r[:, 1], r[:, 0]))
    if (winds.shape != (*above.shape, 2) or above.shape[0] != len(r)
            or not np.isfinite(winds[above]).all() or above.dtype != bool):
        raise ValueError('Invalid analysis support')
    v = np.einsum('ijk,ikl->ijl', np.where(above[..., None], winds, 0.), local)
    theta = np.linalg.norm(v, axis=-1, keepdims=True) * (10800 / EARTH_RADIUS_M)
    if (theta >= np.pi/2).any():
        raise ValueError('Departure outside local hemisphere')
    departure = r[:, None]*np.cos(theta) - v*(10800/EARTH_RADIUS_M)*np.sinc(theta/np.pi)
    d, src = grid.tree.query(departure, k=3)
    k = np.arange(above.shape[1])[None, :, None]
    active = above[..., None] & above[src, k]
    exact = d[..., :1] < 1e-10
    weight = active * np.where(exact, d < 1e-10, 1/np.maximum(d, 1e-10)**2)
    empty = weight.sum(-1) == 0
    src[..., 0] = np.where(empty, np.arange(len(r))[:, None], src[..., 0])
    weight[..., 0] += empty
    weight /= weight.sum(-1, keepdims=True)
    origin = r[src]
    target = r[:, None, None, :]
    dot = (origin*target).sum(-1)
    tangent = local[src, 0]
    transported = tangent - ((tangent*target).sum(-1)/(1+dot))[..., None]*(origin+target)
    rotation = np.einsum('ijkd,iad->ijka', transported, local)
    return dict(donor=torch.from_numpy(src*above.shape[1]+k),
                weight=torch.as_tensor(weight, dtype=torch.float32),
                rotation=torch.as_tensor(rotation, dtype=torch.float32))


def transport(x, a):
    donors = x.flatten(0, 1)[a['donor']]
    c, s = a['rotation'].unbind(-1)
    u, v = donors[..., 2:4].unbind(-1)
    turn = torch.stack((c*u-s*v, s*u+c*v), -1)
    values = torch.cat((donors[..., :2], turn, donors[..., 4:]), -1)
    return (a['weight'][..., None]*values).sum(-2)


def prepare(grid, a, terrain):
    bg = a['background'][0].numpy()
    above = bg[..., 4] >= G0*terrain.cpu().numpy()[:, None]
    flow = bg[..., 2:4]+a['delta'][..., 2:4].numpy()
    return dict(a, **stencil(grid, flow, above), tau=2*a['tau'])


class TransportCore(AnomalyCore):
    """No new analysis after t0. Project wind energy against the pre-transport level."""
    def __init__(self, grid, shared):
        super().__init__(grid, shared, False)

    def step(self, state, delta, a):
        state, proposal = super().step(state, transport(delta, a), a)
        wind = regulate(delta[..., 2:4], proposal[..., 2:4], self.supported_mass(a))
        return state, torch.cat((proposal[..., :2], wind, proposal[..., 4:]), -1)
