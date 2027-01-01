"""Three-hour semi-Lagrangian anomaly transport using the current wind."""
from math import pi, sqrt

import numpy as np
import torch
from torch import nn

from .anomaly_transport import transport
from .grid import EARTH_RADIUS_M, SphereGrid
from .profile_innovation import basis
from .vertical import PRESSURE_HPA


def _lookup(grid: SphereGrid, scale: int):
    """Index departure points, so large displacements need no host fallback.

    Round unit Cartesian coordinates to a lattice of spacing 1/scale.
    If r is the half diagonal of a voxel and d3 the third neighbour distance
    at its centre, the third distance anywhere in the voxel is <= d3 + r.
    By the triangle inequality all three donors lie within d3 + 2r of the
    centre. Use the largest such count as a fixed width for device gathers.
    """
    side = 2 * scale + 1
    radius = sqrt(3) / (2 * scale) + 1e-7
    xyz = np.indices((side, side, side)).reshape(3, -1).T / scale - 1
    shell = np.abs(np.linalg.norm(xyz, axis=1) - 1) <= radius
    centres = xyz[shell]
    third = grid.tree.query(centres, k=3)[0][:, 2]
    counts = grid.tree.query_ball_point(centres, third + 2 * radius, return_length=True)
    cells = grid.tree.query(centres, k=int(counts.max()))[1]
    bins = np.zeros(len(shell), dtype=np.int64)
    bins[shell] = np.arange(len(centres))
    return torch.from_numpy(bins), torch.from_numpy(cells)


class UpdatedTransport(nn.Module):
    """Trace back from each cell on each isobar using the current U,V in m/s.

    Velocity is held constant along a great circle for one 10 800 s step.
    The caller supplies a fresh wind each step and a separate terrain mask.
    Donors use inverse squared chord distance after a three-neighbour search.
    An empty set retains the local anomaly. The convex interpolation is
    diffusive and is not a conservative flux or an energy projection.
    Gradients follow the transported values with fixed paths per step.
    """

    def __init__(self, grid: SphereGrid):
        super().__init__()
        if grid.level > 4:
            raise ValueError('Departure index is budgeted for Mesh-4 and smaller')
        self.scale = 2 ** (grid.level + 1)
        bins, neighbours = _lookup(grid, self.scale)
        xyz = grid.xyz
        local = basis(xyz, np.arctan2(xyz[:, 1], xyz[:, 0]))
        self.register_buffer('bins', bins, persistent=False)
        self.register_buffer('neighbours', neighbours, persistent=False)
        self.register_buffer('xyz', torch.tensor(xyz, dtype=torch.float64), persistent=False)
        self.register_buffer('local', torch.from_numpy(local), persistent=False)
        self.register_buffer('cells', torch.arange(grid.n_cells)[:, None, None], persistent=False)
        self.register_buffer('levels', torch.arange(len(PRESSURE_HPA))[None, :, None], persistent=False)

    @torch.no_grad()
    def _stencil(self, wind, above, dtype):
        east, north = self.local.unbind(1)
        u, v = torch.where(above[..., None], wind, 0.).double().split(1, dim=-1)
        displacement = (u * east[:, None] + v * north[:, None]) * (10800 / EARTH_RADIUS_M)
        angle = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
        valid = (angle < pi / 2).all()
        message = 'Wind must be finite and departure inside the local hemisphere'
        if wind.is_cuda:
            torch._assert_async(valid, message)
        elif not valid:
            raise ValueError(message)
        departure = self.xyz[:, None] * angle.cos() - displacement * torch.sinc(angle / pi)
        i, j, k = ((departure * self.scale).round().long() + self.scale).unbind(-1)
        side = 2 * self.scale + 1
        candidates = self.neighbours[self.bins[(i * side + j) * side + k]]
        distance2 = (self.xyz[candidates] - departure[..., None, :]).square().sum(-1)
        d2, index = distance2.topk(3, dim=-1, largest=False)
        src = candidates.gather(-1, index)
        active = above[..., None] & above[src, self.levels]
        exact = d2 < 1e-20
        weight = torch.where(exact[..., :1], exact, d2.clamp_min(1e-20).reciprocal()) * active
        empty = weight.sum(-1) == 0
        weight[..., 0] += empty
        weight = weight / weight.sum(-1, keepdim=True)
        # Never gather a masked NaN into a zero-weight term.
        src = torch.where(active & ~empty[..., None], src, self.cells)

        # Parallel transport the east basis at the source along the shortest
        # arc to the destination. Its local coordinates give cos and sin.
        origin = self.xyz[src]
        target = self.xyz[:, None, None]
        tangent = self.local[src, 0]
        factor = (tangent * target).sum(-1) / (1 + (origin * target).sum(-1))
        turn = tangent - factor[..., None] * (origin + target)
        c = (turn * east[:, None, None]).sum(-1)
        s = (turn * north[:, None, None]).sum(-1)
        same = src == self.cells
        rotation = torch.stack((torch.where(same, 1., c), torch.where(same, 0., s)), -1)
        return dict(donor=src * above.shape[1] + self.levels,
                    weight=weight.to(dtype), rotation=rotation.to(dtype))

    def forward(self, delta: torch.Tensor, wind: torch.Tensor, above: torch.Tensor) -> torch.Tensor:
        shape = (len(self.xyz), len(PRESSURE_HPA))
        if (delta.shape != (*shape, 5) or wind.shape != (*shape, 2) or above.shape != shape
                or not delta.is_floating_point() or not wind.is_floating_point() or above.dtype != torch.bool
                or any(x.device != self.xyz.device for x in (delta, wind, above))):
            raise ValueError('Expected aligned anomalies, winds and boolean support on 37 levels')
        return transport(delta, self._stencil(wind, above, delta.dtype))
