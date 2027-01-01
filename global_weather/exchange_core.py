"""FLOW72 with closed vertical exchange after the original energy projection."""
import torch

from .flow_core import FlowCore
from .interlevel_energy import exchange_start, interlevel
from .vertical import PRESSURE_HPA


class ExchangeCore(FlowCore):
    """The two specialists have separate copies of the complete latent state."""

    def __init__(self, grid, shared, fraction, *, upper_hpa=None):
        exchange_start(upper_hpa)
        super().__init__(grid, shared, decay=0., tendency=.125, advection=.0625)
        if upper_hpa is not None and not torch.equal(self.pressure, self.pressure.new_tensor(PRESSURE_HPA)*100):
            raise ValueError('Upper exchange requires the canonical 37 pressure levels in Pa')
        self.fraction = fraction
        self.upper_hpa = upper_hpa

    def advance(self, state, delta, a):
        state, projected = super().step(state, delta, a)
        before = projected[..., 2:4]
        if self.fraction:
            after = interlevel(before, self.supported_mass(a), self.fraction, upper_hpa=self.upper_hpa)
            projected = torch.cat((projected[..., :2], after, projected[..., 4:]), dim=-1)
        return state, projected, before

    def step(self, state, delta, a):
        state, delta, _ = self.advance(state, delta, a)
        return state, delta
