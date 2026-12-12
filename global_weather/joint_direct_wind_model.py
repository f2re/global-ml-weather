"""Opt-in joint learner with wind carried across the forecast segments."""
from __future__ import annotations

import torch

from .direct_wind_momentum import IsobaricGradient, _with_wind, direct_wind_step
from .joint_observation_model import JointObservationModel


class JointDirectWindModel(JointObservationModel):
    """Keep an explicit U/V state beside the latent features after initialization."""

    def __init__(self, grid, normalization, station_coordinates, surface_scales,
                 surface_monthly, hidden=64, climatology=None, static=None):
        if static is None:
            raise ValueError("Direct wind requires verified terrain.")
        super().__init__(grid, normalization, station_coordinates, surface_scales,
                         surface_monthly, hidden, climatology, static)
        self.isobaric_gradient = IsobaricGradient(
            grid, self.enu_basis.numpy(), device=self.xyz.device, dtype=self.xyz.dtype,
        )

    def _decode(self, state, issue, lead):
        frame = super()._decode(state[..., :self.hidden], issue, lead)
        if state.shape[-1] == self.hidden:
            return frame
        valid = frame.profile_variable_mask[..., 2:4]
        return _with_wind(frame, torch.where(valid, state[..., self.hidden:], frame.profiles[..., 2:4]))

    def _advance_state(self, state, pressure, issue, lead):
        latent = state[..., :self.hidden]
        learned = super()._decode(latent, issue, lead - 3)
        frame = learned
        if state.shape[-1] != self.hidden:
            valid = learned.profile_variable_mask[..., 2:4]
            frame = _with_wind(learned, torch.where(valid, state[..., self.hidden:], learned.profiles[..., 2:4]))
        latent, decoded, wind, _, _ = direct_wind_step(
            self, latent, learned, frame, self._forcing(issue, lead, pressure),
            issue, lead, self.isobaric_gradient, super()._decode,
        )
        stored_wind = torch.where(decoded.profile_variable_mask[..., 2:4], wind, 0.)
        return torch.cat((latent, stored_wind), dim=-1)
