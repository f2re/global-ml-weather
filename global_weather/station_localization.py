"""Opt-in localization of station increments for the joint profile model.

Apply after loading the unmodified checkpoint. The published direct-10
checkpoint and its default forward path remain unchanged.
"""
from contextlib import contextmanager

import torch


def localized_update(cell, weighted_input, state, weight):
    """Remove only the unweighted part of the autonomous GRU response.

    The station signal has already been multiplied by the vertical weight.
    A second multiplier on that signal would count the attenuation twice.
    """
    full = cell(weighted_input, state)
    null = cell(torch.zeros_like(weighted_input), state)
    corrected = full - (1 - weight) * (null - state)
    return torch.where(weight == 0, state, corrected)


class LocalizedStationCell(torch.nn.Module):
    """Apply an independent correction per (observed cell, pressure level)."""

    def __init__(self, cell, weight):
        super().__init__()
        if not isinstance(cell, torch.nn.GRUCell):
            raise TypeError("Expected the original station GRUCell")
        if (weight.ndim != 1 or not weight.numel() or not weight.is_floating_point()
                or not torch.isfinite(weight).all() or (weight < 0).any() or (weight > 1).any()):
            raise ValueError("Expected finite station level weights in [0, 1]")
        self.cell = cell
        self.register_buffer("weight", weight.detach().clone(), persistent=False)
        self.train(cell.training)

    def forward(self, x, state):
        if (x.ndim != 2 or state.ndim != 2 or x.shape[0] != state.shape[0]
                or x.shape[0] % self.weight.numel()):
            raise ValueError("Incomplete station-level layout")
        weight = self.weight.repeat(x.shape[0] // self.weight.numel())[:, None]
        return localized_update(self.cell, x, state, weight)


@contextmanager
def localize_stations(model):
    """Temporarily change this model's station update for one research run.

    Use an exclusively owned model instance. Save checkpoints outside the
    context so the original parameter names and source identity are preserved.
    """
    original = model.surface_ingest
    model.surface_ingest = LocalizedStationCell(original, model.surface_vertical_weight)
    try:
        yield model
    finally:
        model.surface_ingest = original
