"""Per-level kinetic energy budget of a spherical wind anomaly."""

import torch


def regulate(previous: torch.Tensor, proposed: torch.Tensor, weights: torch.Tensor,
             *, enabled: bool = True) -> torch.Tensor:
    """Project each proposed level onto the previous weighted velocity ball.

    Wind tensors are [cell, level, (east, north)] in m/s. The caller supplies
    the same finite nonnegative area * dp (m² Pa) for both states, validated
    outside the rollout. A zero weight excludes a cell and leaves it untouched.
    For each level E = sum(area * dp * |anomaly|²) / (2 g) in joules.
    If E_new > E_old, the whole supported vector scales by sqrt(E_old/E_new).
    This dissipates excess anomaly energy only. It neither bounds local peaks
    nor models sources, vertical exchanges or the energy of the background.

    A zero-energy level needs an external analysis to develop a wind anomaly.
    At an exact tie (including both fields zero), use the identity subgradient.
    """
    if (previous.ndim != 3 or previous.shape[-1] != 2 or proposed.shape != previous.shape
            or weights.shape != previous.shape[:2] or not previous.is_floating_point()
            or proposed.dtype != previous.dtype or proposed.device != previous.device
            or weights.device != previous.device or not weights.is_floating_point()):
        raise ValueError("Expected aligned floating U/V fields and cell-by-level weights")
    if not enabled:
        return proposed

    active = weights.unsqueeze(-1) != 0
    root_mass = weights.double().sqrt().unsqueeze(-1)

    def norm(wind):
        # Mask before arithmetic so a missing value cannot poison gradients.
        clean = torch.where(active, wind, 0.)
        return torch.linalg.vector_norm(clean * root_mass, dim=(0, 2)), clean

    old, _ = norm(previous)
    new, clean = norm(proposed)
    growing = new > old
    # Both arguments of where are evaluated. Divide only on the active branch.
    ratio = old / torch.where(growing, new, 1.)
    # Allow for rounding when recasting the projected components.
    gain = torch.where(growing, ratio * (1. - torch.finfo(proposed.dtype).eps), 1.)
    projected = (clean * gain[:, None]).to(proposed.dtype)
    return torch.where(active, projected, proposed)
