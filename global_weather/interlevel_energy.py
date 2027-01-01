"""EXCHANGE72. Vertical diffusion of horizontal wind anomalies on pressure layers."""
from numbers import Real

import torch

from .vertical import PRESSURE_HPA


def exchange_start(upper_hpa: float | None) -> int:
    """Index of the highest pressure admitted to mixing on the descending grid."""
    if upper_hpa is None:
        return 0
    if not isinstance(upper_hpa, Real) or isinstance(upper_hpa, bool) or upper_hpa not in PRESSURE_HPA:
        raise ValueError('Expected an exchange boundary on the 37-level grid in hPa')
    return PRESSURE_HPA.index(int(upper_hpa))


def _coefficients(mass, start, fraction, edge_fraction):
    """A prescribed interface field must respect the scalar cap and all masks."""
    if edge_fraction is None:
        return fraction
    if (not isinstance(edge_fraction, torch.Tensor) or not edge_fraction.is_floating_point()
            or edge_fraction.device != mass.device or edge_fraction.shape != mass[:, 1:].shape):
        raise ValueError('Expected a floating fraction per adjacent layer pair')
    closed = (mass[:, :-1] <= 0) | (mass[:, 1:] <= 0)
    closed[:, :start] = True
    valid = ((edge_fraction >= 0) & (edge_fraction <= fraction)
             & (~closed | (edge_fraction == 0))).all()
    message = 'Exchange fraction exceeds bounds or crosses a closed interface'
    if mass.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)
    return edge_fraction[:, start:, None].double()


def interlevel(wind: torch.Tensor, mass: torch.Tensor, fraction: float = .04, *,
               upper_hpa: float | None = None, edge_fraction: torch.Tensor | None = None) -> torch.Tensor:
    """Exchange momentum after the per-level energy projection, once per 3 h.

    wind is the horizontal anomaly w in m/s. The input weight is area * dp
    in m² Pa, so the physical layer mass M in kg is mass / g. At each open
    interface i -> j the impulse in kg m/s over the step is

        J_ij = fraction * M_i M_j / (M_i + M_j) * (w_i - w_j).

    If supplied, edge_fraction replaces fraction locally within that cap.
    Subtract J_ij from layer i and add it to j. All impulses use the same
    initial w. Both ends and every interface touching a zero mass are closed.
    With upper_hpa set, both pressures must be <= upper_hpa. At 100 hPa,
    125/100 is closed and 100/70 is the first possible open interface.
    An isolated pair loses the fraction specified of its velocity difference.
    Each neighbour contributes a mixing weight <= fraction. The Courant sum
    is therefore <= 1 for fraction <= 1/2, even for very thin layers.

    Each output is a convex average and the column momentum is unchanged.
    Jensen's inequality bounds the column anomaly energy by its initial value.
    For increments dw the exact loss in joules is

        sum_edges J_ij · (w_i - w_j) - sum_layers M_i |dw_i|² / 2.

    Individual layers may gain energy, including a previously calm level.
    This is a shear dissipation closure on fixed masses. No frictional
    heating, vertical mass flux or external energy source is modelled.
    """
    if (not isinstance(fraction, Real) or isinstance(fraction, bool)
            or not 0 <= fraction <= .5):
        raise ValueError('Expected a mixing fraction in [0, 0.5]')
    if (mass.ndim != 2 or mass.shape[1] != len(PRESSURE_HPA)
            or wind.shape != (*mass.shape, 2) or wind.device != mass.device
            or not wind.is_floating_point() or not mass.is_floating_point()):
        raise ValueError('Expected aligned floating weights and 37-level wind vectors')

    start = exchange_start(upper_hpa)
    active = mass[..., None] > 0
    w = torch.where(active, wind, 0.).double()
    valid = (mass >= 0).all() & torch.isfinite(mass).all() & torch.isfinite(w).all()
    message = 'Need finite nonnegative layer weights and finite supported wind'
    if wind.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)
    coefficient = _coefficients(mass, start, fraction, edge_fraction)
    if fraction == 0:
        return wind

    # Restrict the stencil itself, including its zero-flux lower boundary.
    mass, w = mass[:, start:], w[:, start:]
    # Gravity cancels in the velocity increment. Use the mass ratios
    # directly to avoid forming products of large pressure-area weights.
    left, right = mass[:, :-1].double(), mass[:, 1:].double()
    opened = (left > 0) & (right > 0)
    denom = torch.where(opened, left + right, 1.)
    shear = (w[:, 1:] - w[:, :-1]) * coefficient
    exchange = torch.where(opened[..., None], shear, 0.)
    into_left = (right / denom)[..., None] * exchange
    into_right = -(left / denom)[..., None] * exchange
    boundary = torch.zeros_like(w[:, :1])
    dw = torch.cat((into_left, boundary), 1) + torch.cat((boundary, into_right), 1)
    mixed = torch.where(active[:, start:], (w + dw).to(wind.dtype), wind[:, start:])
    return torch.cat((wind[:, :start], mixed), 1) if start else mixed
