"""Independent level-by-level energy check for the FLOW72 free forecast."""
from collections.abc import Sequence

import torch

from .joint_forecast_physics import G0
from .vertical import PRESSURE_HPA

HOURS = (0, 6, 24, 48, 72)
# Same relative tolerance on the weighted speed norm as the BAL72 step check.
NORM_RTOL = 6e-7


def _ratios(numerator, denominator):
    """Report null for an undefined ratio, including a masked pressure level."""
    return [[x/y if y else None for x, y in zip(xs, ys, strict=True)]
            for xs, ys in zip(numerator.tolist(), denominator.expand_as(numerator).tolist(), strict=True)]


def _alignment(dot, energy):
    ratios = _ratios(dot, energy.sqrt() * energy[0].sqrt())
    # Roundoff can move a parallel or antiparallel pair just outside [-1, 1].
    return [[None if x is None else min(1., max(-1., x)) for x in row] for row in ratios]


@torch.no_grad()
def diagnostics(mass: torch.Tensor, trajectory: Sequence[torch.Tensor] | torch.Tensor) -> dict:
    """Check all 24 steps of U,V anomalies in m/s on the initial support.

    mass is A*dp in m² Pa, with zero for excluded cells. At each pressure
    level the kinetic energy in joules is sum(A*dp*(u'²+v'²))/(2*g).
    The projected recurrence permits dissipation and no external energy
    input. These are anomaly energies only, with fixed layer weights.

    Rows correspond to hours and columns to pressure_hpa. Alignment is the
    weighted cosine with the initial vector field at fixed grid points.
    Advection can reduce alignment even when it preserves the energy.
    """
    return _summarize(mass, trajectory, vertical_exchange=False)[0]


@torch.no_grad()
def _summarize(mass, trajectory, *, vertical_exchange):
    """Share the trajectory reduction with the separate EXCHANGE72 budget audit."""
    if (not isinstance(mass, torch.Tensor) or not mass.is_floating_point()
            or mass.ndim != 2 or mass.shape[1] != len(PRESSURE_HPA)
            or not torch.isfinite(mass).all() or (mass < 0).any() or not (mass > 0).any()):
        raise ValueError('Expected nonnegative finite area * dp with support on the 37-level grid')
    if (not isinstance(trajectory, (Sequence, torch.Tensor))
            or (isinstance(trajectory, torch.Tensor) and trajectory.ndim != 4)
            or len(trajectory) != 25):
        raise ValueError('Expected 25 three-hourly wind fields through +72 h')

    weight = mass.double().unsqueeze(-1)
    support = weight > 0
    levels, products = [], []
    for i, wind in enumerate(trajectory):
        if (not isinstance(wind, torch.Tensor) or not wind.is_floating_point()
                or wind.shape != (*mass.shape, 2) or wind.device != mass.device):
            raise ValueError('Expected aligned eastward and northward wind anomalies')
        field = torch.where(support, wind, 0.).double()
        levels.append((weight * field.square()).sum((0, 2)) / (2*G0))
        if i == 0:
            initial = field
        if 3*i in HOURS:
            products.append((weight * (initial * field)).sum((0, 2)) / (2*G0))

    energies = torch.stack(levels).cpu()
    dot = torch.stack(products).cpu()
    totals = energies.sum(1)
    if not torch.isfinite(totals).all() or not torch.isfinite(dot).all():
        raise FloatingPointError('Nonfinite wind anomaly energy or alignment')
    # Compare to the immediately preceding level budget. No absolute floor
    # can create motion on an initially quiescent level.
    budget = totals[:, None] if vertical_exchange else energies
    exceeded = budget[1:] > budget[:-1] * (1 + NORM_RTOL)**2
    if exceeded.any():
        before, level = torch.nonzero(exceeded)[0].tolist()
        if vertical_exchange:
            raise FloatingPointError(f'Total wind anomaly energy increased at +{3*(before+1)} h')
        raise FloatingPointError(f'Wind anomaly energy increased at +{3*(before+1)} h, '
                                 f'{PRESSURE_HPA[level]} hPa')

    selected = energies[[h//3 for h in HOURS]]
    total = selected.sum(1, keepdim=True)
    return dict(pressure_hpa=list(PRESSURE_HPA), hours=list(HOURS),
                supported_cells=support.squeeze(-1).sum(0).tolist(),
                total_j=total[:, 0].tolist(), level_j=selected.tolist(),
                total_fraction=[x[0] for x in _ratios(total, total[0])],
                level_fraction=_ratios(selected, selected[0]),
                alignment_to_initial=_alignment(dot, selected),
                total_alignment=[x[0] for x in _alignment(dot.sum(1, keepdim=True), total)],
                checked_steps=len(trajectory)-1,
                max_step_excess_j=float(budget.diff(dim=0).max().clamp_min(0))), energies
