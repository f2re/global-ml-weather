"""EXCHANGE72. Verify the two substeps of each wind anomaly update independently."""
from collections.abc import Sequence
from numbers import Real

import torch

from .flow_energy import NORM_RTOL, _summarize
from .interlevel_energy import _coefficients, exchange_start
from .joint_forecast_physics import G0
from .vertical import PRESSURE_HPA


def _relative(error, scale):
    """Allow no absolute tolerance on an empty budget."""
    ratio = error.abs() / torch.where(scale > 0, scale, 1.)
    return torch.where((scale == 0) & (error != 0), torch.inf, ratio)


@torch.no_grad()
def exchange_diagnostics(mass, trajectory, regulated, fraction, *, upper_hpa=None, edge_fraction=None):
    """Check 24 projected fields and their 25 analysis/forecast endpoints.

    The original per-level bound applies up to each regulated field. During
    mixing each column conserves momentum. Independently reconstruct the
    interface impulse J in kg m/s and its work J · shear in joules. The
    finite-step energy loss equals this work minus half the mass-weighted
    squared velocity change. Check the impulse locally and energy per column
    so cancellation across distant columns cannot hide a budget error.
    HIGH72 checks strict identity at higher pressures than upper_hpa.
    Exclude those immobile layers from the momentum and work tolerances.
    """
    if (not isinstance(fraction, Real) or isinstance(fraction, bool)
            or not 0 <= fraction <= .5):
        raise ValueError('Expected a mixing fraction in [0, 0.5]')
    if (not isinstance(regulated, (Sequence, torch.Tensor))
            or (isinstance(regulated, torch.Tensor) and regulated.ndim != 4)
            or len(regulated) != 24):
        raise ValueError('Expected all 24 regulated wind fields')
    start = exchange_start(upper_hpa)
    result, levels = _summarize(mass, trajectory, vertical_exchange=fraction > 0)
    weight = mass[..., None].double()
    supported = weight > 0
    m = weight[:, start:] / G0
    left, right = m[:, :-1], m[:, 1:]
    denom = torch.where(left + right > 0, left + right, 1.)
    coeff = _coefficients(mass, start, fraction, edge_fraction) * left * right / denom
    projected, steps, closed = [], [], []
    for step, wind in enumerate(regulated):
        if (not isinstance(wind, torch.Tensor) or wind.device != mass.device
                or wind.shape != (*mass.shape, 2) or wind.dtype != trajectory[step + 1].dtype):
            raise ValueError('Expected aligned regulated winds')
        u = torch.where(supported, wind, 0.).double()
        v = torch.where(supported, trajectory[step + 1], 0.).double()
        if start:
            closed.append((v[:, :start] - u[:, :start]).abs().max())
            # Same reduction order as the trajectory energies, including at
            # the closed levels where even roundoff could mimic a transfer.
            projected.append((weight * u.square()).sum((0, 2)) / (2*G0))
            u, v = u[:, start:], v[:, start:]
        before = m * u.square() / 2
        if not start:
            projected.append(before.sum((0, 2)))

        shear = u[:, :-1] - u[:, 1:]
        impulse = coeff * shear
        expected = torch.zeros_like(u)
        expected[:, :-1] -= impulse
        expected[:, 1:] += impulse
        change = m * (v - u)
        scale = (m * u).abs()
        local_scale = scale.clone()
        local_scale[:, :-1] += impulse.abs()
        local_scale[:, 1:] += impulse.abs()
        local = _relative(change - expected, local_scale)
        # At the front of an equal-mass pulse the first signal after 24
        # steps is 10 * .02**24 ~ 1.68e-40 m/s. There a float32 half-ULP
        # exceeds the ordinary relative tolerance. Require exact agreement
        # with the independently reconstructed, rounded velocity in this
        # range. Keep exact zero budgets and normal-range checks unchanged.
        predicted = u + expected / torch.where(supported[:, start:], m, 1.)
        subnormal = (predicted != 0) & (predicted.abs() < torch.finfo(wind.dtype).tiny)
        rounded = predicted.to(wind.dtype).double()
        local = torch.where(subnormal, (v != rounded).double(), local)
        momentum = _relative(change.sum(1), scale.sum(1))

        work = (impulse * shear).sum((1, 2))
        correction = (m * (v - u).square()).sum((1, 2)) / 2
        energy = before.sum((1, 2))
        loss = energy - (m * v.square()).sum((1, 2)) / 2
        residual = _relative(loss - (work - correction), energy)
        growth = _relative((-loss).clamp_min(0), energy)
        steps.append(torch.stack([local.max(), momentum.max(), residual.max(), growth.max(),
                                  work.sum(), correction.sum(), loss.sum()]))

    projected = torch.stack(projected).cpu()
    stats = torch.stack(steps).cpu()
    if not torch.isfinite(projected).all() or not torch.isfinite(stats).all():
        raise FloatingPointError('Nonfinite exchange diagnostic or motion on an empty budget')
    closed_max = 0.
    if closed:
        error = torch.stack(closed).cpu()
        closed_max = float(error.max())
        if closed_max != 0:
            step = torch.nonzero(error != 0)[0].item()
            raise FloatingPointError(f'Exchange crossed closed boundary at +{3*(step+1)} h')
    exceeded = projected > levels[:-1] * (1 + NORM_RTOL)**2
    if exceeded.any():
        step, k = torch.nonzero(exceeded)[0].tolist()
        raise FloatingPointError(f'Regulator increased energy at +{3*(step+1)} h, {PRESSURE_HPA[k]} hPa')
    labels = ('impulse', 'column momentum', 'work balance', 'column energy growth')
    failed = stats[:, :4] > stats.new_tensor([NORM_RTOL]*2 + [2*NORM_RTOL]*2)
    if failed.any():
        step, k = torch.nonzero(failed)[0].tolist()
        raise FloatingPointError(f'Invalid {labels[k]} at +{3*(step+1)} h')
    first = {str(p): next((3*i for i, value in enumerate(levels[:, k].tolist()) if value > 0), None)
             for k, p in enumerate(PRESSURE_HPA) if p <= 5}
    result['exchange'] = dict(
        fraction=float(fraction), first_active_h=first, hours=list(range(3, 73, 3)),
        max_relative_impulse_error=float(stats[:, 0].max()),
        max_relative_column_momentum_error=float(stats[:, 1].max()),
        max_relative_work_error=float(stats[:, 2].max()),
        max_relative_column_growth=float(stats[:, 3].max()),
        work_j=stats[:, 4].tolist(), increment_energy_j=stats[:, 5].tolist(),
        dissipation_j=stats[:, 6].tolist(), regulated_j=projected.sum(1).tolist(),
        net_level_change_j=(levels[1:] - projected).sum(0).tolist())
    if upper_hpa is not None:
        result['exchange'].update(upper_hpa=PRESSURE_HPA[start],
                                  closed_level_max_change_ms=closed_max)
    return result
