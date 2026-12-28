"""Pointwise closure of one direct wind update on complete U/V pairs."""

import numpy as np


def budget(wind, rotated, physical, increment, result, valid) -> dict[str, int | float | None]:
    """Summarize equally weighted vectors with shape (..., 2) in m/s.

    Supply W, R W, R W + P, L and the actual next wind, respectively.
    The boolean mask must select the additive path only, excluding fallback.
    Energy terms are specific kinetic energies in m²/s². Compensation means
    P·L < 0 among nonzero P, regardless of the magnitude of L.
    """
    mask = np.asarray(valid)
    if mask.dtype != np.bool_ or mask.shape[-1:] != (2,):
        raise ValueError("Expected a boolean mask of shape (..., 2).")
    keep = mask.all(axis=-1)

    def selected(values):
        array = np.asarray(values)
        if array.shape != mask.shape or array.dtype.kind not in "iuf":
            raise ValueError("Each real wind array must match the mask shape.")
        pairs = array[keep].astype(np.float64, copy=False)
        if not np.isfinite(pairs).all():
            raise ValueError("Expected finite wind values on complete pairs.")
        return pairs

    def dot(a, b):
        return (a * b).sum(axis=-1)

    def mean(values):
        return float(values.mean()) if values.size else None

    def peak(values):
        return float(np.abs(values).max()) if values.size else None

    w, r, forced, learned, actual = map(selected, (wind, rotated, physical, increment, result))
    with np.errstate(over="raise", invalid="raise"):
        pressure = forced - r
        pp, ll = dot(pressure, pressure), dot(learned, learned)
        rotation = 0.5 * (dot(r, r) - dot(w, w))
        pressure_work = dot(r, pressure) + 0.5 * pp
        learned_work = dot(r, learned) + 0.5 * ll
        cross = dot(pressure, learned)
        delta = 0.5 * (dot(actual, actual) - dot(w, w))
        residual = delta - (rotation + pressure_work + learned_work + cross)
        return {
            "n": len(w),
            "n_pressure": int(np.count_nonzero(pp)),
            "max_abs_velocity_residual": peak(actual - (forced + learned)),
            "max_abs_energy_residual": peak(residual),
            "max_abs_rotation_error": peak(rotation),
            "mean_delta_k": mean(delta),
            "mean_rotation": mean(rotation),
            "mean_pressure": mean(pressure_work),
            "mean_learned": mean(learned_work),
            "mean_cross": mean(cross),
            "rms_pressure": float(np.sqrt(pp.mean())) if pp.size else None,
            "rms_learned": float(np.sqrt(ll.mean())) if ll.size else None,
            "compensation_fraction": mean(cross[pp > 0] < 0),
        }
