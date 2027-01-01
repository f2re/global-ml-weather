"""One local GHCNh analysis of surface T and station pressure departures."""
import numpy as np

from .grid import EARTH_RADIUS_M, unit_xyz
from .profile_physics import EPSILON, RD, saturation_pressure_water
from .station_pressure_qc import POLICY as PRESSURE_QC, PS
from .station_variable_qc import POLICY as TEMPERATURE_QC

_COLUMNS = [0, 4]
_LIMIT = np.array([12., 2400.])  # innovation scales in K and m²/s²
_RADIUS_KM = 1300.


def _virtual(t, td, ps):
    """Temperature of the ideal moist gas in K, no condensate loading."""
    e = saturation_pressure_water(td)
    if e >= ps:
        raise ValueError('Water vapour pressure exceeds station pressure')
    return t / (1. - (1. - EPSILON) * e / ps)


def _column(pressure, obs, ref, dew):
    """Approximate the hypsometric anomaly above the same station datum.

    For z=ln(ps/p) >= 0, assume the virtual temperature departure decays
    as exp(-z/H), H=0.20, and the normal Tv is constant in the shallow
    layer between observed and normal station pressures. Integration gives
    ΔΦ = Rd [Tvn ln(ps/psn) + (Tv-Tvn) H (1-exp(-z/H))] in m²/s².
    A positive station pressure departure lifts a fixed pressure surface.
    Dew point changes this thickness proxy only. Missing or unpaired dew
    point means a dry calculation, without imputing a humidity observation.
    """
    t, ps = obs[_COLUMNS]
    tn, psn = ref[_COLUMNS]
    tv, tvn = t, tn
    low, high = TEMPERATURE_QC['temperature_range_k']
    if dew:
        dew = all(low <= x[1] <= min(x[0], high) and x[1] < 332. for x in (obs, ref))
    if dew:
        tv = _virtual(t, obs[1], ps)
        tvn = _virtual(tn, ref[1], psn)
    z = np.log(ps / pressure)
    h = .20
    decay = np.exp(-np.maximum(z, 0.) / h)
    phi = RD * (tvn * np.log(ps / psn) + (tv - tvn) * h * (1. - decay))
    target = np.stack(((t - tn) * decay, phi), axis=-1)
    # Compact localization. No extrapolation below either station reference.
    taper = np.maximum(1. - (z / 1.4)**2, 0.)**2
    taper[pressure > min(ps, psn)] = 0.
    return target, taper, dew


def _kernel(distance_km, scale_km):
    edge = np.exp(-.5 * (_RADIUS_KM / scale_km)**2)
    return np.maximum(np.exp(-.5 * (distance_km / scale_km)**2) - edge, 0.) / (1. - edge)


def update(grid, coords, pressure, above, delta, raw, mask, normal, supported):
    """Return an updated copy of the profile anomalies and analysis statistics.

    The caller must supply QC-screened GHCNh observations in 12 hourly bins,
    oldest first, with cutoff and arrival checks already included in mask.
    Use the last common T and ps bin with its own training-month station norms.
    The pressure is local to the station and does not establish P1.

    The weight combines 280 and 650 km horizontal scales, a 6 h e-folding
    time and a log-pressure taper. The gain is half the largest weight,
    independent of station multiplicity. A bounded mean of innovations
    relative to the sounding analysis limits each update to 6 K and
    1200 m²/s². The downstream column projection enforces hydrostatic balance.
    No observations enter the free forecast through this operator.
    """
    coords = np.asarray(coords, dtype=float)
    pressure = np.asarray(pressure, dtype=float)
    if (coords.shape != (len(coords), 2) or not np.isfinite(coords).all()
            or (np.abs(coords[:, 0]) > 90).any() or (np.abs(coords[:, 1]) > 360).any()
            or pressure.ndim != 1 or not len(pressure) or not np.isfinite(pressure).all()
            or (pressure <= 0).any() or (np.diff(pressure) >= 0).any()):
        raise ValueError('Invalid surface analysis geometry')
    if (delta.shape != (grid.n_cells, len(pressure), 5) or delta.dtype.kind != 'f'
            or above.shape != delta.shape[:2] or above.dtype != bool
            or raw.shape != (12, len(coords), 6) or normal.shape != raw.shape
            or mask.shape != raw.shape or supported.shape != raw.shape
            or mask.dtype != bool or supported.dtype != bool):
        raise ValueError('Incompatible surface analysis arrays')
    if not np.isfinite(delta[..., _COLUMNS][above]).all():
        raise ValueError('Invalid above-terrain prior')

    available = (mask & supported)[..., _COLUMNS].all(axis=-1)
    stations, moist = 0, 0
    numerator = np.zeros((*above.shape, 2), dtype=float)
    denominator = np.zeros(above.shape)
    peak = np.zeros(above.shape)
    radius = 2. * np.sin(_RADIUS_KM * 1000 / (2. * EARTH_RADIUS_M))
    tmin, tmax = TEMPERATURE_QC['temperature_range_k']
    pmin, pmax = PRESSURE_QC['range_pa'][PS]
    for j in np.flatnonzero(available.any(axis=0)):
        k = np.flatnonzero(available[:, j])[-1]
        obs = raw[k, j].astype(float)
        ref = normal[k, j].astype(float)
        if not all(tmin <= x[0] <= tmax and pmin <= x[4] <= pmax for x in (obs, ref)):
            raise ValueError('Unqualified T or station pressure')
        target, taper, dew = _column(pressure, obs, ref, mask[k, j, 1] and supported[k, j, 1])
        pos = unit_xyz(*coords[j])
        cells = np.asarray(grid.tree.query_ball_point(pos, radius), dtype=int)
        km = EARTH_RADIUS_M * np.arccos(np.clip(grid.xyz[cells] @ pos, -1., 1.)) / 1000.
        horizontal = .65 * _kernel(km, 280.) + .35 * _kernel(km, 650.)
        w = horizontal[:, None] * taper * np.exp(-(11 - k) / 6.) * above[cells]
        i, level = np.nonzero(w > 0)
        if not len(i):
            continue
        stations += 1
        moist += int(dew)
        pairs = cells[i], level
        innovation = target[level] - delta[pairs][:, _COLUMNS]
        limited = _LIMIT * np.tanh(innovation / _LIMIT)
        numerator[pairs] += w[i, level, None] * limited
        denominator[cells] += w
        peak[cells] = np.maximum(peak[cells], w)

    result = delta.copy()
    gain = .5 * peak
    active = denominator > 0.
    correction = (gain[active] / denominator[active])[:, None] * numerator[active]
    for col, field in enumerate(_COLUMNS):
        result[..., field][active] += correction[:, col]
    largest = np.abs(correction).max(axis=0, initial=0.)
    return result, dict(stations=stations, moist=moist, affected=int(active.sum()),
                        max_gain=float(gain.max(initial=0.)), max_k=float(largest[0]), max_phi=float(largest[1]))
