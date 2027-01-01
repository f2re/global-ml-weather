"""Paired verification on actual IGRA pressure, time and position.

The caller collocates unique observations within one launch and samples each
forecast there. Missing support is NaN. No analysis or extrapolation is scored.
"""
import numpy as np

from global_weather.joint_forecast_physics import G0
from global_weather.profile_physics import EPSILON, RD, saturation_pressure_water
from global_weather.vertical import PRESSURE_HPA, PROFILE_UNITS, PROFILE_VARIABLES

_HEIGHT = (2000, 5000, 10000, 15000, 20000, 25000)
_UNITS = dict(zip(PROFILE_VARIABLES[:5], PROFILE_UNITS[:5], strict=True),
              height='m', wind_speed='m s-1', wind_direction='degree',
              virtual_temperature='K', density='kg m-3', rh_water='%')


def _quantities(x, p):
    t, q, u, v, phi = x.T
    speed = np.hypot(u, v)
    direction = np.where(speed > 0, np.degrees(np.arctan2(-u, -v)) % 360, np.nan)
    # Moist air without condensate. The measured pressure defines the comparison level.
    tv = t * (1 + (1/EPSILON - 1)*q)
    rh = np.full(len(t), np.nan)
    ok = (t > 123) & (t < 332) & np.isfinite(q)
    es = np.fromiter(map(saturation_pressure_water, t[ok]), dtype=float)
    rh[ok] = 100*p[ok]*q[ok]/((EPSILON + (1-EPSILON)*q[ok])*es)
    return dict(zip(PROFILE_VARIABLES[:5], x.T, strict=True),
                height=phi/G0, wind_speed=speed, wind_direction=direction,
                virtual_temperature=tv, density=p/(RD*tv), rh_water=rh)


def _bins(p, lead, phi, levels):
    # Geometric midpoints separate log-pressure reporting bins. No pressure rounding.
    nearest = np.searchsorted(-np.sqrt(levels[1:]*levels[:-1]), -p)
    heights = np.searchsorted(np.array(_HEIGHT)*G0, phi)
    heights[~np.isfinite(phi)] = len(_HEIGHT)+1
    return {
        'total': np.zeros(len(p), dtype=int),
        'by_lead': np.ceil(lead/3).astype(int)-1,
        'nearest_hpa': nearest,
        'exact_hpa': np.where(p == levels[nearest], nearest, -1),
        'by_height_m': heights,
    }


def _wind_events(names, counts):
    events = int(counts[0])
    methods = {}
    pairs = counts[1:].reshape(len(names), 2).tolist()
    for name, (hits, false) in zip(names, pairs, strict=True):
        alerts = hits + false
        methods[name] = dict(hits=hits, false=false, misses=events-hits, alerts=alerts,
                             far=false/alerts if alerts else None,
                             pod=hits/events if events else None)
    return dict(observed=events, methods=methods)


class ProfileMetrics:
    """Stream matched rows. Every method uses identical pairs per quantity."""

    def __init__(self, pressure_pa):
        self.levels = np.array(pressure_pa, dtype=float)
        if not np.array_equal(self.levels, np.asarray(PRESSURE_HPA)*100):
            raise ValueError('Expected 37 descending model isobars in Pa')
        labels = list(map(str, PRESSURE_HPA))
        self.labels = {
            'total': ['all'], 'by_lead': list(map(str, range(3, 73, 3))),
            'nearest_hpa': labels, 'exact_hpa': labels,
            'by_height_m': [*map(str, _HEIGHT), 'gt25', 'unknown'],
        }
        self.names = ()
        self.totals = {}
        self.events = {}
        self.outside = 0

    def add(self, coords, obs, mask, pred):
        """Inputs [lat, lon, Pa, lead hours], [K, kg/kg, u, v, Phi], bool, dict of arrays."""
        coords = np.asarray(coords, dtype=float)
        obs = np.asarray(obs, dtype=float)
        mask = np.asarray(mask)
        if (coords.ndim != 2 or coords.shape[1] != 4 or not np.isfinite(coords).all()
                or obs.shape != (len(coords), 5) or obs.shape != mask.shape or mask.dtype != bool):
            raise ValueError('Invalid profile coordinates, variables or mask')
        lat, lon, p, lead = coords.T
        if ((abs(lat) > 90) | (lon < -180) | (lon > 360) | (p <= 0)
                | (lead <= 0) | (lead > 72)).any():
            raise ValueError('Invalid coordinate or verification time')
        names = tuple(sorted(pred))
        if not names or (self.names and names != self.names):
            raise ValueError('Missing or changed forecast methods')
        keep = (p >= self.levels[-1]) & (p <= self.levels[0])
        obs = np.where(mask, obs, np.nan)
        if not np.isfinite(obs[mask]).all():
            raise ValueError('Nonfinite admitted observation')
        values = []
        for x in [obs, *(np.asarray(pred[name], dtype=float) for name in names)]:
            if x.shape != obs.shape or np.isinf(x).any():
                raise ValueError('Invalid profile array')
            x = x[keep]
            if ((x[:, 0] <= 0) | (x[:, 1] < 0) | (x[:, 1] >= 1)).any():
                raise ValueError('Invalid temperature or specific humidity')
            values.append(_quantities(x, p[keep]))
        bins = _bins(p[keep], lead[keep], obs[keep, 4], self.levels)
        self.names = names
        self.outside += int((~keep).sum())
        for var in _UNITS:
            target = values[0][var]
            forecasts = [item[var] for item in values[1:]]
            observed = np.isfinite(target)
            support = [observed & np.isfinite(x) for x in forecasts]
            common = np.logical_and.reduce(support)
            errors = [x[common]-target[common] for x in forecasts]
            if var == 'wind_direction':
                errors = [(e+180) % 360-180 for e in errors]
            for group, index in bins.items():
                # Offset -1 (nonstandard p) goes into a discarded bin.
                size = len(self.labels[group])+1
                paired = index[common]+1
                if var == 'wind_speed':
                    event = target[common] >= 30.
                    flags = [event]
                    for x in forecasts:
                        alert = x[common] >= 30.
                        flags.extend((event & alert, ~event & alert))
                    counts30 = np.array([np.bincount(paired[f], minlength=size) for f in flags])
                    self.events[group] = self.events.get(group, 0) + counts30.T[1:]
                counts = [np.bincount(index[m]+1, minlength=size) for m in [observed, *support]]
                counts.append(np.bincount(paired, minlength=size))
                for e in errors:
                    counts.extend(np.bincount(paired, weights=w, minlength=size)
                                  for w in (e, abs(e), e*e))
                block = np.asarray(counts, dtype=float).T[1:]
                if not np.isfinite(block).all():
                    raise FloatingPointError('Nonfinite profile metric')
                key = (group, var)
                self.totals[key] = self.totals.get(key, 0) + block

    def _row(self, totals):
        k = len(self.names)
        n = int(totals[k+1])
        row = dict(observed=int(totals[0]), n=n,
                   available=dict(zip(self.names, map(int, totals[1:k+1]), strict=True)))
        for key, sums in zip(('bias', 'mae', 'rmse'), totals[k+2:].reshape(k, 3).T, strict=True):
            means = sums/n if n else [None]*k
            if n and key == 'rmse':
                means = np.sqrt(means)
            row[key] = dict(zip(self.names, means, strict=True))
        return row

    def summary(self):
        if not self.names:
            raise ValueError('No profile batches')
        result = dict(units=_UNITS.copy(), outside_pressure_rows=self.outside,
                      omega=dict(unit='Pa s-1', status='no_observation', n=0),
                      derived=list(_UNITS)[5:], height_basis='observed Phi/g0, upper inclusive',
                      pressure_basis='actual Pa, exact or nearest log-pressure group',
                      lead_basis='UTC hours since issue, (h-3,h]',
                      events_30ms='speed >= 30 m/s, FAR and POD as fractions on common pairs',
                      errors='forecast minus target, same units as variable, RH in percentage points',
                      rh_basis='liquid water, Murphy and Koop (2005), 123 < T < 332 K',
                      density_basis='p/(Rd Tv) without condensate, measured pressure',
                      direction_error='signed shortest arc [-180,180), nonzero speeds only')
        for group, labels in self.labels.items():
            table = {label: {v: self._row(self.totals[group, v][i]) for v in _UNITS}
                     for i, label in enumerate(labels)}
            for i, label in enumerate(labels):
                table[label]['wind_speed']['events_30ms'] = _wind_events(
                    self.names, self.events[group][i])
            result[group] = table['all'] if group == 'total' else table
        return result
