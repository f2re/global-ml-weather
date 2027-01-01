"""DUAL72. Separate missed winds and false alarms using issued predictors.

The caller verifies the RANK72 training manifest, disjoint dates and alignment
with the additional lower-level observations. The historical 'base' field is
a provenance marker, not the speed alert. Both training and issuance route by
the forecast vector alone. Decisions and calibration are separate from fitting.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from global_weather import high72_probability as ref
from global_weather.wind_probability import SPEED
from scripts.guard72_loss import _vector
from scripts.layer72_fit import layers
from scripts.rank72_fit import EXTRA, design, objective
from scripts.rank72_loss import LAYERS

SCHEMA = 'dual72-conditional-wind-v1'
LOWER_PA = 70000.
FEATURES = (*ref.INPUTS, *EXTRA)
WIDTH = 2 * (25 + 4 * len(EXTRA))
TARGETS = {'detect': 'miss', 'cancel': 'false_alarm'}


def _predictors(rows):
    """Use a whitelist, never iterate over targets or verification metadata."""
    x = {key: _vector(rows[key], key) for key in FEATURES}
    if any(a.shape != x['u'].shape for a in x.values()):
        raise ValueError('Misaligned issued features')
    return x, np.hypot(x['u'], x['v']) >= SPEED


def _matrix(x, mask):
    """Allow a regularized deviation from the pooled response below 700 hPa."""
    selected = {key: value[mask] for key, value in x.items()}
    shared = design(selected, 'physical_bce')
    lower = selected['pa'] > LOWER_PA
    matrix = np.empty((len(shared), WIDTH), dtype=np.float64)
    matrix[:, :WIDTH//2] = shared
    np.multiply(shared, lower[:, None], out=matrix[:, WIDTH//2:])
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite DUAL72 predictors')
    return matrix


def _fit(matrix, target):
    # Same unweighted BCE and L2 as RANK72. Only the global intercept for
    # this side is unpenalized. The lower-layer intercept is a deviation.
    if not target.any() or target.all():
        raise ValueError('Each conditional classifier needs both classes')
    args = (matrix, target, None)
    start = np.zeros(WIDTH)
    first, initial = objective(start, *args)
    initial_norm = float(np.linalg.norm(initial))
    if not np.isfinite(initial_norm) or initial_norm <= 0:
        raise ValueError('Invalid initial gradient')
    result = minimize(objective, start, args=args, jac=True, method='L-BFGS-B',
                      options={'ftol': 1.e-11, 'maxiter': 400})
    last_norm = float(np.linalg.norm(result.jac))
    if (not result.success or not np.isfinite(result.x).all() or not np.isfinite(last_norm)
            or not np.isfinite(result.fun) or result.fun >= first):
        raise RuntimeError(f'DUAL72 fit failed: {result.message}')
    trace = dict(steps=int(result.nit), evaluations=int(result.nfev), first=float(first),
                 last=float(result.fun), first_grad=initial_norm, last_grad=last_norm,
                 reason=str(result.message), converged=True)
    return dict(coefficients=result.x.tolist(), trace=trace)


def _support(event, target, issue, pressure):
    def count(m):
        return dict(n=int(event[m].size), events=int(event[m].sum()),
                    positives=int(target[m].sum()), issues=int(np.unique(issue[m]).size))

    group = layers(pressure)
    return dict(**count(slice(None)), layers={key: count(group == i) for i, key in enumerate(LAYERS)})


def train(rows):
    """Fit only historical auxiliary forecasts. Use each vector once."""
    x, alarm = _predictors(rows)
    if any(np.ma.is_masked(rows[k]) for k in ('year', 'issue', 'base', 'event')):
        raise ValueError('Masked training metadata or labels')
    _, event, base, groups, issue = ref._split(rows)
    if base.any() or np.any((groups['year'] < 2005) | (groups['year'] > 2012)) or np.any(issue < 0):
        raise ValueError('Expected historical auxiliary training forecasts')
    heads = {}
    for key, mask in (('detect', ~alarm), ('cancel', alarm)):
        y = event[mask]
        target = y if key == 'detect' else ~y
        summary = _support(y, target, issue[mask], x['pa'][mask])
        heads[key] = dict(target=TARGETS[key], support=summary, **_fit(_matrix(x, mask), target))
    return dict(schema=SCHEMA, speed_ms=SPEED, lower_pa=LOWER_PA, ridge=ref.RIDGE,
                features=list(FEATURES), width=WIDTH, loss='mean_bce', heads=heads)


def predict(model, rows):
    """Return P(observed speed >= 30 m/s) in input order, without labels."""
    x, alarm = _predictors(rows)
    if (model['schema'] != SCHEMA or model['speed_ms'] != SPEED or model['lower_pa'] != LOWER_PA
            or model['ridge'] != ref.RIDGE or model['width'] != WIDTH or tuple(model['features']) != FEATURES
            or model['heads'].keys() != TARGETS.keys()):
        raise ValueError('Incompatible DUAL72 model')
    probabilities = np.empty(len(alarm), dtype=np.float64)
    for key, mask in (('detect', ~alarm), ('cancel', alarm)):
        head = model['heads'][key]
        beta = np.asarray(head['coefficients'], dtype=float)
        if head['target'] != TARGETS[key] or beta.shape != (WIDTH,) or not np.isfinite(beta).all():
            raise ValueError('Invalid DUAL72 coefficients or target')
        if mask.any():
            logits = np.einsum('ij,j->i', _matrix(x, mask), beta, optimize=False)
            if not np.isfinite(logits).all():
                raise ValueError('Nonfinite wind logits')
            # expit(-z) avoids cancellation in 1 - expit(z) for large z.
            probabilities[mask] = expit(logits if key == 'detect' else -logits)
    return probabilities
