"""Work diagnostics and optional dissipative divergence feedback for direct-10.

Each context owns one sequential forecast. Energy is specific energy (J/kg).
The global wave budget uses normalized horizontal areas and dp/p0 quadrature.
Its potential is for the carried linear perturbations. The learned background,
mask transitions and decoder increments are separate from the wave subsystem.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch

from . import hydrostatic_adjustment as hydro
from .direct_wind_momentum import STEP_SECONDS, forced_coriolis
from .profile_physics import RD


def kinetic(w):
    return .5 * w.square().sum(-1)


def dissipate(wind, selected, above, op, area, dt):
    """Subtract lambda D*D w on complete rows, with D* = -grad(Phi).

    D = -A^-1 G^T A, G = grad. Nominal kinematic viscosity is a cell
    area divided by 3h, a numerical scale, not a measured stress. The
    level-wise step satisfies lambda ||D*Dw||²_A <= ||Dw||²_A, hence
    delta K <= -lambda ||Dw||²_A/2. No pointwise speed limiter.
    """
    div = hydro.divergence(wind, selected, op, area)
    adjoint, _ = op.acceleration(div, above)
    adjoint = torch.where(selected[..., None], adjoint, 0.)
    numerator = (area[:, None] * div.square()).sum(0)
    denominator = (area[:, None] * adjoint.square().sum(-1)).sum(0)
    limit = numerator / denominator.clamp_min(torch.finfo(wind.dtype).tiny)
    length = torch.minimum(area.mean() * dt / STEP_SECONDS, limit)
    return wind - length[:, None] * adjoint


def _to_row(values):
    numbers = torch.stack(list(values.values()))
    if not torch.isfinite(numbers).all():
        raise FloatingPointError("Nonfinite energy diagnostic")
    return dict(zip(values, numbers.tolist(), strict=True))


def integrate(wind, phi, above, support, op, area, f, h, m, ref, substeps,
              *, controlled, previous, cell):
    """Mirror hydro.waves and partition pressure work along actual substeps."""
    t0, sigma = ref
    dt = STEP_SECONDS / substeps
    mass = area[:, None] / area.sum() * m * support
    _, stencil = op.acceleration(phi, above)
    selected = support & stencil
    old_a, old_t = previous if previous is not None else (
        torch.zeros_like(phi[:, :1]), torch.zeros_like(phi))
    carried = old_a + RD*(old_t @ h.T)
    background, _ = op.acceleration(phi - carried, above)
    memory, _ = op.acceleration(carried, above)
    # For exact forced rotation, displacement projected on acceleration
    # equals dt*tan(f dt/2)/(f dt/2) times projected endpoint mean.
    angle = f[:, None] * dt * .5
    factor = (.5*dt*torch.sinc(angle/torch.pi)/angle.cos())[..., None]

    def potential(a, tv):
        positive = sigma > 0
        thermal = (m * tv.square() / torch.where(positive, sigma, 1.) * positive).sum(-1)
        return .5*(area*(a[:, 0].square()/(RD*t0) + RD*thermal)).sum()/area.sum()

    def kick(w):
        da, dtv = hydro.rates(hydro.divergence(w, selected, op, area), h, m, t0, sigma)
        return da, torch.where(above, dtv, 0.)

    start = kinetic(wind)
    da, dtv = kick(wind)
    anchor, thermal = .5*dt*da, .5*dt*dtv
    external, prior, local, sink = (torch.zeros_like(phi) for _ in range(4))
    dissipation_check = []
    path = []
    for i in range(substeps):
        pressure = phi + anchor + RD*(thermal @ h.T)
        accel, _ = op.acceleration(pressure, above)
        rotated = forced_coriolis(wind, accel, f, seconds=dt)
        delta = factor*(wind + rotated)
        external += (delta * background).sum(-1)
        prior += (delta * memory).sum(-1)
        local += (delta * (accel - background - memory)).sum(-1)
        wind = rotated
        if controlled:
            wind = dissipate(rotated, selected, above, op, area, dt)
            removed = kinetic(rotated)-kinetic(wind)
            dissipation_check.append((mass * removed).sum(0).min())
            sink += removed
        path.append(torch.stack((kinetic(wind[cell, -1]), external[cell, -1],
                                 prior[cell, -1], local[cell, -1], sink[cell, -1])))
        da, dtv = kick(wind)
        length = dt if i+1 < substeps else .5*dt
        anchor = anchor + length*da
        thermal = thermal + length*dtv

    if controlled and torch.stack(dissipation_check).min() < -1.e-10:
        raise FloatingPointError("Divergence operator added global kinetic energy")
    end = kinetic(wind)
    terms = dict(k_start=start, k_end=end, background_work=external,
                 carried_work=prior, substep_work=local, removed=sink,
                 kinetic_residual=end-start-external-prior-local+sink)
    if terms['kinetic_residual'].abs().max() > 1.e-5:
        raise FloatingPointError("Pressure work does not close")
    total = {k: (mass*v).sum() for k, v in terms.items()}
    a, tv = old_a+anchor, old_t+thermal
    pe = potential(a, tv)-potential(old_a, old_t)
    carried_tv = torch.where(above, tv, 0.)
    total.update(potential_change=pe, mask_change=potential(a, carried_tv)-potential(a, tv),
                 split_residual=pe+total['carried_work']+total['substep_work'])
    top = {k: v[cell, -1] for k, v in terms.items()}
    ring = torch.unique(torch.cat((op.neighbours[cell], op.neighbours.new_tensor([cell]))))
    region = {k: (v[ring, -1]*area[ring]).sum()/area[ring].sum() for k, v in terms.items()}
    # Top work is on an isobar. The neighborhood mean is not a flux integral.
    row = dict(global_jkg=_to_row(total), top_jkg=_to_row(top),
               neighborhood_top_jkg=_to_row(region), cell=cell,
               top_complete=bool(selected[ring, -1].all()),
               path_keys=['kinetic', 'background_work', 'carried_work', 'substep_work', 'removed'],
               top_path_jkg=torch.stack(path).tolist(), substep_seconds=dt,
               controlled=controlled)
    return (wind, anchor, thermal), (a, carried_tv), row


@contextmanager
def energy_adjustment(model, controlled=True, substeps=96, cell=877):
    """Trace each 3 h wave solve and the subsequent learned wind increment."""
    if type(cell) is not int or not 0 <= cell < model.grid.n_cells or type(controlled) is not bool:
        raise ValueError("Invalid trace cell or control flag")
    records = []
    previous = None
    last_wave = None

    def traced(*args):
        nonlocal previous, last_wave
        result, previous, row = integrate(*args, controlled=controlled, previous=previous, cell=cell)
        area, m = args[5], args[8]
        last_wave = kinetic(result[0]), area[:, None] / area.sum() * m
        records.append(row)
        return result

    with patch.object(hydro, 'waves', traced), hydro.wave_adjustment(model, substeps):
        parent = hydro.joint.direct_wind_step

        def step(*args):
            out = parent(*args)
            _, frame, wind, support, _ = out
            lead = args[6]
            row = records[-1]
            row['lead'] = lead
            exposed = frame.profiles[..., 4] >= hydro.G0*model.terrain_elevation_m[:, None]
            exposed = exposed & frame.profile_variable_mask[..., 2:4].all(-1)
            before, mass = last_wave
            after = kinetic(wind.double())
            # Split the decoder work on retained support from mass entering
            # and leaving the geometric mask. Their sum bridges to next k_start.
            common = support & exposed
            row['global_jkg'].update(_to_row({
                'decoder_change': (mass * torch.where(common, after-before, 0.)).sum(),
                'mask_kinetic_gain': (mass * torch.where(exposed & ~support, after, 0.)).sum(),
                'mask_kinetic_loss': (mass * torch.where(support & ~exposed, before, 0.)).sum(),
            }))
            # Includes fallback on changed masks and float32 publication.
            row['top_jkg']['decoder_change'] = (
                float(kinetic(wind[cell, -1].double())) - row['top_jkg']['k_end'])
            row['top_supported_before'] = bool(support[cell, -1])
            return out

        with patch.object(hydro.joint, 'direct_wind_step', step):
            yield records
