from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from global_weather.grid import build_grid
from global_weather.wind_readout import AXIS, STEP, damping, transport, wind_examples
from scripts.prepare_wind_extremes import select, triggers, valid_events


def test_balanced_update_missing_stencil_and_transfer_of_wind_error():
    f = torch.tensor([1.e-4])
    fields = torch.zeros(1, 3, 6)
    fields[..., 2] = 10.
    frame = SimpleNamespace(profiles=fields, profile_variable_mask=torch.ones_like(fields, dtype=torch.bool))
    force = torch.zeros(1, 3, 2)
    force[..., 1] = .001
    ok = torch.tensor([[True, True, False]])
    gradient = SimpleNamespace(acceleration=lambda phi, valid: (force, ok))
    model = SimpleNamespace(isobaric_gradient=gradient, terrain_elevation_m=torch.zeros(1), coriolis_f=f)
    alpha = damping(torch.tensor([5000., 10000., 10000.]))[:, None]
    wind = fields[..., 2:4]
    torch.testing.assert_close(transport(wind, frame, frame, model, alpha), wind)
    disturbed = wind.clone()
    disturbed[..., 0] += 10.
    first = transport(disturbed, frame, frame, model, alpha)
    assert first[0, 1, 1].item() == pytest.approx(-10*np.sin(1.08))
    assert first[0, 0, 1].item() == pytest.approx(first[0, 1, 1].item()/4)
    torch.testing.assert_close(first[:, 2], wind[:, 2])
    for _ in range(24):
        disturbed = transport(disturbed, frame, frame, model, alpha)
    torch.testing.assert_close(disturbed[:, 0], wind[:, 0], atol=1e-5, rtol=0)
    assert (disturbed - wind).norm(dim=-1).max() <= 10.001


def test_disjoint_and_strict_event_thresholds():
    t = datetime(2024, 1, 1, tzinfo=timezone.utc)
    prior = [t + 31 * STEP]
    chosen = select([t + i * STEP for i in range(200)], prior, 20)
    assert all(abs(a-b) >= 28 * STEP for a in chosen for b in chosen + prior if a != b)
    assert not set(chosen).intersection(prior)
    assert not triggers([275., 270., 3., 4.], np.array([275., 275., 5.])).any()
    assert not valid_events(np.array([True, True, True, False]))[-1]


def test_wind_units_and_interpolation_operator():
    issue = datetime(2024, 1, 1, tzinfo=timezone.utc)
    grid = build_grid(0)
    shape = (grid.n_cells, 37)
    model = SimpleNamespace(grid=grid, xyz=torch.tensor(grid.xyz), pressure_pa=torch.tensor(AXIS),
                            mean=torch.zeros(37, 5), std=torch.ones(37, 5),
                            normalization=SimpleNamespace(at=lambda variable, p: (None, np.ones_like(p), True)),
                            climatology=SimpleNamespace(sample=lambda t: (np.zeros((*shape, 5)), np.ones((*shape, 5), bool))))
    rows = [dict(latitude=-75., longitude=177., observed_at=issue + STEP * k, value=3.,
                 variable=v, units="m s-1", pressure_pa=p) for v in ("u", "v") for p,k in [(4200., .3),(100., 24)]]
    frames = []
    for k in range(25):
        a = torch.randn(*shape, 6)
        f = SimpleNamespace(profiles=a, profile_mask=torch.ones(shape, dtype=torch.bool),
                            profile_variable_mask=torch.ones_like(a, dtype=torch.bool), wind_basis="local_enu_vector",
                            valid_time=issue + k * STEP, lead_hours=k * 3)
        frames.append((f, None, a[..., 2:4], torch.ones(*shape, 16)))
    result = wind_examples(model, frames, rows, issue)
    np.testing.assert_allclose(result["direct"], result["damped"])
    with pytest.raises(ValueError, match="m s-1"):
        wind_examples(model, frames, [dict(rows[0], units="knots")], issue)
    with pytest.raises(ValueError, match="domain"):
        wind_examples(model, frames, [dict(rows[0], observed_at=issue)], issue)


def test_admission_only_uses_history_and_does_not_replace_issues():
    from scripts.prepare_wind_extremes import admit

    times = [datetime(2024, 1, 1, tzinfo=timezone.utc) + i * STEP for i in range(3)]

    def history(t, limit, policy):
        return None, np.array([t != times[1]]), [] if t == times[2] else [{}]

    data = SimpleNamespace(forecast_history=history)
    kept, missing = admit(data, times, None)
    assert kept == times[:1]
    assert [row["issue"] for row in missing] == [t.isoformat() for t in times[1:]]
    assert missing[0]["station_scalars"] == 0 and missing[1]["profiles"] == 0
    with pytest.raises(ValueError, match="No complete"):
        admit(data, times[1:], None)
