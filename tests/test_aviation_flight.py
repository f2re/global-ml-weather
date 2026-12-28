"""Synthetic checks only. No aircraft forecasts, measured training or verification."""
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from global_weather.aviation_flight import (
    CHANNELS, EDR_UNIT, HOUR, FlightAdmission, FlightReport, FlightRiskDecoder, _bracket,
)
from global_weather.grid import build_grid, latlon


@pytest.fixture
def example():
    grid = build_grid(0)
    lat, lon = map(float, latlon(grid.xyz[3]))
    issue = datetime(2020,1,3,tzinfo=timezone.utc)
    valid = issue + 3*HOUR
    registered = frozenset({("PIREP","a"*64),("AIRCRAFT_EDR","b"*64),("AIREP","c"*64)})
    policy = FlightAdmission(grid.fingerprint, registered, "train", issue-12*HOUR, issue+73*HOUR,
                             issue+100*HOUR, True)
    row = FlightReport("example", 0, "PIREP", "a"*64, valid, valid+HOUR, lat, lon, 50000.,
                       "measured_pressure_pa", "icing", "1", True, True)
    model = FlightRiskDecoder()
    state = torch.zeros(grid.n_cells,37,16, requires_grad=True)
    args = dict(state=state, grid=grid, target_surface_pa=np.full(grid.n_cells, 100000.),
                admission=policy, issue=issue, lead_hours=3)
    return model, args, row


def test_gradients_and_frozen_state(example):
    model,args,row = example
    turbulence = replace(row,channel="turbulence",value=False)
    edr = replace(row,observation_id="peak",channel="edr_peak_60s",source="AIRCRAFT_EDR",
                  source_sha256="b"*64,value=0.,unit=EDR_UNIT,window_seconds=60,aggregation="max")
    for change in (dict(window_seconds=30), dict(aggregation="mean"), dict(window_seconds=None),
                   dict(aggregation=None), dict(value=-0.1)):
        with pytest.raises(ValueError):
            model.loss(**args,reports=[replace(edr,**change)])
    value,n = model.loss(**args,reports=[row,turbulence,edr])
    value.backward()
    assert n == dict.fromkeys(CHANNELS,1)
    assert args["state"].grad is None
    for layer in model.heads:
        assert torch.isfinite(layer.bias.grad).all() and layer.bias.grad.abs().sum() > 0
    with pytest.raises(RuntimeError,match="blocked"):
        model(args["state"])


def test_null_qc_underground_and_explicit_negative(example):
    model,args,row = example
    args["target_surface_pa"][3] = 51000.
    loss,n = model.loss(**args,reports=[replace(row,value=False),
        replace(row,observation_id="unknown",channel="turbulence",value=None),
        replace(row,observation_id="qc",channel="turbulence",qc_passed=False),
        replace(row,observation_id="buried",channel="turbulence",pressure_pa=50500.)])
    loss.backward()
    assert n == dict(icing=1,turbulence=0,edr_peak_60s=0)
    assert model.heads[0].bias.grad.item() > 0
    assert model.heads[1].bias.grad is None and model.heads[2].bias.grad is None
    with pytest.raises(ValueError,match="No eligible"):
        model.loss(**args,reports=[replace(row,value=None)])


def test_log_pressure_and_spherical_lookup(example):
    model,args,row = example
    assert _bracket(100.) == (36,36,0.)
    assert _bracket(100000.) == (0,0,0.)
    p = float(np.sqrt(50000*55000))
    lo,hi,w = _bracket(p)
    assert hi == lo+1 and w == pytest.approx(.5)
    with torch.no_grad():
        args["state"].fill_(float("nan"))
        args["state"][3,lo] = 2.
        args["state"][3,hi] = 4.
    seen = []
    model.features.register_forward_pre_hook(lambda m,x:seen.append(x[0].clone()))
    model.loss(**args,reports=[replace(row,pressure_pa=p)])
    torch.testing.assert_close(seen[0][:,:16], torch.full((1,16),3.))


@pytest.mark.parametrize("change", [
    dict(source="METAR"), dict(source_sha256="b"*64), dict(pressure_pa=0.),
    dict(vertical_reference="flight_level"), dict(longitude=181.), dict(latitude=float("nan")),
    dict(value=1), dict(channel="edr_peak_60s",value=.2,unit=EDR_UNIT),
    dict(channel="edr_peak_60s",source="AIRCRAFT_EDR",source_sha256="b"*64,unit="m2 s-3",value=.2),
    dict(channel="edr_peak_60s",source="AIRCRAFT_EDR",source_sha256="b"*64,unit=EDR_UNIT,value=-.1),
    dict(observed_at=datetime(2020,1,3,3)), dict(observation_id=""),
])
def test_invalid_observation(example,change):
    model,args,row = example
    with pytest.raises(ValueError):
        model.loss(**args,reports=[replace(row,**change)])


def test_time_admission_and_duplicates(example):
    model,args,row = example
    for rows in ([row,replace(row,revision=1)], [replace(row,observed_at=args["issue"])],
                 [replace(row,received_at=args["issue"])],
                 [replace(row,received_at=args["admission"].as_of+HOUR)]):
        with pytest.raises(ValueError):
            model.loss(**args,reports=rows)
    for change in (dict(sources=frozenset()), dict(role="test"), dict(grid_fingerprint="wrong"),
                   dict(start=args["issue"]), dict(stop=args["issue"]+72*HOUR),
                   dict(qualified_surface_pressure=False)):
        with pytest.raises(ValueError):
            model.loss(**dict(args,admission=replace(args["admission"],**change)),reports=[row])
    model.eval()
    args["admission"] = replace(args["admission"],role="validation")
    with pytest.raises(ValueError):
        model.loss(**args,reports=[row])
    with torch.no_grad():
        assert model.loss(**args,reports=[row])[1]["icing"] == 1
