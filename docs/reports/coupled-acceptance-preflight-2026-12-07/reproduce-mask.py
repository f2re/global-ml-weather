"""Reproduce the displaced geopotential counterexample on a synthetic column."""
import json
import runpy

import torch


fixture = runpy.run_path("tests/test_coupled.py")
network = fixture["coupled"]()
issue = fixture["utc"]("2024-06-01T00:00:00Z")
level = fixture["PRESSURE_HPA"].index(850)
analysed = network.analysis_state(issue, None, None)


def check():
    raw = network.forecast_from_analysis(analysed, horizon_hours=0)[0]
    emitted, _ = next(network.issue_forecast_from_analysis(analysed, horizon_hours=0))
    geopotential = raw.profiles[0, :, 4].detach()
    return {
        "geopotential_850_m2_s2": float(geopotential[level]),
        "issued_850_hpa": bool(emitted.profile_variable_mask[0, level, 0]),
    }, geopotential.diff()


base, base_layers = check()
with torch.no_grad():
    network.forecast_model.head.bias[4] += 0.6
shifted, shifted_layers = check()
difference = (base_layers - shifted_layers).abs().max().item()
print(json.dumps({
    "data_kind": "synthetic_analytic_column",
    "synthetic_surface_pressure_hpa": 800,
    "terrain_m": 2000,
    "base": base,
    "shifted": shifted,
    "max_change_in_layer_geopotential_m2_s2": difference,
}))
assert not base["issued_850_hpa"] and shifted["issued_850_hpa"]
assert abs(shifted["geopotential_850_m2_s2"] - base["geopotential_850_m2_s2"] - 6000) < 0.1
assert difference < 0.1
