import numpy as np
import pytest

from scripts.aviation_assimilation import by_time, paired
from scripts.stability_score import G0, ISSUE, WP, inventory, upper_wind


def test_only_complete_both_forecasts_enter_scoring():
    files = {"both_base.npz": "a"*64, "both_localized.npz": "b"*64}
    issued = dict(issue=ISSUE.isoformat(), hours=72, wp_sha256=WP, checkpoint_sha256="ck",
                  target_windows_read=False, files={**files, "trace_both.npz": "", "cold_base.npz": ""})
    assert inventory(issued, "ck") == files
    for change in ({"hours": 3}, {"target_windows_read": True}, {"files": {"both_base.npz": "a"*64}},
                   {"files": {**files, "both_x/../other.npz": ""}}):
        with pytest.raises(ValueError):
            inventory({**issued, **change}, "ck")


def test_height_is_strict_and_requires_unambiguous_observed_collocation():
    base = dict(observed_at=ISSUE.isoformat(), profile_id="launch", latitude=0., longitude=1.,
                pressure_pa=2000., variable="v", value=2.)
    phi = dict(base, variable="geopotential", value=25000 * G0)
    assert not upper_wind([base, phi])
    phi["value"] += 1.
    assert upper_wind([base, phi, dict(base, pressure_pa=2300.)]) == [base]
    assert not upper_wind([base, phi, phi])
    assert not upper_wind([base, dict(phi, profile_id="other")])


def test_custom_arms_respect_common_support_and_default_av20_validation():
    obs = np.array([3., 7., 8.])
    arms = {"both_base": obs + 1., "both_M10": np.array([2., 7., np.nan])}
    normal = np.array([3., np.nan, 4.])
    with pytest.raises(ValueError):
        paired(obs, arms, normal, obs)
    with pytest.raises(ValueError):
        paired(obs, arms, normal, obs, expected_arms=(*arms, "missing"))
    scores = by_time(obs, arms, normal, obs, np.array([3., 6., 9.]),
                     np.array([True, False, True]), "m/s", expected_arms=tuple(arms))
    assert scores["n"] == 2 and scores["climate"]["n"] == 1
    assert scores["full"]["rmse"]["both_M10"] == pytest.approx(np.sqrt(0.5))
    assert scores["climate"]["rmse"]["both_M10"] == 1.
    assert scores["by_lead"]["9"]["n"] == 0


def test_height_bands_partition_unambiguous_wind_at_exact_boundaries():
    from scripts.stability_score import wind_bands
    rows = []
    for i, height in enumerate((2000, 2001, 10000, 25000, 25001)):
        wind = dict(observed_at=ISSUE.isoformat(), profile_id=str(i), latitude=0., longitude=1.,
                    pressure_pa=2000., variable="u", value=2.)
        rows.extend([wind, dict(wind, variable="geopotential", value=height*G0)])
    bands = wind_bands(rows)
    assert [len(group) for group in bands.values()] == [1, 1, 1, 0, 0, 1, 1]


def test_cold_matrix_requires_explicit_symmetric_inventory():
    files = {f"{arm}_{mode}.npz": "a"*64 for arm in ("cold", "both") for mode in ("base", "terrain")}
    issued = dict(issue=ISSUE.isoformat(), hours=72, wp_sha256=WP, checkpoint_sha256="ck",
                  target_windows_read=False, files=files)
    assert inventory(issued, "ck", ("base", "terrain")) == files
    for names in (("base", "x"), ("base", "../terrain"), ("base", "terrain", "terrain")):
        with pytest.raises(ValueError):
            inventory(issued, "ck", names)
    del files["cold_base.npz"]
    with pytest.raises(ValueError):
        inventory(issued, "ck", ("base", "terrain"))
