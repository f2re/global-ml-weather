import numpy as np
import pytest

from scripts.verify_joint_development import score_temperature


def test_frozen_temperature_choice_uses_only_selection_and_common_pairs():
    truth = np.full((4, 3, 2), 280.0)
    forecast = np.stack((truth + 2, truth - 4), axis=-1)
    persistence = np.array([[278.0, 278.0], [278.0, np.nan], [288.0, 288.0], [288.0, 288.0]])
    climatology = np.full_like(truth, 283.0)
    support = np.ones_like(truth, dtype=bool)

    result = score_temperature(forecast, persistence, climatology, truth, support)

    assert result["selected_variant"] == "half_persistence"
    assert result["selection"]["half_persistence"]["rmse_k"] == 0
    assert result["selection"]["neural"]["count"] == result["selection"]["persistence"]["count"] == 9
    assert result["check"]["half_persistence"]["rmse_k"] == 5
    assert result["check"]["neural"]["rmse_k"] == 2
    assert {lead: row["neural"]["count"] for lead, row in result["by_lead"].items()} == {
        "24": 4, "48": 4, "72": 4,
    }


def test_blend_guards_dewpoint_and_empty_pairs():
    truth = np.full((4, 3, 1), 278.0)
    forecast = np.broadcast_to(np.array([282.0, 279.0]), (*truth.shape, 2))
    persistence = np.full((4, 1), 270.0)
    support = np.ones_like(truth, dtype=bool)

    result = score_temperature(forecast, persistence, truth, truth, support)
    assert result["selection"]["half_persistence"]["bias_k"] == 1

    support[3, 1] = False
    with pytest.raises(ValueError, match="support is missing"):
        score_temperature(forecast, persistence, truth, truth, support)
