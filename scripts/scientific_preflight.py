"""Validate the preregistration for the coupled blind forecast experiment."""
from __future__ import annotations

from datetime import datetime, timedelta
import math
import re


HISTORY = timedelta(hours=12)
HORIZON = timedelta(hours=72)
ISSUE_STEP = timedelta(hours=3)
DIGEST_FIELDS = (
    "checkpoint_sha256",
    "config_sha256",
    "normalization_sha256",
    "data_manifest_sha256",
    "lineage_manifest_sha256",
    "control_artifacts.joint-physical.checkpoint_sha256",
    "control_artifacts.joint-physical.config_sha256",
    "control_artifacts.joint-physical.normalization_sha256",
    "control_artifacts.climatology.artifact_sha256",
    "control_artifacts.climatology.policy_sha256",
    "control_artifacts.persistence.policy_sha256",
    "control_artifacts.coupled_without_bridge.policy_sha256",
    "scoring_support.target_manifest_sha256",
    "scoring_support.station_admission_manifest_sha256",
    "scoring_support.scoring_protocol_sha256",
)


def _get(record, field):
    for key in field.split("."):
        if not isinstance(record, dict):
            return None
        record = record.get(key)
    return record


def _nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def _digest(value, length):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _utc(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|\+00:00)", value
    ):
        raise ValueError("expected a UTC timestamp")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _periods(record, field, blockers):
    value = _get(record, field)
    if not isinstance(value, list) or not value:
        blockers.append(f"{field}: expected a nonempty list of UTC intervals")
        return []

    result = []
    for index, pair in enumerate(value):
        try:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("expected [start, end)")
            start, end = map(_utc, pair)
            if start >= end:
                raise ValueError("start must precede end")
            result.append((start, end))
        except ValueError as exc:
            blockers.append(f"{field}[{index}]: {exc}")
    return result


def _overlap(left, right):
    return left[0] < right[1] and right[0] < left[1]


def _check_splits(record, blockers):
    names = ("train", "validation", "test", "guard", "previously_seen")
    splits = {name: _periods(record, f"splits.{name}", blockers) for name in names}
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            # Earlier diagnostic use may also have overlapped development data.
            if right == "previously_seen" and left != "test":
                continue
            if any(_overlap(a, b) for a in splits[left] for b in splits[right]):
                blockers.append(f"splits.{left} overlaps splits.{right}")

    issues = sorted(_periods(record, "test_issue_periods", blockers))
    if any(_overlap(a, b) for a, b in zip(issues, issues[1:])):
        blockers.append("test_issue_periods: issuance intervals overlap")
    for start, end in issues:
        if any(t.hour % 3 or t.minute or t.second for t in (start, end)):
            blockers.append("test_issue_periods: endpoints must align to the 3-hour UTC cycle")
            continue
        try:
            first_input = start - HISTORY
            last_target = end - ISSUE_STEP + HORIZON
        except OverflowError:
            blockers.append("test_issue_periods: history or horizon exceeds supported dates")
            continue
        if not any(a <= first_input and last_target < b for a, b in splits["test"]):
            blockers.append(
                f"test_issue_periods: {start.isoformat()} to {end.isoformat()} exceeds test "
                "support after applying the 12-hour history and 72-hour target horizon"
            )


def check(record, *, mandate_revision):
    """Return metadata blockers. This check never grants execution or acceptance."""
    if not isinstance(record, dict):
        return ["Expected a JSON passport object"]

    blockers = []
    expected = {
        "schema": "global-weather-experiment-1",
        "purpose": "research",
        "model_id": "coupled",
        "baseline": "joint-physical",
        "mandate_revision": mandate_revision,
    }
    for field, value in expected.items():
        if record.get(field) != value:
            blockers.append(f"{field}: expected {value}")
    for field in ("experiment_id", "task_id", "hypothesis", "falsifying_observation"):
        if not _nonblank(record.get(field)):
            blockers.append(f"{field}: required")
    for field in DIGEST_FIELDS:
        if not _digest(_get(record, field), 64):
            blockers.append(f"{field}: expected SHA256")
    if not _digest(record.get("git_sha"), 40):
        blockers.append("git_sha: expected full Git SHA")

    sources = record.get("data_sources")
    if not isinstance(sources, list) or not sources or not all(map(_nonblank, sources)):
        blockers.append("data_sources: expected registered source identifiers")

    _check_splits(record, blockers)

    if _get(record, "scoring_support.arrival_time_basis") not in (
        "historical_receipts", "declared_archive_latency",
    ):
        blockers.append("scoring_support.arrival_time_basis: expected receipts or declared latency")
    for field in ("resources.gpu_count", "resources.wall_seconds_limit",
                  "thresholds.minimum_episodes"):
        value = _get(record, field)
        if type(value) is not int or value <= 0:
            blockers.append(f"{field}: expected positive integer")
    for field in ("resources.vram_gib", "resources.gpu_hours_limit",
                  "thresholds.cycle_latency_seconds"):
        value = _get(record, field)
        if not _number(value) or value <= 0:
            blockers.append(f"{field}: expected positive finite value")
    for field in ("thresholds.availability", "thresholds.minimum_issuance_coverage"):
        value = _get(record, field)
        if not _number(value) or not 0 < value <= 1:
            blockers.append(f"{field}: expected fraction in (0, 1]")
    for control in ("climatology", "persistence", "joint_physical", "without_bridge"):
        field = f"thresholds.skill_{control}"
        value = _get(record, field)
        if not _number(value) or value > 1:
            blockers.append(f"{field}: expected finite threshold at most 1")
    extremes = _get(record, "thresholds.extreme_event_metrics")
    if not isinstance(extremes, list) or not extremes or not all(map(_nonblank, extremes)):
        blockers.append("thresholds.extreme_event_metrics: specify required extreme-event criteria")
    if not _nonblank(_get(record, "approval.principal")):
        blockers.append("approval.principal: required")
    if _get(record, "approval.authorized") is not True:
        blockers.append("approval.authorized: preregistration requires explicit approval")
    if record.get("scientific_acceptance") is not False:
        blockers.append("scientific_acceptance: preregistration must leave acceptance pending")
    return blockers
