"""Optional, loss-only aircraft observation decoder. Never used by the forecast path."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .grid import SphereGrid, unit_xyz
from .vertical import PRESSURE_HPA

CHANNELS = ("icing", "turbulence", "edr_peak_60s")
EDR_UNIT = "m^(2/3) s^-1"  # epsilon^(1/3), not epsilon
LEVELS = np.array(PRESSURE_HPA) * 100
HOUR = timedelta(hours=1)


@dataclass(frozen=True)
class FlightReport:
    """One explicit outcome at one measured pressure. Null means no observation."""
    observation_id: str  # Stable canonical ID across all revisions and retransmissions
    revision: int
    source: str
    source_sha256: str
    observed_at: datetime
    received_at: datetime
    latitude: float
    longitude: float
    pressure_pa: float
    vertical_reference: str
    channel: str
    unit: str
    value: bool | float | None
    qc_passed: bool
    window_seconds: int | None = None
    aggregation: str | None = None


@dataclass(frozen=True)
class FlightAdmission:
    """Set by the caller from verified receipts and a pre-guarded split, never from reports."""
    grid_fingerprint: str
    sources: frozenset[tuple[str, str]]
    role: str
    start: datetime
    stop: datetime
    as_of: datetime
    qualified_surface_pressure: bool


def _utc(t):
    if not isinstance(t, datetime) or t.utcoffset() != timedelta(0):
        raise ValueError("Require timezone-aware UTC")
    return t


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _target(r, admission, valid, seen):
    if (not isinstance(r.observation_id, str) or not r.observation_id.strip()
            or type(r.revision) is not int or r.revision < 0
            or re.fullmatch("[0-9a-f]{64}", r.source_sha256) is None
            or (r.source, r.source_sha256) not in admission.sources):
        raise ValueError("Unverified aircraft observation identity")
    key = r.observation_id, r.channel
    if key in seen:
        raise ValueError("Resolve duplicate reports and revisions before training")
    seen.add(key)
    if (_utc(r.observed_at) != valid or not valid <= _utc(r.received_at) <= admission.as_of
            or not all(map(_finite, (r.latitude, r.longitude, r.pressure_pa)))
            or abs(r.latitude) > 90 or abs(r.longitude) > 180
            or r.vertical_reference != "measured_pressure_pa"
            or not LEVELS[-1] <= r.pressure_pa <= LEVELS[0]):
        raise ValueError("Invalid report time, location or measured pressure")
    if r.channel not in CHANNELS or type(r.qc_passed) is not bool:
        raise ValueError("Unknown channel or QC status")
    j = CHANNELS.index(r.channel)
    if j < 2:
        if r.source not in ("PIREP", "AIREP") or r.unit != "1":
            raise ValueError("Binary event needs an explicit aircraft report")
    elif (r.source != "AIRCRAFT_EDR" or r.unit != EDR_UNIT or r.aggregation != "max"
          or type(r.window_seconds) is not int or r.window_seconds != 60):
        raise ValueError("Expected measured airborne 60 s peak EDR in cube-root units")
    if not r.qc_passed or r.value is None:
        return None
    if j < 2 and type(r.value) is not bool:
        raise ValueError("Use explicit True, False or unknown None")
    if j == 2 and (not _finite(r.value) or r.value < 0):
        raise ValueError("Invalid measured EDR")
    return j


def _bracket(p):
    right = int(np.searchsorted(-LEVELS, -p))
    if LEVELS[right] == p:
        return right, right, 0.
    left = right - 1
    weight = math.log(p/LEVELS[left]) / math.log(LEVELS[right]/LEVELS[left])
    return left, right, weight


class FlightRiskDecoder(nn.Module):
    """Train an auxiliary readout only. No aviation product can be issued by this module."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(16 + 5, 32), nn.SiLU())
        self.heads = nn.ModuleList(nn.Linear(32, 1) for _ in CHANNELS)

    def forward(self, *args, **kwargs):
        raise RuntimeError("Flight forecast blocked: no qualified operational decoder")

    def loss(self, state: torch.Tensor, grid: SphereGrid, target_surface_pa: np.ndarray,
             reports: list[FlightReport], admission: FlightAdmission, issue: datetime, lead_hours: int):
        """Return mean of active channel losses and counts. Never use forecast pressure for QC."""
        if (admission.role != ("train" if self.training else "validation")
                or (not self.training and torch.is_grad_enabled())
                or admission.qualified_surface_pressure is not True
                or admission.grid_fingerprint != grid.fingerprint or not admission.sources):
            raise ValueError("Unqualified split, grid, sources or surface pressure")
        _utc(admission.as_of)
        if (type(lead_hours) is not int or lead_hours not in range(3, 73, 3)
                or not _utc(admission.start) <= _utc(issue) - 12*HOUR
                or issue + 72*HOUR >= _utc(admission.stop)):
            raise ValueError("Forecast window must lie inside one guarded split")
        if (state.shape != (grid.n_cells, 37, 16) or not state.is_floating_point()
                or target_surface_pa.shape != (grid.n_cells,)):
            raise ValueError("Expected aligned cell, pressure and hidden axes")
        seen = set()
        cells, lower, upper, weights, context, channels, labels = [], [], [], [], [], [], []
        for row in reports:
            j = _target(row, admission, issue + lead_hours*HOUR, seen)
            if j is None:
                continue
            cell = int(grid.locate(row.latitude, row.longitude))
            lo, hi, weight = _bracket(row.pressure_pa)
            ps = float(target_surface_pa[cell])
            if not math.isfinite(ps) or not 0 < ps <= 120000:
                raise ValueError("Missing or invalid target surface pressure")
            if LEVELS[lo] > ps:  # do not interpolate through an underground endpoint
                continue
            cells.append(cell)
            lower.append(lo)
            upper.append(hi)
            weights.append(weight)
            context.append((*unit_xyz(row.latitude, row.longitude),
                            math.log(row.pressure_pa/100000.), lead_hours/72.))
            channels.append(j)
            labels.append(float(row.value))
        if not cells:
            raise ValueError("No eligible aircraft targets")
        frozen = state.detach()
        latent = torch.lerp(frozen[cells, lower], frozen[cells, upper], state.new_tensor(weights)[:, None])
        if not torch.isfinite(latent).all():
            raise ValueError("Invalid forecast state")
        x = self.features(torch.cat((latent, state.new_tensor(context)), dim=1))
        target = state.new_tensor(labels)
        index = torch.tensor(channels, device=state.device)
        parts, counts = [], {}
        for j, head in enumerate(self.heads):
            counts[CHANNELS[j]] = channels.count(j)
            if counts[CHANNELS[j]] == 0:
                continue  # an unknown outcome cannot update an inactive head
            mask = index == j
            score = head(x[mask]).squeeze(-1)
            if j == 2:
                parts.append(F.smooth_l1_loss(F.softplus(score), target[mask]))
            else:
                parts.append(F.binary_cross_entropy_with_logits(score, target[mask]))
        total = torch.stack(parts).mean()
        if not torch.isfinite(total):
            raise ValueError("Nonfinite flight loss")
        return total, counts
