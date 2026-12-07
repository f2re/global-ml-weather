"""Couple multimodal analysis to the hydrostatic forecast core.

The analysis branch is used only to assimilate observations.  Its compact latent
state is translated to the 37-level hidden state expected by the hydrostatic
forecast branch.  The forecast branch then advances autonomously; observations
are not ingested a second time.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
import hashlib

import numpy as np
import torch
from torch import nn

from .joint_forecast_physics import apply_forecast_physics
from .model import ForecastFrame
from .observations import utc
from .pipeline.io import digest
from .vertical import PRESSURE_HPA

ARCHITECTURE = "coupled-multimodal-hydrostatic-v1"
CHECKPOINT_SCHEMA = 2
FORECAST_INPUT_BUFFERS = (
    "mean", "std", "norm_support", "pressure_pa", "log_pressure", "humidity_bias",
    "surface_scales", "surface_monthly", "surface_vertical_weight",
    "station_operator.cells", "station_operator.station_xyz",
    "terrain_elevation_m", "terrain_land_fraction", "terrain_slope",
)


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _buffer_digest(buffer: torch.Tensor) -> str:
    values = buffer.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    identity = hashlib.sha256(f"{buffer.dtype}:{tuple(buffer.shape)}:".encode())
    identity.update(values)
    return identity.hexdigest()


@dataclass(frozen=True)
class CoupledAnalysisState:
    """Hydrostatic initial state produced from a causal multimodal analysis."""

    hidden: torch.Tensor
    valid_time: datetime
    evidence: tuple
    analysis_schema: dict


@dataclass(frozen=True)
class SurfacePressureBoundary:
    """Frozen lower bounds in Pa on the attached forecast grid and terrain.

    Rows correspond to +0, +3, … hours. The producer must use an autonomous
    forecast with inputs available by the issue time. Missing bounds are masked.
    """

    issue_time: datetime
    input_cutoff: datetime
    grid_fingerprint: str
    terrain_fingerprint: str
    artifact_sha256: str
    lower_bound_pa: np.ndarray
    support: np.ndarray

    def snapshot(self, issue, grid, terrain_fingerprint, shape):
        cutoff = utc(self.input_cutoff)
        if utc(self.issue_time) != issue or cutoff > issue:
            raise ValueError("Surface pressure boundary must match the issue and its causal cutoff.")
        if self.grid_fingerprint != grid or self.terrain_fingerprint != terrain_fingerprint:
            raise ValueError("Surface pressure boundary must match the forecast grid and terrain.")
        if not _is_sha256(self.artifact_sha256):
            raise ValueError("Surface pressure boundary requires an artifact SHA256.")
        values = np.array(self.lower_bound_pa, order="C")
        support = np.array(self.support, order="C")
        if (values.shape != shape or values.dtype.kind not in "fiu" or values.dtype.itemsize > 8
                or support.shape != shape or support.dtype != np.bool_):
            raise ValueError("Surface pressure boundary needs numeric Pa and boolean support by lead and cell.")
        if (support & (~np.isfinite(values) | (values <= 0))).any():
            raise ValueError("Supported surface pressure lower bounds must be finite and positive.")
        values[~support] = 0
        values = values.astype(values.dtype.newbyteorder("<"), copy=False)
        header = digest({
            "schema": "surface-pressure-boundary-snapshot-v1",
            "issue_utc": issue.isoformat(),
            "input_cutoff_utc": cutoff.isoformat(),
            "grid_fingerprint": grid,
            "terrain_fingerprint": terrain_fingerprint,
            "array_shape": shape,
            "pressure_dtype": values.dtype.str,
        })
        snapshot_hash = hashlib.sha256(header.encode("ascii"))
        snapshot_hash.update(memoryview(values).cast("B"))
        snapshot_hash.update(memoryview(support).cast("B"))
        return values, support, snapshot_hash.hexdigest()


class LatentToPressureBridge(nn.Module):
    """Translate K latent slots into a residual correction on 37 pressure levels.

    Query vectors come from the hydrostatic background state.  Keys/values come
    from the assimilated latent slots.  A bounded gate keeps a fresh bridge near
    the established forecast background until it has been trained on paired
    analysis/forecast examples.
    """

    def __init__(self, source_hidden: int, target_hidden: int, *, heads: int = 4,
                 max_residual: float = 0.25):
        super().__init__()
        if min(source_hidden, target_hidden, heads) < 1 or target_hidden % heads:
            raise ValueError("Bridge dimensions are incompatible with attention heads.")
        if not 0 < max_residual <= 1:
            raise ValueError("max_residual must be within (0, 1].")
        self.source_hidden = int(source_hidden)
        self.target_hidden = int(target_hidden)
        self.heads = int(heads)
        self.max_residual = float(max_residual)
        self.source_projection = nn.Linear(source_hidden, target_hidden)
        self.query_norm = nn.LayerNorm(target_hidden)
        self.source_norm = nn.LayerNorm(target_hidden)
        self.attention = nn.MultiheadAttention(target_hidden, heads, batch_first=True)
        self.delta = nn.Sequential(
            nn.LayerNorm(target_hidden),
            nn.Linear(target_hidden, 2 * target_hidden),
            nn.GELU(),
            nn.Linear(2 * target_hidden, target_hidden),
            nn.Tanh(),
        )
        self.gate = nn.Linear(2 * target_hidden, target_hidden)
        nn.init.constant_(self.gate.bias, -2.0)
        # Start as an exact no-op.  The last layer learns first; deeper bridge
        # parameters then receive gradient without perturbing an existing model.
        nn.init.zeros_(self.delta[-2].weight)
        nn.init.zeros_(self.delta[-2].bias)

    def extra_repr(self):
        return (f"source_hidden={self.source_hidden}, target_hidden={self.target_hidden}, "
                f"heads={self.heads}, max_residual={self.max_residual}")

    def forward(self, latent: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 3 or background.ndim != 3:
            raise ValueError("Need latent [N,K,H] and background [N,L,H].")
        if latent.shape[0] != background.shape[0] or latent.shape[-1] != self.source_hidden:
            raise ValueError("Analysis latent geometry differs from bridge contract.")
        if background.shape[-1] != self.target_hidden:
            raise ValueError("Forecast hidden width differs from bridge contract.")
        if not torch.isfinite(latent).all() or not torch.isfinite(background).all():
            raise ValueError("Coupled analysis state must be finite.")
        source = self.source_norm(self.source_projection(latent))
        query = self.query_norm(background)
        update, _ = self.attention(query, source, source, need_weights=False)
        gate = torch.sigmoid(self.gate(torch.cat((query, update), -1)))
        correction = self.delta(update)
        result = background + self.max_residual * gate * correction
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite coupled analysis state.")
        return result


class CoupledAnalysisForecastModel(nn.Module):
    """Use Multimodal/Adaptive for analysis and Joint/Hydrostatic for forecast.

    The forecast model's observation-ingest path is deliberately bypassed.  This
    prevents the same station/profile observation from being assimilated once in
    Multimodal and then again in Joint.  Only deterministic pressure/climate/
    terrain background features are retained before the learned bridge is added.
    """

    def __init__(self, analysis_model: nn.Module, forecast_model: nn.Module, *,
                 bridge_heads: int = 4, bridge_max_residual: float = 0.25):
        super().__init__()
        self.analysis_model = analysis_model
        self.forecast_model = forecast_model
        source_hidden = getattr(analysis_model, "hidden", None)
        target_hidden = getattr(forecast_model, "hidden", None)
        if type(source_hidden) is not int or type(target_hidden) is not int:
            raise ValueError("Both branches must expose integer hidden widths.")
        analysis_cells = int(getattr(analysis_model, "xyz").shape[0])
        forecast_cells = int(forecast_model.grid.n_cells)
        if analysis_cells != forecast_cells:
            raise ValueError("Analysis and forecast branches must use the same global grid.")
        analysis_grid = getattr(analysis_model, "grid_fingerprint", None)
        forecast_grid = getattr(forecast_model.grid, "fingerprint", None)
        if analysis_grid is not None and forecast_grid is not None and analysis_grid != forecast_grid:
            raise ValueError("Analysis and forecast grid fingerprints differ.")
        self.grid_fingerprint = forecast_grid
        self.hidden = target_hidden
        self.bridge = LatentToPressureBridge(source_hidden, target_hidden,
                                             heads=bridge_heads,
                                             max_residual=bridge_max_residual)

    def _forecast_buffers(self):
        buffers = dict(self.forecast_model.named_buffers())
        return {name: buffers[name] for name in FORECAST_INPUT_BUFFERS if name in buffers}

    def _forecast_identity(self):
        model = self.forecast_model
        norms = getattr(model, "normalization", None)
        if not isinstance(getattr(norms, "payload", None), dict):
            raise ValueError("Coupled checkpoint requires a forecast normalization payload.")
        climate = getattr(model, "climatology", None)
        climate_fingerprint = getattr(climate, "fingerprint", None)
        if climate is not None and not _is_sha256(climate_fingerprint):
            raise ValueError("Coupled checkpoint requires a forecast climatology fingerprint.")
        station_provenance = getattr(model, "station_climatology_provenance", None)
        return {
            "model": f"{type(model).__module__}.{type(model).__qualname__}",
            "normalization_sha256": digest(norms.payload),
            "humidity_transform": norms.humidity_transform,
            "humidity_scale": getattr(norms, "q_scale", None),
            "climatology_fingerprint": climate_fingerprint,
            "station_provenance_sha256": digest(station_provenance) if station_provenance is not None else None,
            "static_fingerprint": getattr(model, "static_fingerprint", None),
            "fixed_inputs": {name: _buffer_digest(value) for name, value in self._forecast_buffers().items()},
        }

    def get_extra_state(self):
        analysis_identity = (self.analysis_model.get_extra_state()
                             if hasattr(self.analysis_model, "get_extra_state") else None)
        return {
            "architecture": ARCHITECTURE,
            "checkpoint_schema": CHECKPOINT_SCHEMA,
            "grid": self.grid_fingerprint,
            "analysis": analysis_identity,
            "forecast": self._forecast_identity(),
            "bridge": {
                "source_hidden": self.bridge.source_hidden,
                "target_hidden": self.bridge.target_hidden,
                "heads": self.bridge.heads,
                "max_residual": self.bridge.max_residual,
            },
        }

    def set_extra_state(self, state):
        if not isinstance(state, dict) or state.get("checkpoint_schema") != CHECKPOINT_SCHEMA:
            raise ValueError("Legacy coupled checkpoint lacks the required forecast input identity.")
        if state != self.get_extra_state():
            raise ValueError("Coupled checkpoint identity differs from the live model.")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # This preflight covers nested module loads and accepts the same
        # PyTorch versions as the rest of the model, including torch 2.2.
        from .profile_verification import _exact_tensor_equal

        self.set_extra_state(state_dict.get(prefix + "_extra_state"))
        for branch in ("analysis_model", "forecast_model"):
            for name, expected in getattr(self, branch).named_buffers():
                key = f"{branch}.{name}"
                restored = state_dict.get(prefix + key)
                if (not isinstance(restored, torch.Tensor)
                        or not _exact_tensor_equal(restored.to(expected.device), expected)):
                    raise ValueError(f"Coupled checkpoint fixed input differs: {key}.")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _pressure_features(self):
        model = self.forecast_model
        return model.pressure_encoder(model.log_pressure) + model.levels

    def _forecast_background(self, issue_time):
        """Build deterministic forecast background without ingesting observations."""
        model = self.forecast_model
        issue = utc(issue_time)
        pressure = self._pressure_features()
        state = model.geometry(model.xyz)[:, None] + pressure[None]
        if hasattr(model, "climatology"):
            state = state + model.climate_encoder(model._climate_features(issue))
        if hasattr(model, "terrain_encoder"):
            terrain = torch.stack((model.terrain_elevation_m / 10000.0,
                                   model.terrain_land_fraction,
                                   model.terrain_slope), -1)
            state = state + model.terrain_encoder(terrain)[:, None, :]
        return state, pressure, issue

    def analysis_state(self, observations, elevation_m, land_fraction, *, background=None):
        analysed = self.analysis_model.analysis_state(
            observations, elevation_m, land_fraction, background
        )
        base, _, issue = self._forecast_background(analysed.valid_time)
        hidden = self.bridge(analysed.latent, base)
        return CoupledAnalysisState(hidden, issue, analysed.evidence, analysed.schema)

    @staticmethod
    def _forecast_leads(horizon_hours: int) -> range:
        if type(horizon_hours) is not int or not 0 <= horizon_hours <= 72 or horizon_hours % 3:
            raise ValueError("Coupled forecast horizon must be 0..72 hours in 3-hour steps.")
        return range(0, horizon_hours + 1, 3)

    def _forecast_frames(self, analysed: CoupledAnalysisState, horizon_hours: int) -> Iterator[ForecastFrame]:
        leads = self._forecast_leads(horizon_hours)
        model = self.forecast_model
        state = analysed.hidden
        expected = (model.grid.n_cells, 37, model.hidden)
        if state.shape != expected or not torch.isfinite(state).all():
            raise ValueError("Coupled hydrostatic state has invalid shape or values.")
        pressure = self._pressure_features()
        issue = utc(analysed.valid_time)
        yield model._decode(state, issue, 0)
        for lead in leads[1:]:
            state = model._advance_state(state, pressure, issue, lead)
            yield model._decode(state, issue, lead)

    def forecast_from_analysis(self, analysed: CoupledAnalysisState, *, horizon_hours: int = 72):
        """Return differentiable model frames before product masking."""
        return list(self._forecast_frames(analysed, horizon_hours))

    @torch.inference_mode()
    def issue_forecast_from_analysis(
        self, analysed: CoupledAnalysisState, *, horizon_hours: int = 72,
        surface_pressure: SurfacePressureBoundary | None = None,
    ) -> Iterator[tuple[ForecastFrame, dict]]:
        """Stream CPU products on independent pressure support.

        Unsupported cells cannot issue pressure-level fields. The station
        readout, training targets and hidden-state rollout are independent of
        this mask. Each diagnostic describes the current lead.
        """
        leads = self._forecast_leads(horizon_hours)
        model = self.forecast_model
        terrain_fingerprint = getattr(model, "static_fingerprint", None)
        elevation = getattr(model, "terrain_elevation_m", None)
        if elevation is None or not _is_sha256(terrain_fingerprint):
            raise ValueError("Coupled issuance requires verified forecast terrain.")
        elevation = elevation.detach().cpu().numpy()
        shape = (len(leads), model.grid.n_cells)
        levels_pa = np.asarray(PRESSURE_HPA) * 100
        if surface_pressure is None:
            bounds_pa, support = np.broadcast_to(0, shape), np.broadcast_to(False, shape)
            artifact_sha256 = snapshot_sha256 = None
        else:
            bounds_pa, support, snapshot_sha256 = surface_pressure.snapshot(
                utc(analysed.valid_time), self.grid_fingerprint, terrain_fingerprint, shape,
            )
            artifact_sha256 = surface_pressure.artifact_sha256
        for index, frame in enumerate(self._forecast_frames(analysed, horizon_hours)):
            pressure_support = support[index, :, None] & (levels_pa <= bounds_pa[index, :, None])
            # Decoder masks can be expanded views with a shared cell stride.
            # Materialize distinct per-cell entries before in-place issuance.
            profile_mask = frame.profile_variable_mask.cpu().contiguous().numpy()
            profiles, mask, diagnostics = apply_forecast_physics(
                frame.profiles.to(device="cpu", dtype=torch.float32).numpy(),
                profile_mask, model.grid, elevation, pressure_support=pressure_support, copy=False,
            )
            frame.profiles = torch.from_numpy(profiles)
            frame.profile_variable_mask = torch.from_numpy(mask)
            frame.profile_mask = frame.profile_variable_mask[..., :5].any(-1)
            frame.surface = frame.surface.cpu()
            frame.surface_mask = frame.surface_mask.cpu()
            if hasattr(frame, "native_physical"):
                frame.native_physical = frame.native_physical.cpu()
                frame.native_normalized = frame.native_normalized.cpu()
                frame.native_variable_mask = frame.native_variable_mask.cpu()
            diagnostics.update(
                static_fingerprint=terrain_fingerprint,
                surface_pressure_artifact_sha256=artifact_sha256,
                surface_pressure_snapshot_sha256=snapshot_sha256,
                surface_pressure_supported_cells=int(support[index].sum()),
                scientific_acceptance=False,
            )
            yield frame, diagnostics

    def forward(self, observations, elevation_m, land_fraction, *, horizon_hours: int = 72,
                background=None):
        analysed = self.analysis_state(observations, elevation_m, land_fraction,
                                       background=background)
        return self.forecast_from_analysis(analysed, horizon_hours=horizon_hours)

    @staticmethod
    def _requires(module, enabled):
        for parameter in module.parameters():
            parameter.requires_grad_(enabled)

    def set_trainable(self, scope: str = "fast"):
        """Select the part updated by an offline or online learning step.

        fast: bridge + hydrostatic tendency/dynamic/output heads.
        slow: fast + multimodal encoders/fusion/analysis processor.
        bridge/forecast/analysis/all are explicit research scopes.
        """
        if scope not in {"fast", "slow", "bridge", "forecast", "analysis", "all"}:
            raise ValueError("Unknown coupled training scope.")
        self._requires(self, False)
        if scope == "all":
            self._requires(self, True)
        elif scope == "bridge":
            self._requires(self.bridge, True)
        elif scope == "forecast":
            self._requires(self.forecast_model, True)
        elif scope == "analysis":
            self._requires(self.analysis_model, True)
        else:
            self._requires(self.bridge, True)
            for name in ("dynamic", "tendency", "head", "surface_head"):
                module = getattr(self.forecast_model, name, None)
                if isinstance(module, nn.Module):
                    self._requires(module, True)
            if scope == "slow":
                for name in ("encoder", "processor", "satellite_bank", "source_fusion"):
                    module = getattr(self.analysis_model, name, None)
                    if isinstance(module, nn.Module):
                        self._requires(module, True)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
