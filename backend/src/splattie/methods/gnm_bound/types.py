"""Pydantic schemas and physical region budgets for GNM-triangle-bound 3DGS heads."""

from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum
from pathlib import Path

from pydantic import ConfigDict, Field, TypeAdapter
from pydantic.dataclasses import dataclass

from splattie.methods.bundle_common import (
    HeadAutoBlinkConfig,
    HeadCameraConfig,
    HeadGhostConfig,
    HeadTrackingConfig,
    HeadTransitions,
)

_STRICT_CONFIG = ConfigDict(extra="forbid", populate_by_name=True)


class GNMRegion(IntEnum):
    """Semantic mesh triangle region indices used for per-region physical offset/scale budgets."""

    SKIN = 0
    BROWS = 1
    EYEBALLS = 2
    MOUTH_INTERIOR = 3
    BEARD_JAW = 4
    SCALP_HAIR = 5
    NECK = 6
    EARS = 7


@dataclass(config=ConfigDict(frozen=True), kw_only=True)
class GNMRegionBudgets:
    """Per-region local-frame offset and Gaussian scale limits (meters)."""

    max_normal_offset: tuple[float, float, float, float, float, float, float, float] = (
        0.0012,
        0.0018,
        0.0006,
        0.0010,
        0.0032,
        0.0380,
        0.0028,
        0.0025,
    )
    max_tangent_offset: tuple[float, float, float, float, float, float, float, float] = (
        0.0008,
        0.0010,
        0.0006,
        0.0008,
        0.0015,
        0.0220,
        0.0015,
        0.0012,
    )
    max_scale: tuple[float, float, float, float, float, float, float, float] = (
        0.0019,
        0.0019,
        0.0018,
        0.0020,
        0.0025,
        0.0046,
        0.0032,
        0.0024,
    )
    min_scale: tuple[float, float, float, float, float, float, float, float] = (
        0.0004,
        0.0004,
        0.0004,
        0.0004,
        0.00045,
        0.0005,
        0.0005,
        0.00045,
    )


DEFAULT_REGION_BUDGETS = GNMRegionBudgets()


@dataclass(config=_STRICT_CONFIG, kw_only=True)
class GNMHeadGazeConfig:
    """Head gaze tracking limits serialized into states.json defaults."""

    max_neck_yaw: float = Field(default=0.18, alias="maxNeckYaw")
    max_neck_pitch: float = Field(default=0.10, alias="maxNeckPitch")
    max_eye_yaw: float = Field(default=0.22, alias="maxEyeYaw")
    max_eye_pitch: float = Field(default=0.14, alias="maxEyePitch")


@dataclass(config=_STRICT_CONFIG, kw_only=True)
class GNMHeadWidgetDefaults:
    """Widget defaults block for a GNM-bound head."""

    camera: HeadCameraConfig
    auto_blink: HeadAutoBlinkConfig = Field(..., alias="autoBlink")
    gaze: GNMHeadGazeConfig = Field(default_factory=GNMHeadGazeConfig)


@dataclass(config=_STRICT_CONFIG, kw_only=True)
class GNMHeadStateDefinition:
    """One interaction state for a GNM-bound head."""

    ghost: HeadGhostConfig
    expression: Mapping[str, float]
    camera: HeadCameraConfig
    rotation: tuple[float, float, float]
    tracking: HeadTrackingConfig


@dataclass(config=_STRICT_CONFIG, kw_only=True)
class GNMHeadStateSet:
    """Idle/hover/click states for a GNM-bound head."""

    idle: GNMHeadStateDefinition
    hover: GNMHeadStateDefinition
    click: GNMHeadStateDefinition


@dataclass(config=_STRICT_CONFIG, kw_only=True)
class GNMHeadWidgetConfig:
    """Full states.json payload for a GNM-triangle-bound head."""

    version: int = 1
    defaults: GNMHeadWidgetDefaults
    states: GNMHeadStateSet
    transitions: HeadTransitions

    def jsonable(self) -> Mapping[str, object]:
        """Return the widget states.json shape."""
        payload = TypeAdapter(GNMHeadWidgetConfig).dump_python(self, mode="json", by_alias=True)
        payload["transitions"] = self.transitions.jsonable()
        return payload


@dataclass(config=_STRICT_CONFIG, kw_only=True)
class GNMBoundBundleStats:
    """Verification metrics computed while packing a GNM-bound head bundle."""

    bundle_path: Path
    num_gaussians: int
    head_gaussians: int
    sweater_gaussians: int
    neg_rgb_count: int
    overdrive_rgb_count: int
    face_offset_p50_mm: float
    face_offset_p95_mm: float
    expression_labels: tuple[str, ...]
