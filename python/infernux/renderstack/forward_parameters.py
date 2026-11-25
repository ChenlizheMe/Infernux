"""Default Forward authoring parameters shared by native render backends."""
from __future__ import annotations

from enum import IntEnum

from infernux.components.fields import serialized_field
from infernux.renderstack._serialized_field_mixin import SerializedFieldCollectorMixin


class MSAASamples(IntEnum):
    """Anti-aliasing sample count."""
    OFF = 1
    X2 = 2
    X4 = 4
    X8 = 8


class AntiAliasing(IntEnum):
    """Forward anti-aliasing mode."""
    NONE = 0
    MSAA = 1
    TAA = 2


class DefaultForwardParameters(SerializedFieldCollectorMixin):
    """Typed parameters; no desktop render callbacks or graph allocation."""
    _reserved_attrs_ = frozenset({"name"})
    _render_stack = None
    name = "Default Forward"

    shadow_resolution: int = serialized_field(
        default=4096,
        range=(256, 8192),
        slider=False,
        tooltip="Shadow map resolution (width & height)",
        header="Shadows",
    )
    shadows_enabled: bool = serialized_field(
        default=True,
        tooltip="Render shadow casters. Disabled automatically when the scene has no shadow-casting lights.",
        header="Shadows",
    )
    anti_aliasing: AntiAliasing = serialized_field(
        default=AntiAliasing.MSAA,
        enum_labels=["None", "MSAA", "TAA"],
        tooltip="Multisample or temporal anti-aliasing",
        header="Anti-Aliasing",
    )
    msaa_samples: MSAASamples = serialized_field(
        default=MSAASamples.X4,
        enum_labels=["X1 (Off)", "X2", "X4", "X8"],
        tooltip="Anti-aliasing sample count (X1 disables multisample anti-aliasing)",
        visible_when=lambda pipeline: pipeline.anti_aliasing == AntiAliasing.MSAA,
    )

    @property
    def _effective_msaa_samples(self) -> int:
        return int(self.msaa_samples) if self.anti_aliasing == AntiAliasing.MSAA else 1

    @property
    def _temporal_aa(self) -> bool:
        return self.anti_aliasing == AntiAliasing.TAA
