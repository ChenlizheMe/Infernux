"""Type stubs for the HDR bloom effect."""

from __future__ import annotations

from typing import ClassVar, TYPE_CHECKING

from infernux.renderstack.fullscreen_effect import FullScreenEffect

if TYPE_CHECKING:
    from infernux.rendergraph.graph import RenderGraph
    from infernux.renderstack.resource_bus import ResourceBus


class BloomEffect(FullScreenEffect):
    """Blend a filtered bright-pass pyramid into scene-linear color."""

    name: ClassVar[str]
    injection_point: ClassVar[str]
    default_order: ClassVar[int]
    menu_path: ClassVar[str]

    threshold: float
    intensity: float
    scatter: float
    clamp: float
    tint: list[float]
    max_iterations: int

    def get_shader_list(self) -> list[str]: ...
    def setup_passes(self, graph: RenderGraph, bus: ResourceBus) -> None: ...
