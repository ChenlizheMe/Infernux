"""Type stubs for infernux.renderstack.default_deferred_pipeline."""

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING

from infernux.renderstack._indirect_lighting import IndirectLightingParameters
from infernux.renderstack.render_pipeline import RenderPipeline
from infernux.renderstack.ray_tracer import RayTracer

if TYPE_CHECKING:
    from infernux.rendergraph.graph import RenderGraph


class DeferredMSAA(IntEnum):
    """Deferred pipeline only supports OFF."""
    OFF = 1


class DefaultDeferredPipeline(IndirectLightingParameters, RenderPipeline):
    """Standard deferred rendering pipeline.

    Uses GBuffer multi-target rendering to separate geometry and lighting,
    suitable for scenes with many light sources.

    GBuffer layout::

        Slot 0 — Base color and metallic (RGBA16_SFLOAT)
        Slot 1 — Octahedral normal, roughness and ambient occlusion (RGBA16_SFLOAT)
        Slot 2 — Emission and specular strength (RGBA16_SFLOAT)
        Slot 3 — Surface ID and packed model parameters (RG32_UINT)
        Depth  — Scene depth (D32_SFLOAT)

    Injection points:

    =============================  ==================================
    Injection Point                 Timing
    =============================  ==================================
    ``after_gbuffer``              After GBuffer, before lighting
    ``after_opaque``               After deferred lighting, before skybox
    ``after_sky``                  After skybox, before transparent
    ``after_transparent``          After transparent objects
    =============================  ==================================

    Attributes:
        shadow_resolution: Shadow map resolution (default 4096).
        temporal_aa: Temporal anti-aliasing before post-processing (default on).
        msaa_samples: Always OFF for deferred.
    """

    name: str
    shadow_resolution: int
    temporal_aa: bool
    ray_tracer: RayTracer

    def __init__(self, ray_tracer: RayTracer | None = None) -> None: ...

    def define_topology(self, graph: RenderGraph) -> None: ...
