"""Temporal anti-aliasing backed by per-view persistent history."""

from __future__ import annotations

from typing import List, TYPE_CHECKING

from infernux.components.fields import serialized_field
from infernux.renderstack._pipeline_common import COLOR_TEXTURE, DEPTH_TEXTURE, MOTION_TEXTURE
from infernux.renderstack.fullscreen_effect import FullScreenEffect

if TYPE_CHECKING:
    from infernux.rendergraph.graph import RenderGraph
    from infernux.renderstack.resource_bus import ResourceBus


class TemporalAAEffect(FullScreenEffect):
    """Reproject, clamp, and accumulate the previous view-local HDR frame.

    Superseded by the built-in pipeline setting (``temporal_aa`` on Default
    Deferred, ``anti_aliasing`` on the Forward pipelines). Existing assets pass
    through in the built-in pipelines and only resolve in custom pipelines.
    """

    name = "Temporal Anti-Aliasing"
    injection_point = "before_post_process"
    default_order = 650
    menu_path = ""

    requires = {COLOR_TEXTURE, DEPTH_TEXTURE, MOTION_TEXTURE}
    modifies = {COLOR_TEXTURE}

    feedback: float = serialized_field(
        default=0.875,
        range=(0.0, 0.98),
        drag_speed=0.005,
        slider=False,
        tooltip="Base contribution from the reprojected history",
    )

    def get_shader_list(self) -> List[str]:
        return ["infernux/post/temporal_aa"]

    def setup_passes(self, graph: "RenderGraph", bus: "ResourceBus") -> None:
        from infernux.rendergraph.graph import Format

        if graph._builtin_anti_aliasing or graph.has_pass("TAA_Resolve"):
            return
        color_in = bus.require_texture(COLOR_TEXTURE)
        depth = bus.require_texture(DEPTH_TEXTURE)
        motion = bus.require_texture(MOTION_TEXTURE)

        graph.set_temporal_jitter()
        history_read, history_write = graph._unwritten_scene_radiance_history() or graph.create_temporal_history(
            "_taa_history",
            format=Format.RGBA16_SFLOAT,
        )
        guide_read, guide_write = graph.create_temporal_history("_taa_surface_guide", format=Format.RG16_SFLOAT)
        with graph.add_pass("TAA_Resolve") as render_pass:
            render_pass.set_textures(
                {
                    "source_tex": color_in,
                    "history_tex": history_read,
                    "guide_tex": guide_read,
                    "depth_tex": depth,
                    "motion_tex": motion,
                }
            )
            render_pass.write_color(history_write)
            render_pass.write_color(guide_write, slot=1)
            render_pass.set_param("feedback", self.feedback)
            render_pass.fullscreen_quad("infernux/post/temporal_aa")

        bus.set(COLOR_TEXTURE, history_write)
