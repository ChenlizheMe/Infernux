"""Temporal anti-aliasing as a built-in pipeline stage."""

from __future__ import annotations

from infernux.renderstack._pipeline_common import COLOR_TEXTURE, DEPTH_TEXTURE, MOTION_TEXTURE
from infernux.renderstack._platform_quality import mobile_profile_active

TAA_FEEDBACK = 0.875


def add_temporal_aa(graph, result, *, feedback: float = TAA_FEEDBACK) -> None:
    """Resolve the jittered HDR color against its history, in place.

    With global illumination the resolved history is the scene radiance that
    the next frame's screen rays reuse.
    """
    from infernux.rendergraph.graph import Format

    graph.set_temporal_jitter()
    history_read, history_write = graph._unwritten_scene_radiance_history() or graph.create_temporal_history(
        "_taa_history", format=Format.RGBA16_SFLOAT)
    guide_read, guide_write = graph.create_temporal_history("_taa_surface_guide", format=Format.RG16_SFLOAT)
    color = graph.get_texture(COLOR_TEXTURE)
    with graph.add_pass("TAA_Resolve") as render_pass:
        render_pass.set_textures({
            "source_tex": color,
            "history_tex": history_read,
            "guide_tex": guide_read,
            "depth_tex": result.sample(DEPTH_TEXTURE),
            "motion_tex": result.sample(MOTION_TEXTURE),
        })
        render_pass.write_color(history_write)
        render_pass.write_color(guide_write, slot=1)
        render_pass.set_param("feedback", float(feedback))
        if mobile_profile_active():
            render_pass.set_param("mobile_fast", True)
        render_pass.fullscreen_quad("infernux/post/temporal_aa")
    with graph.add_pass("TAA_Commit") as render_pass:
        render_pass.set_texture("source_tex", history_write)
        render_pass.write_color(color)
        render_pass.fullscreen_quad("infernux/internal/fullscreen_copy")
