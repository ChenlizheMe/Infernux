"""Shared helpers for built-in RenderStack pipelines.

This module centralises the boilerplate and default conventions used by the
built-in forward/deferred pipelines so queue ranges, resource aliases, and
standard pass assembly stay in one place.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from infernux.lib import EngineConfig
    from infernux.rendergraph.graph import BufferHandle, RenderGraph, RenderPassBuilder, TextureHandle


COLOR_TEXTURE = "color"
DEPTH_TEXTURE = "depth"
SHADOW_MAP_TEXTURE = "shadow_map"
# Lit view passes sample it through the per-view lighting bindings.
SUN_SHADOW_MASK_TEXTURE = "sun_shadow_mask"
LIGHT_LIST_BUFFER = "light_list"
SURFACE_RECORDS_BUFFER = "surface_records"
MOTION_TEXTURE = "motion"
MOTION_MSAA_TEXTURE = "_motion_msaa"
NORMAL_TEXTURE = "normal"
NORMAL_MSAA_TEXTURE = "_normal_msaa"
BEFORE_POST_PROCESS_POINT = "before_post_process"
AFTER_POST_PROCESS_POINT = "after_post_process"

_GBUFFER_ATTACHMENTS = (
    ("base_color", "gbuffer_albedo", "albedo_tex"),
    ("surface_frame", "gbuffer_normal", "normal_tex"),
    ("emission", "gbuffer_emission", "emission_tex"),
    ("surface", "gbuffer_surface", "surface_tex"),
)

POST_PROCESS_RESOURCES = {COLOR_TEXTURE, DEPTH_TEXTURE, MOTION_TEXTURE, NORMAL_TEXTURE}


def bind_ray_world(render_pass, world):
    for key in ("world_ray_geometry", "world_ray_meshes", "ray_lit_materials"):
        render_pass.set_buffer(key, world[key])
    for key in ("ray_color_pages", "ray_data_pages"):
        render_pass.set_texture(key, world[key])

FORWARD_CLEAR_COLOR = (0.1, 0.1, 0.1, 1.0)
DEFERRED_GBUFFER_CLEAR_COLOR = (0.0, 0.0, 0.0, 0.0)
DEFERRED_LIGHTING_CLEAR_COLOR = (0.0, 0.0, 0.0, 1.0)


def _config() -> EngineConfig:
    from infernux.lib import EngineConfig

    return EngineConfig.get()


def opaque_queue_range() -> tuple[int, int]:
    config = _config()
    return (config.opaque_queue_min, config.opaque_queue_max)


def transparent_queue_range() -> tuple[int, int]:
    config = _config()
    return (config.transparent_queue_min, config.transparent_queue_max)


def result_resources(result) -> set[str]:
    """Return the named buffers exposed by one explicit pass result."""
    return set(result.snapshot) if result is not None else set()


def _result_texture_name(source: str, semantic: str, suffix: str = "") -> str:
    safe_source = str(source or "geometry").strip().replace(" ", "_")
    tail = f"_{suffix}" if suffix else ""
    return f"_result/{safe_source}/{semantic}{tail}"


def shadow_caster_queue_range() -> tuple[int, int]:
    config = _config()
    return (config.shadow_caster_queue_min, config.shadow_caster_queue_max)


def create_main_scene_targets(
    graph: "RenderGraph",
    *,
    shadow_resolution: int,
    msaa_samples: int = 1,
) -> None:
    from infernux.rendergraph.graph import Format

    shadow_resolution = int(shadow_resolution)
    if shadow_resolution <= 0:
        raise ValueError(
            f"shadow resolution must be positive, got {shadow_resolution}"
        )

    graph.create_texture(COLOR_TEXTURE, camera_target=True)
    graph.create_texture(DEPTH_TEXTURE, format=Format.D32_SFLOAT, camera_target=True)
    graph.create_texture(
        SHADOW_MAP_TEXTURE,
        format=Format.D32_SFLOAT,
        size=(shadow_resolution, shadow_resolution),
    )


def create_deferred_gbuffer(graph: RenderGraph) -> dict[str, TextureHandle | BufferHandle]:
    from infernux.lib import _Infernux

    attachments = {
        semantic: graph.create_texture(name, format=format, samples=1)
        for (semantic, name, _), format in zip(_GBUFFER_ATTACHMENTS, _Infernux._gbuffer_formats(), strict=True)
    }
    return {**attachments, SURFACE_RECORDS_BUFFER: graph._create_world_surface_records()}


def write_deferred_gbuffer(render_pass: RenderPassBuilder, buffers: Mapping[str, TextureHandle | BufferHandle]) -> None:
    for slot, (semantic, _, _) in enumerate(_GBUFFER_ATTACHMENTS):
        render_pass.write_color(buffers[semantic], slot=slot)


def bind_deferred_material(
    render_pass: RenderPassBuilder, buffers: Mapping[str, TextureHandle | BufferHandle],
) -> None:
    render_pass.set_textures({port: buffers[semantic] for semantic, _, port in _GBUFFER_ATTACHMENTS})
    render_pass.set_buffer(SURFACE_RECORDS_BUFFER, buffers[SURFACE_RECORDS_BUFFER])


def bind_deferred_surface(
    render_pass: RenderPassBuilder, buffers: Mapping[str, TextureHandle | BufferHandle],
) -> None:
    bind_deferred_material(render_pass, buffers)
    render_pass.set_texture("depth_tex", buffers[DEPTH_TEXTURE])


def deferred_surface_inputs(surface):
    """Request each material input from the author's geometry stage before its consumer."""
    return {key: surface.sample(key) for key in (
        *(semantic for semantic, _, _ in _GBUFFER_ATTACHMENTS), DEPTH_TEXTURE, SURFACE_RECORDS_BUFFER,
    )}


def draw_deferred_geometry(render_pass, depth, queue_range, sort_mode, material_pass):
    render_pass.write_depth(depth)
    render_pass.set_clear(color=DEFERRED_GBUFFER_CLEAR_COLOR, depth=0.0)
    render_pass.draw_renderers(
        queue_range=queue_range,
        sort_mode=sort_mode,
        material_pass=material_pass,
        material_filter="deferred_compatible",
    )


def draw_deferred_lighting(
    render_pass: RenderPassBuilder, buffers: Mapping[str, TextureHandle | BufferHandle],
    *, visibility: TextureHandle | None = None, strength: float = 0.0, contrast: float = 1.0,
    min_visibility: float = 0.4, contact_offset: float = 0.1,
) -> None:
    bind_deferred_surface(render_pass, buffers)
    render_pass.set_texture("ambient_visibility", visibility or buffers["base_color"])
    if visibility is not None:
        render_pass.set_param("ssao_strength", strength)
        render_pass.set_param("ssao_contrast", contrast)
        render_pass.set_param("ssao_min_visibility", min_visibility)
        render_pass.set_param("ssao_contact_offset", contact_offset)
    render_pass.fullscreen_quad("infernux/internal/deferred_lighting")


def add_shadow_caster_pass(
    graph: "RenderGraph",
    *,
    name: str = "ShadowCasterPass",
    queue_range: tuple[int, int] | None = None,
    light_index: int = 0,
) -> None:
    with graph.add_pass(name) as p:
        p.write_depth(SHADOW_MAP_TEXTURE)
        p.set_clear(depth=0.0)
        p.draw_shadow_casters(
            queue_range=queue_range or shadow_caster_queue_range(),
            light_index=light_index,
        )


def add_forward_opaque_pass(
    graph: "RenderGraph",
    *,
    name: str = "OpaquePass",
    clear_color: tuple[float, float, float, float] = FORWARD_CLEAR_COLOR,
    queue_range: tuple[int, int] | None = None,
    material_pass: str = "forward",
    reads: tuple = (),
) -> None:
    with graph.add_pass(name) as p:
        for texture in reads:
            p.read(texture)
        p.write_color(COLOR_TEXTURE)
        p.write_depth(DEPTH_TEXTURE)
        p.set_clear(color=clear_color, depth=0.0)
        p.draw_renderers(
            queue_range=queue_range or opaque_queue_range(),
            sort_mode="front_to_back",
            material_pass=material_pass,
        )


def add_skybox_pass(
    graph: "RenderGraph",
    *,
    name: str = "SkyboxPass",
) -> None:
    with graph.add_pass(name) as p:
        p.read(DEPTH_TEXTURE)
        p.write_color(COLOR_TEXTURE)
        p.draw_skybox()


def add_transparent_pass(
    graph: "RenderGraph",
    *,
    name: str = "TransparentPass",
    queue_range: tuple[int, int] | None = None,
    material_pass: str = "forward",
    reads: tuple = (),
) -> None:
    # Screen rays intersect opaque depth. Keep the corresponding opaque color.
    graph._record_scene_radiance(graph.get_texture(COLOR_TEXTURE))
    with graph.add_pass(name) as p:
        p.read(DEPTH_TEXTURE)
        for texture in reads:
            p.read(texture)
        p.write_color(COLOR_TEXTURE)
        p.draw_renderers(
            queue_range=queue_range or transparent_queue_range(),
            sort_mode="back_to_front",
            material_pass=material_pass,
        )


def add_motion_vector_pass(
    graph: "RenderGraph",
    *,
    source: str,
    depth,
    queue_range: tuple[int, int],
    clear: bool = False,
    sort_mode: str = "front_to_back",
    msaa_samples: int = 1,
) -> object | None:
    """Rasterize motion only when this graph revision demands it."""
    from infernux.rendergraph.graph import Format

    target = graph.create_texture(
        _result_texture_name(source, MOTION_TEXTURE),
        format=Format.RG16_SFLOAT,
        samples=1,
    )
    multisampled = int(msaa_samples) > 1
    draw_target = target
    if multisampled:
        draw_target = graph.create_texture(
            _result_texture_name(source, MOTION_TEXTURE, "msaa"),
            format=Format.RG16_SFLOAT,
            samples=int(msaa_samples),
        )
    with graph.add_pass(f"{source}/Motion") as render_pass:
        render_pass.read(depth)
        render_pass.write_color(draw_target)
        if clear:
            render_pass.set_clear(color=(0.0, 0.0, 0.0, 0.0))
        render_pass.draw_renderers(
            queue_range=queue_range,
            sort_mode=sort_mode,
            material_pass="motion",
        )
    if multisampled:
        # Depth resolves to the closest covered sample. Motion must come from
        # that same surface, even when only one sample in the pixel covers it.
        with graph.add_pass(f"{source}/ResolveMotion") as render_pass:
            render_pass.set_textures({"depth_tex": depth, "motion_tex": draw_target})
            render_pass.write_color(target)
            render_pass.fullscreen_quad("infernux/internal/resolve_motion_msaa")
    return target


def add_normal_buffer_pass(
    graph: "RenderGraph",
    *,
    source: str,
    depth,
    queue_range: tuple[int, int] | None = None,
    msaa_samples: int = 1,
    material_filter: str = "all",
    initial_normal=None,
) -> object | None:
    """Write covered opaque normals against this View's read-only depth."""
    from infernux.rendergraph.graph import Format

    target = graph.create_texture(
        _result_texture_name(source, NORMAL_TEXTURE),
        format=Format.RGBA16_SFLOAT,
        samples=1,
    )
    multisampled = int(msaa_samples) > 1
    if initial_normal is not None and multisampled:
        raise ValueError("normal coverage overlay requires a single-sample target")
    draw_target = target
    if multisampled:
        draw_target = graph.create_texture(
            _result_texture_name(source, NORMAL_TEXTURE, "msaa"),
            format=Format.RGBA16_SFLOAT,
            samples=int(msaa_samples),
        )
    if initial_normal is not None:
        with graph.add_copy_pass(f"{source}/NormalBase") as copy_pass:
            copy_pass.copy_texture(initial_normal, target)
    with graph.add_pass(f"{source}/Normal") as render_pass:
        render_pass.read(depth)
        render_pass.write_color(draw_target)
        if multisampled:
            render_pass.write_resolve(target)
        if initial_normal is None:
            render_pass.set_clear(color=(0.5, 0.5, 1.0, 0.0))
        render_pass.draw_renderers(
            queue_range=queue_range or opaque_queue_range(),
            sort_mode="front_to_back",
            material_pass="normal",
            material_filter=material_filter,
        )
    return target


def add_base_color_buffer_pass(
    graph: "RenderGraph",
    *,
    source: str,
    depth,
    queue_range: tuple[int, int],
    msaa_samples: int = 1,
) -> object:
    """Rasterize material base color for a forward geometry result."""
    from infernux.rendergraph.graph import Format

    target = graph.create_texture(
        _result_texture_name(source, "base_color"),
        format=Format.RGBA16_SFLOAT,
        samples=1,
    )
    multisampled = int(msaa_samples) > 1
    draw_target = target
    if multisampled:
        draw_target = graph.create_texture(
            _result_texture_name(source, "base_color", "msaa"),
            format=Format.RGBA16_SFLOAT,
            samples=int(msaa_samples),
        )
    with graph.add_pass(f"{source}/BaseColor") as render_pass:
        render_pass.read(depth)
        render_pass.write_color(draw_target)
        if multisampled:
            render_pass.write_resolve(target)
        render_pass.set_clear(color=(0.0, 0.0, 0.0, 0.0))
        render_pass.draw_renderers(
            queue_range=queue_range,
            sort_mode="front_to_back",
            material_pass="base_color",
        )
    return target


def add_standard_post_process_section(graph: "RenderGraph", result=None, *, temporal_aa: bool = False) -> None:
    """Append the canonical camera-UI, post-process, and screen-UI tail.

    Screen UI is part of the standard camera output contract, not an optional
    RenderStack feature.  Keeping this tail unconditional also guarantees that
    a scene without RenderStack and an empty default RenderStack compile the
    same visible pipeline.

    Temporal AA resolves after Camera UI and before every post-process effect.
    """
    resources = result_resources(result)
    if temporal_aa and result is not None:
        from infernux.renderstack._temporal_aa import add_temporal_aa

        graph.camera_ui_section(resources=resources or {COLOR_TEXTURE})
        add_temporal_aa(graph, result)
    graph.screen_ui_section(resources=resources)


def ensure_standard_post_process_points(graph: "RenderGraph") -> None:
    resources = result_resources(graph.current_pass_result)
    if not graph.has_injection_point(BEFORE_POST_PROCESS_POINT):
        graph.injection_point(BEFORE_POST_PROCESS_POINT, resources=resources)
    if not graph.has_injection_point(AFTER_POST_PROCESS_POINT):
        graph.injection_point(AFTER_POST_PROCESS_POINT, resources=resources)


def ensure_standard_screen_ui_tail(graph: "RenderGraph") -> None:
    """Append the mandatory display-space Screen UI tail when absent.

    A custom pipeline may finish outside the ``pass_result`` context that
    described its terminal buffers. Re-enter the latest published result so
    ``after_screen_ui`` effects inherit the same color/depth/normal/motion
    handles as effects declared explicitly by a built-in pipeline.
    """
    result = graph.current_pass_result or graph.latest_pass_result
    resources = result_resources(result)
    if result is None:
        graph.screen_ui_overlay_section(resources=resources)
        return
    with graph.pass_result(result):
        graph.screen_ui_overlay_section(resources=resources)
