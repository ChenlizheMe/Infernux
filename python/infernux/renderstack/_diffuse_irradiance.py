"""Directional irradiance observations and geometry-guided reconstruction."""

from functools import partial

from infernux.rendergraph.graph import Format, GraphTextureRole
from infernux.renderstack._pipeline_common import bind_ray_world
from infernux.renderstack._platform_quality import (
    effective_ray_trace_divisor,
    effective_sh_divisor,
    mobile_profile_active,
)
from infernux.renderstack._probe_volume import update_probe_volume
from infernux.renderstack.ray_tracer import RayTracingQuality, RayTracingSignal
from infernux.resources import _SH_BLUE_NOISE_GUID


# The recurrent SH filters and the geometry guide use the same texel grid.
_HALF_RESOLUTION = 2
# Each trace site emits one direction.
_TRACE_DIVISORS = {
    RayTracingQuality.LIGHTWEIGHT: 8,
    RayTracingQuality.STANDARD: 6,
    RayTracingQuality.HIGH: 4,
}


_CHANNELS = ("red", "green", "blue")


def _sh_textures(graph, name, divisor):
    return tuple(graph.create_texture(f"{name}/{channel}", format=Format.RGBA16_SFLOAT,
                                      size_divisor=divisor, samples=1) for channel in _CHANNELS)


def _sh_inputs(textures):
    return dict(zip(("red_sh", "green_sh", "blue_sh"), textures))


def _write_slots(render_pass, textures):
    for slot, texture in enumerate(textures):
        render_pass.write_color(texture, slot=slot)


def _read_observations(ctx, guides, observations, *, full_resolution=False):
    stage = "resolved" if full_resolution else "raw"
    output = ctx.graph.create_texture(f"{ctx.name}/diffuse/{stage}", format=Format.RGBA32_SFLOAT,
                                      size_divisor=0 if full_resolution else observations.size_divisor, samples=1)
    with ctx.graph.add_pass(f"Ray Diffuse {stage.title()} Irradiance") as p:
        p.set_textures({"observations": observations, "primary": guides.primary,
                        "frame": guides.surface.sample("surface_frame")})
        p.set_param("full_resolution", full_resolution)
        p.set_param("temporal", ctx.reconstruct)
        p.set_param("trace_divisor", observations.size_divisor)
        p.write_color(output)
        p.fullscreen_quad("infernux/internal/ray_diffuse_raw_irradiance")
    return output


def _resolve(ctx, guides, coefficients, state, divisor, reprojection):
    graph = ctx.graph
    geometry = ctx.geometry or guides.surface
    previous, output = ctx.view.history("diffuse/resolved", format=Format.RGBA16_SFLOAT, respond_to_lighting=True)
    with graph.add_pass("Ray Diffuse Resolved Irradiance") as p:
        p.set_textures({**_sh_inputs(coefficients), "primary": guides.primary, "state": state,
                        "frame": guides.surface.sample("surface_frame"), "reprojection": reprojection,
                        "previous_primary": geometry.sample("ray_previous_primary_surface"),
                        "previous_resolved": previous})
        p.set_param("divisor", divisor)
        if mobile_profile_active():
            p.set_param("mobile_fast", True)
        p.write_color(output)
        p.fullscreen_quad("infernux/internal/ray_diffuse_resolve")
    return output


class DiffuseObservation(RayTracingSignal):
    def __init__(self, ctx, guides, packet, reprojection, visibility, half_geometry):
        super().__init__(partial(_read_observations, ctx, guides, packet))
        self.witness = packet
        self.reprojection = reprojection
        self.visibility = visibility
        self.half_geometry = half_geometry


def trace_grid(quality):
    return effective_ray_trace_divisor(_TRACE_DIVISORS[quality], getattr(quality, "name", ""))


def _add_diffuse_guide(graph, name, depth, frame, emission, *, temporal=True):
    output = graph.create_texture(name, format=Format.RG32_UINT, size_divisor=_HALF_RESOLUTION, samples=1)
    with graph.add_pass("Ray Diffuse Half Geometry") as p:
        p.set_textures({"depth": depth, "frame": frame, "emission": emission})
        p.set_param("temporal", temporal)
        p.write_color(output)
        p.fullscreen_quad("infernux/internal/ray_diffuse_guide")
    return output


def provide_diffuse_guide(context):
    return _add_diffuse_guide(context.graph, f"_result/{context.source}/ray_diffuse_guide",
                              context.sample("depth"), context.sample("surface_frame"), context.sample("emission"))


def provide_surface_reprojection(context):
    graph = context.graph
    output = graph.create_texture(f"_result/{context.source}/ray_surface_reprojection",
                                  format=Format.RG32_UINT, samples=1)
    with graph.add_pass("Ray Diffuse Surface Reprojection") as p:
        p.set_textures({"primary": context.sample("ray_primary_surface"),
                        "previous_primary": context.sample("ray_previous_primary_surface"),
                        "motion": context.sample("ray_surface_motion")})
        p.write_color(output)
        p.fullscreen_quad("infernux/internal/ray_diffuse_reprojection")
    return output


def provide_ambient_visibility(context, radius=0.5):
    graph = context.graph
    stem = f"_result/{context.source}/gtao"
    guide = context.sample("ray_diffuse_guide")
    reprojection = context.has("ray_surface_reprojection")
    if reprojection:
        motion = context.sample("ray_surface_reprojection")
    else:
        motion = graph.get_pass_result(context.source).sample("motion")
    half = graph.create_texture(f"{stem}/half", format=Format.R16_SFLOAT, size_divisor=2, samples=1)
    full = graph.create_texture(f"{stem}/full", format=Format.R16_SFLOAT, samples=1)
    previous, current = graph.create_temporal_history(f"{stem}/history", format=Format.R8_UNORM)
    with graph.add_pass(f"{context.source}/GTAO") as p:
        p.set_texture("guide", guide)
        p.set_param("radius", float(radius))
        p.write_color(half)
        p.fullscreen_quad("infernux/internal/gtao")
    with graph.add_pass(f"{context.source}/GTAO Upsample") as p:
        p.set_textures({"visibility": half, "guide": guide, "depth": context.sample("depth"),
                        "frame": context.sample("surface_frame")})
        p.write_color(full)
        p.fullscreen_quad("infernux/internal/gtao_upsample")
    with graph.add_pass(f"{context.source}/GTAO Temporal") as p:
        p.set_textures({"visibility": full, "history": previous, "reprojection": motion if reprojection else guide,
                        "motion": full if reprojection else motion})
        p.set_param("use_reprojection", reprojection)
        p.write_color(current)
        p.fullscreen_quad("infernux/internal/gtao_temporal")
    return current


def trace_diffuse(ctx, guides, divisor):
    graph = ctx.graph
    stem = f"{ctx.name}/diffuse"
    previous_radiance, _ = graph._scene_radiance_history()
    geometry = ctx.geometry or guides.surface
    if ctx.reconstruct:
        screen_depth = geometry.sample("ray_diffuse_guide")
        reprojection = geometry.sample("ray_surface_reprojection")
        visibility = ctx.ambient_visibility
    else:
        reprojection = guides.primary
        screen_depth = _add_diffuse_guide(graph, f"{stem}/guide", guides.surface.sample("depth"),
                                          guides.surface.sample("surface_frame"), guides.surface.sample("emission"),
                                          temporal=False)
        visibility = None
    packet = graph.create_texture(f"{stem}/observation", format=Format.RGBA32_UINT,
                                  size_divisor=divisor, samples=1)
    records = guides.surface.sample("surface_records")
    probes = update_probe_volume(ctx, records)
    history = None
    sh_divisor = effective_sh_divisor(getattr(ctx.quality, "name", ""))
    if ctx.reconstruct:
        history = _sh_history(ctx, sh_divisor)
        previous_sh = history[0]
    else:
        # Without a coefficient history the rays stay unguided; any texture fills the slots.
        previous_sh = (guides.surface.sample("surface_frame"),) * 3
    # Each stage uses two RGBA32_UINT attachments. A completed observation
    # passes through; unresolved rays carry their exact direction and payload.
    prepared = {part: graph.create_texture(f"{stem}/{part}", format=Format.RGBA32_UINT,
                                           size_divisor=divisor, samples=1)
                for part in ("prepared_ray", "prepared_payload")}
    candidates = {part: graph.create_texture(f"{stem}/{part}", format=Format.RGBA32_UINT,
                                             size_divisor=divisor, samples=1)
                  for part in ("candidate_ray", "candidate_hit")}
    receiver = {"primary": guides.primary, "screen_depth": screen_depth,
                **dict(zip(("old_red", "old_green", "old_blue"), previous_sh))}
    sample_params = {"divisor": divisor or 1, "temporal": ctx.reconstruct, "guided": ctx.reconstruct}
    if ctx.reconstruct:
        sample_params["sh_divisor"] = sh_divisor
    with graph.add_pass("Ray Diffuse Candidates") as p:
        bind_ray_world(p, ctx.world.materials)
        p.set_textures({**receiver, "previous_radiance": previous_radiance, "reprojection": reprojection})
        for name, value in sample_params.items():
            p.set_param(name, value)
        for slot, state in enumerate(prepared.values()):
            p.write_color(state, slot=slot)
        p.fullscreen_quad("infernux/internal/ray_diffuse_candidates")
    with graph.add_pass("Ray Diffuse World Trace") as p:
        bind_ray_world(p, ctx.world.materials)
        p.set_textures(prepared)
        for slot, state in enumerate(candidates.values()):
            p.write_color(state, slot=slot)
        p.fullscreen_quad("infernux/internal/ray_diffuse_world_trace")
    with graph.add_pass("Ray Diffuse Irradiance") as p:
        bind_ray_world(p, ctx.world.materials)
        p.set_textures({**receiver, **candidates})
        p.set_buffer("surface_records", records)
        probes.bind(p)
        for name, value in sample_params.items():
            p.set_param(name, value)
        p.write_color(packet)
        p.fullscreen_quad("infernux/internal/ray_diffuse_observation")
    observation = DiffuseObservation(ctx, guides, packet, reprojection, visibility, screen_depth)
    observation.probes = probes
    observation.sh_history = history
    observation.sh_divisor = sh_divisor
    return observation


def _sh_history(ctx, divisor):
    """Filtered L1 coefficients and their state: (old SH, new SH, old state, new state)."""
    old, filtered = zip(*(ctx.view.history(f"diffuse/{key}", format=Format.RGBA16_SFLOAT, size_divisor=divisor,
                                           respond_to_lighting=True) for key in _CHANNELS))
    old_state, state = ctx.view.history("diffuse/state", format=Format.RGBA16_SFLOAT, size_divisor=divisor,
                                       respond_to_lighting=True)
    return old, filtered, old_state, state


def reconstruct_diffuse(ctx, guides, observation):
    if not ctx.reconstruct:
        return RayTracingSignal(partial(_read_observations, ctx, guides, observation.witness, full_resolution=True))

    graph = ctx.graph
    divisor = getattr(observation, "sh_divisor", _HALF_RESOLUTION)
    mobile = mobile_profile_active()
    stem = f"{ctx.name}/diffuse"
    old, filtered, old_state, state = observation.sh_history
    fresh = _sh_textures(graph, f"{stem}/gathered", divisor)
    reprojection = _sh_textures(graph, f"{stem}/reprojected", divisor)
    reprojected_state = graph.create_texture(f"{stem}/reprojected/state", format=Format.RGBA16_SFLOAT,
                                             size_divisor=divisor, samples=1)
    old_lag, lag = ctx.view.history("diffuse/lag", format=Format.RGBA16_SFLOAT, size_divisor=divisor,
                                    respond_to_lighting=True)
    old_previous, previous = ctx.view.history("diffuse/previous", format=Format.RGBA16_SFLOAT,
                                              size_divisor=divisor, respond_to_lighting=True)
    filled = _sh_textures(graph, f"{stem}/filled", divisor)
    visibility = observation.visibility or guides.surface.sample("surface_frame")
    noise = graph.create_texture(f"{stem}/blue_noise", format=Format.UNDEFINED, size=(256, 256), samples=1)
    noise.role = GraphTextureRole.ASSET
    noise.asset_guid = _SH_BLUE_NOISE_GUID
    with graph.add_pass("Ray Diffuse SH Gather") as p:
        p.set_textures({"observations": observation.witness, "primary": guides.primary,
                        "guide": observation.half_geometry, "ambient_visibility": visibility, "blue_noise": noise,
                        "old_state": old_state, "reprojection": observation.reprojection})
        p.set_param("use_visibility", observation.visibility is not None)
        p.set_param("trace_divisor", observation.witness.size_divisor)
        if divisor != _HALF_RESOLUTION:
            p.set_param("sh_divisor", divisor)
        if mobile:
            p.set_param("mobile_fast", True)
        _write_slots(p, fresh)
        p.fullscreen_quad("infernux/internal/ray_diffuse_gather")
    with graph.add_pass("Ray Diffuse Reconstruction") as p:
        p.set_textures({**dict(zip(("fresh_red", "fresh_green", "fresh_blue"), fresh)),
                        **dict(zip(("old_red", "old_green", "old_blue"), old)),
                        "old_lag": old_lag, "old_previous": old_previous,
                        "old_state": old_state, "primary": guides.primary,
                        "guide": observation.half_geometry,
                        "reprojection": observation.reprojection})
        if divisor != _HALF_RESOLUTION:
            p.set_param("sh_divisor", divisor)
        observation.probes.bind(p)
        _write_slots(p, (*reprojection, reprojected_state, lag, previous))
        p.fullscreen_quad("infernux/internal/ray_diffuse_history")
    with graph.add_pass("Ray Diffuse Fill Disocclusion") as p:
        p.set_textures({**_sh_inputs(reprojection), "state": reprojected_state, "old_state": old_state,
                        "guide": observation.half_geometry})
        if divisor != _HALF_RESOLUTION:
            p.set_param("sh_divisor", divisor)
        if mobile:
            p.set_param("mobile_fast", True)
        _write_slots(p, (*filled, state))
        p.fullscreen_quad("infernux/internal/ray_diffuse_fill")
    with graph.add_pass("Ray Diffuse Recurrent Blur") as p:
        p.set_textures({**_sh_inputs(filled), "state": state, "primary": guides.primary,
                        "guide": observation.half_geometry, "visibility": visibility})
        p.set_param("use_visibility", observation.visibility is not None)
        if divisor != _HALF_RESOLUTION:
            p.set_param("sh_divisor", divisor)
        if mobile:
            p.set_param("mobile_fast", True)
        _write_slots(p, filtered)
        p.fullscreen_quad("infernux/internal/ray_diffuse_blur")
    graph._scene_radiance_feedback = ("infernux/internal/ray_feedback_radiance", {
        "base_color": guides.surface.sample("base_color"), "frame": guides.surface.sample("surface_frame"),
        "primary": guides.primary, "lag": lag, **_sh_inputs(filtered),
    }, {"divisor": divisor})
    signal = RayTracingSignal(partial(_resolve, ctx, guides, filtered, state, divisor, observation.reprojection))
    signal._mobile_sh_bundle = (filtered, state, guides.primary, divisor)
    return signal
