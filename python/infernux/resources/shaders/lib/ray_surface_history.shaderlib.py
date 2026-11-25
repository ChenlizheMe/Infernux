import infernux.shader as shader
from infernux.shader.lib.camera import linear_eye_depth, world_position
from infernux.shader.lib.ray_surface_depth import ray_previous_eye_depth, ray_receiver_depth_bits
from infernux.shader.lib.surface import decode_octahedral_normal


def validate_ray_primary(surface: shader.uint, depth: float, replay_depth: float,
                         replay: shader.uvec4, frame: shader.Color2D, pixel: shader.ivec2) -> shader.uvec4:
    if surface == 0 or replay.x != surface or replay_depth != depth:
        return shader.uvec4(0)
    roughness = shader.load(frame, pixel, 0).z
    # Raster depth determines coverage. The ray uses the original triangle's depth.
    return shader.uvec4(surface, ray_receiver_depth_bits(replay_depth, replay.w), replay.y, shader.as_uint(roughness))


def reproject_ray_surface(pixel: shader.ivec2, extent: shader.ivec2, surface: shader.uvec4,
                          movement: shader.uvec4, previous_primary: shader.UInt2D) -> shader.uvec4:
    if surface.x == 0 or surface.x != movement.x or (movement.w >> 31) == 0:
        return shader.uvec4(0)

    uv = (shader.vec2(pixel) + 0.5) / shader.vec2(extent)
    jitter_delta = shader._view_jitter_delta_uv()
    uv_delta = jitter_delta - shader.unpack_half_2x16(movement.z)
    # Use the same quantized offset for the lookup and coverage mask.
    encoded = shader.ivec2(shader.floor(shader.clamp(uv_delta, -1.0, 1.0) * 32767.0 + 0.5))
    packed_delta = (shader.as_uint(encoded.x) & shader.uint(0xFFFF)) | (shader.as_uint(encoded.y) << 16)
    previous = uv + shader.vec2(encoded) / 32767.0 - jitter_delta
    origin = shader.ivec2(shader.floor(previous * shader.vec2(extent) - 0.5))
    cam = shader.camera()
    depth = shader.as_float(surface.y)
    point = world_position(uv, depth, cam)
    view = (cam.view_matrix @ shader.vec4(point, 1.0)).xyz
    eye = ray_previous_eye_depth(movement.w)
    tolerance = 0.025 * linear_eye_depth(depth, cam) / shader.max(1.0e-5, shader.abs(shader.normalize(view).z))
    normal = decode_octahedral_normal(shader.unpack_half_2x16(surface.z))
    mask = shader.uint(0)
    for i in range(4):
        at = origin + shader.ivec2(i & 1, i >> 1)
        if shader.any(at < shader.ivec2(0)) or shader.any(at >= extent):
            continue
        old = shader.load(previous_primary, at, 0)
        if old.x != surface.x or shader.abs(linear_eye_depth(shader.as_float(old.y), cam) - eye) > tolerance:
            continue
        # Two faces at a corner can have the same draw ID and similar depth.
        old_normal = decode_octahedral_normal(shader.unpack_half_2x16(old.z))
        if shader.dot(normal, old_normal) > 0.8:
            mask |= shader.uint(1) << i
    # Carry the previous eye depth in the coverage word. Zero means no footprint.
    coverage = mask | (movement.w & shader.uint(0x7FFF0000)) if mask != 0 else mask
    return shader.uvec4(packed_delta, coverage, shader.uint(0), shader.uint(0))
