import infernux.shader as shader
from infernux.shader.lib.camera import clip_position, raster_eye_depth, world_position


def contact_occlusion(image: shader.Depth2D, position_ws: shader.vec3, normal_ws: shader.vec3,
                      toward_sun: shader.vec3, pixel: shader.vec2) -> float:
    """Deterministic spatial Sun contact shadow: four jittered depth tests along a 0.3 unit ray."""
    camera = shader.camera()
    extent = shader.vec2(shader.dimensions(image, 0))
    noise = shader.frac(52.9829189 * shader.frac(0.06711056 * pixel.x + 0.00583715 * pixel.y))
    ray_origin = clip_position(position_ws, camera)
    ray_step = camera.view_projection_matrix @ shader.vec4(toward_sun * 0.3, 0.0)
    occlusion = 0.0
    for step in range(4):
        if occlusion == 0.0:
            t = (shader.float(step) + noise) / 4.0
            clip = ray_origin + ray_step * t
            if clip.w <= 0.0:
                break
            ndc = clip.xyz / clip.w
            uv = shader.vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)
            if shader.all(uv > shader.vec2(0.0)) and shader.all(uv < shader.vec2(1.0)):
                sample_pixel = shader.ivec2(uv * extent)
                sample_depth = shader.load(image, sample_pixel, 0)
                if sample_depth > 0.0:
                    # Reconstruct the blocker at the texel whose depth was read.
                    sample_uv = (shader.vec2(sample_pixel) + 0.5) / extent
                    ray_z = raster_eye_depth(uv, ndc.z, camera)
                    gap = ray_z - raster_eye_depth(sample_uv, sample_depth, camera)
                    # Thicker gaps are foreground geometry passing in front of the ray, not contacts.
                    if gap > 0.005 + 0.002 * ray_z and gap < 0.03 + 0.006 * ray_z:
                        # Only geometry standing off the receiver's own plane can occlude it; this
                        # keeps a grazing Sun from shadowing the receiver with its own depth.
                        blocker = world_position(sample_uv, sample_depth, camera)
                        if shader.dot(blocker - position_ws, normal_ws) > 0.01 + 0.002 * ray_z:
                            occlusion = shader.smoothstep(1.0, 0.5, t)
    return occlusion
