import infernux.shader as shader
from infernux.shader.lib.ray_sh_filter import sh_guide_normal


def diffuse_shading_normal(depth: shader._UInt2DGather, site: shader.ivec2,
                           camera: shader.CameraContext) -> shader.vec3:
    view_normal = sh_guide_normal(shader.load(depth, site >> 1, 0).y)
    return shader.normalize((shader.transpose(camera.view_matrix) @ shader.vec4(view_normal, 0.0)).xyz)


def diffuse_guide(site: shader.ivec2, divisor: int, old_red: shader.Color2D,
                  old_green: shader.Color2D, old_blue: shader.Color2D) -> shader.vec4:
    # Steer part of the rays toward the dominant direction in the previous SH signal.
    extent = shader.ivec2(shader.dimensions(old_red, 0))
    at = shader.min(site // divisor, extent - 1)
    light = (0.2126 * shader.load(old_red, at, 0) + 0.7152 * shader.load(old_green, at, 0)
             + 0.0722 * shader.load(old_blue, at, 0))
    strength = shader.length(light.yzw)
    if light.x > 1.0e-6 and strength > 0.0:
        # A single direction has |L1| / L0 = 0.4886 / 0.2821.
        directional = shader.saturate(strength / (1.7320508 * light.x))
        exponent = 2.0 + 30.0 * directional * directional
        return shader.vec4(light.yzw / strength * exponent, 0.5 * shader.saturate(2.0 * directional))
    return shader.vec4(0.0)
