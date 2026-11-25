import infernux.shader as shader


def apply_indirect(base: shader.vec4, delta: shader.vec4, scene_depth: float,
                   surface_depth: float, depth_variation: float) -> shader.vec4:
    precision = shader.max(surface_depth, 0.001) * 0.00001
    if delta.a > 0.0 and scene_depth > 0.0 and shader.abs(scene_depth - surface_depth) <= precision + depth_variation:
        return shader.vec4(shader.max(base.rgb + delta.rgb, shader.vec3(0.0)), base.a)
    return base
