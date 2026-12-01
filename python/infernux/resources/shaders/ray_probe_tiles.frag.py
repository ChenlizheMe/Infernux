import infernux.shader as shader
from infernux.shader.lib.probe_volume import (probe_cell, probe_direction, probe_generation, probe_grid,
                                              probe_tile_direction)


class RayProbeTiles(shader.fullscreen):
    """Integrate this frame's probe rays into the octahedral irradiance and distance tiles.

    An irradiance texel is the cosine-weighted mean radiance around its direction
    (irradiance / pi). A distance texel keeps the mean and mean square distance of the
    rays near its direction, the moments of the Chebyshev visibility test. Back faces
    add no light and count as close occluders, so light does not pass through
    geometry a probe sits behind.

    """

    shader_id = "infernux/internal/ray_probe_tiles"
    hidden = True
    probe_meta = shader.input("probe_meta", shader.Color2D)
    probe_irradiance = shader.input("probe_irradiance", shader.Color2D)
    probe_depth = shader.input("probe_depth", shader.Color2D)
    probe_rays = shader.input("probe_rays", shader.Color2D)
    cell_size = shader.parameter.float(default=1.0)
    size = shader.parameter.vec4(default=(24.0, 12.0, 24.0, 1.0))

    def main(self, ctx: shader.fragment_input) -> tuple[shader.vec4, shader.vec4]:
        pixel = shader.ivec2(ctx.position.xy)
        old_light = shader.load(self.probe_irradiance, pixel, 0)
        old_depth = shader.load(self.probe_depth, pixel, 0)
        texel = pixel // 8
        index = shader._view_sample_index()
        if texel.y % 4 != shader.int(index % shader.uint(4)):
            return old_light, old_depth

        counts = shader.ivec3(self.size.xyz)
        cell = probe_cell(texel, probe_grid(self.cell_size, self.size), self.size)
        info = shader.load(self.probe_meta, texel, 0)
        current = shader.all(info.xyz == probe_generation(cell, counts)) and info.w != 0.0
        direction = probe_tile_direction(pixel - texel * 8)
        reach = 2.0 * self.cell_size
        rows = shader.int(self.size.z) // 4
        light = shader.vec3(0.0)
        light_weight = 0.0
        moments = shader.vec2(0.0)
        depth_weight = 0.0
        for i in range(8):
            sample = shader.load(self.probe_rays, shader.ivec2(texel.x, i * rows + texel.y // 4), 0)
            cosine = shader.dot(direction, probe_direction(texel, index, i))
            distance = shader.min(shader.abs(sample.w), reach)
            if sample.w < 0.0:
                distance *= 0.2
            else:
                light += shader.max(cosine, 0.0) * sample.rgb
            light_weight += shader.max(cosine, 0.0)
            weight = shader.pow(shader.max(0.0, cosine), 12.0)
            moments += weight * shader.vec2(distance, distance * distance)
            depth_weight += weight
        if not current:
            fresh_light = light / light_weight if light_weight > 1.0e-3 else shader.vec3(0.0)
            fresh_depth = moments / depth_weight if depth_weight > 1.0e-3 else shader.vec2(reach, reach * reach)
            return shader.vec4(fresh_light, 0.0), shader.vec4(fresh_depth, 0.0, 0.0)
        fresh_light = light / light_weight if light_weight > 1.0e-3 else old_light.rgb
        fresh_depth = moments / depth_weight if depth_weight > 1.0e-3 else old_depth.xy
        age = shader.min(shader.abs(info.w) + 1.0, 16.0)
        rate = 1.0 / age
        light_rate = rate * shader.min(light_weight, 1.0)
        depth_rate = rate * shader.min(depth_weight, 1.0)
        return (shader.vec4(shader.mix(old_light.rgb, fresh_light, light_rate), 0.0),
                shader.vec4(shader.mix(old_depth.xy, fresh_depth, depth_rate), 0.0, 0.0))
