import infernux.shader as shader
from infernux.shader.lib.probe_volume import probe_cell, probe_direction, probe_generation, probe_grid, probe_ray_address


class RayProbeTrace(shader.fullscreen):
    """Trace one ray of one probe and store its first hit for shading."""

    shader_id = "infernux/internal/ray_probe_trace"
    hidden = True
    probe_meta = shader.input("probe_meta", shader.Color2D)
    probe_shift = shader.input("probe_shift", shader.Color2D)
    cell_size = shader.parameter.float(default=1.0)
    size = shader.parameter.vec4(default=(24.0, 12.0, 24.0, 1.0))

    def main(self, ctx: shader.fragment_input) -> tuple[shader.uvec4, shader.uvec4]:
        pixel = shader.ivec2(ctx.position.xy)
        index = shader._view_sample_index()
        address = probe_ray_address(pixel, self.size, index)
        texel = address.xy
        grid = probe_grid(self.cell_size, self.size)
        cell = probe_cell(texel, grid, self.size)
        info = shader.load(self.probe_meta, texel, 0)
        current = shader.all(info.xyz == probe_generation(cell, shader.ivec3(self.size.xyz)))
        shift = shader.load(self.probe_shift, texel, 0).xyz if current else shader.vec3(0.0)
        probe = (shader.vec3(cell) + 0.5 + shift) * self.cell_size
        direction = probe_direction(texel, index, address.z)
        hit = shader.ray._trace_probe(probe, direction)
        return hit.witness, shader.uvec4(hit.distance_bits, 0, 0, 0)
