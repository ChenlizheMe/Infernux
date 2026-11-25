import infernux.shader as shader
from infernux.shader.lib.probe_volume import probe_cell, probe_direction, probe_grid, probe_ray_address


class RayProbeShade(shader.fullscreen):
    """Resolve probe incident radiance. Negative distance marks a back face."""

    shader_id = "infernux/internal/ray_probe_shade"
    hidden = True
    witness = shader.input("witness", shader.UInt2D)
    hit_distance = shader.input("hit_distance", shader.UInt2D)
    probe_meta = shader.input("probe_meta", shader.Color2D)
    probe_shift = shader.input("probe_shift", shader.Color2D)
    probe_irradiance = shader.input("probe_irradiance", shader.Color2D)
    probe_depth = shader.input("probe_depth", shader.Color2D)
    surface_records = shader.input("surface_records", shader.Buffer[shader.uvec4])
    cell_size = shader.parameter.float(default=1.0)
    size = shader.parameter.vec4(default=(24.0, 12.0, 24.0, 1.0))

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        index = shader._view_sample_index()
        address = probe_ray_address(pixel, self.size, index)
        grid = probe_grid(self.cell_size, self.size)
        cell = probe_cell(address.xy, grid, self.size)
        direction = probe_direction(address.xy, index, address.z)
        key = shader.uint(cell.x * 73856093) ^ shader.uint(cell.y * 19349663) ^ shader.uint(cell.z * 83492791)
        seed = key ^ (index * shader.uint(9781)) ^ shader.uint(address.z * 6271)
        return shader.ray._probe_radiance(
            direction, shader.load(self.witness, pixel, 0), shader.load(self.hit_distance, pixel, 0).x,
            self.probe_meta, self.probe_shift, self.probe_irradiance, self.probe_depth, grid, self.size,
            self.surface_records, seed,
        )
