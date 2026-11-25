import infernux.shader as shader
from infernux.shader.lib.probe_volume import probe_cell, probe_direction, probe_generation, probe_grid


class RayProbeUpdate(shader.fullscreen):
    """Advance meta and shift of every probe traced this frame.

    Meta holds the window generation the probe now covers and its age, negated when
    most rays see back faces (inside geometry). The shift relocates the probe inside
    its cell: out through the nearest back face when it sits inside geometry, away
    from a front face closer than a third of a cell, so visibility can separate the
    two sides of thin walls. Rows outside this frame's phase keep their values.
    """

    shader_id = "infernux/internal/ray_probe_update"
    hidden = True
    probe_meta = shader.input("probe_meta", shader.Color2D)
    probe_shift = shader.input("probe_shift", shader.Color2D)
    probe_rays = shader.input("probe_rays", shader.Color2D)
    cell_size = shader.parameter.float(default=1.0)
    size = shader.parameter.vec4(default=(24.0, 12.0, 24.0, 1.0))

    def main(self, ctx: shader.fragment_input) -> tuple[shader.vec4, shader.vec4]:
        texel = shader.ivec2(ctx.position.xy)
        info = shader.load(self.probe_meta, texel, 0)
        shift = shader.load(self.probe_shift, texel, 0)
        index = shader._view_sample_index()
        if texel.y % 4 != shader.int(index % shader.uint(4)):
            return (info, shift)
        generation = probe_generation(probe_cell(texel, probe_grid(self.cell_size, self.size), self.size),
                                      shader.ivec3(self.size.xyz))
        current = shader.all(info.xyz == generation) and info.w != 0.0
        rows = shader.int(self.size.z) // 4
        back_faces = 0.0
        nearest_back = 1.0e30
        back_direction = shader.vec3(0.0)
        nearest_front = 1.0e30
        front_direction = shader.vec3(0.0)
        for i in range(8):
            distance = shader.load(self.probe_rays, shader.ivec2(texel.x, i * rows + texel.y // 4), 0).w
            direction = probe_direction(texel, index, i)
            if distance < 0.0:
                back_faces += 1.0
                if -distance < nearest_back:
                    nearest_back = -distance
                    back_direction = direction
            elif distance < nearest_front:
                nearest_front = distance
                front_direction = direction
        moved = shift.xyz if current else shader.vec3(0.0)
        clearance = 0.35
        if back_faces > 2.0:
            moved += back_direction * (nearest_back / self.cell_size + 0.5 * clearance)
        elif nearest_front < clearance * self.cell_size:
            moved -= front_direction * (0.5 * (clearance - nearest_front / self.cell_size))
        moved = shader.clamp(moved, shader.vec3(-0.45), shader.vec3(0.45))
        age = shader.min((shader.abs(info.w) if current else 0.0) + 1.0, 16.0)
        return (shader.vec4(generation, age if back_faces <= 2.0 else -age), shader.vec4(moved, 0.0))
