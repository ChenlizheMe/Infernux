import infernux.shader as shader


class RayDiffuseWorldTrace(shader.fullscreen):
    """Find world hits for rays that could not reuse screen radiance."""

    shader_id = "infernux/internal/ray_diffuse_world_trace"
    hidden = True
    prepared_ray = shader.input("prepared_ray", shader.UInt2D)
    prepared_payload = shader.input("prepared_payload", shader.UInt2D)

    def main(self, ctx: shader.fragment_input) -> tuple[shader.uvec4, shader.uvec4]:
        cell = shader.ivec2(ctx.position.xy)
        candidate = shader.ray._trace_diffuse_world(
            shader.load(self.prepared_ray, cell, 0), shader.load(self.prepared_payload, cell, 0),
        )
        return candidate.ray, candidate.hit
