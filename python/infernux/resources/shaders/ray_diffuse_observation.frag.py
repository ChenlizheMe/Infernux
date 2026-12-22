import infernux.shader as shader
from infernux.shader.lib.ray_signal import pack_ray_signal


class RayDiffuseObservation(shader.fullscreen):
    shader_id = "infernux/internal/ray_diffuse_observation"
    hidden = True
    temporal = shader.parameter.bool(default=True)

    prepared_payload = shader.input("prepared_payload", shader.UInt2D)
    candidate_ray = shader.input("candidate_ray", shader.UInt2D)
    candidate_hit = shader.input("candidate_hit", shader.UInt2D)
    surface_records = shader.input("surface_records", shader.Buffer[shader.uvec4])

    def main(self, ctx: shader.fragment_input) -> shader.uvec4:
        cell = shader.ivec2(ctx.position.xy)
        candidate = shader.load(self.candidate_ray, cell, 0)
        hit = shader.load(self.candidate_hit, cell, 0)
        if (candidate.w & shader.uint(0x80000000)) == 0:
            return pack_ray_signal(shader.as_float(candidate), hit.xy)
        proposal = shader.load(self.prepared_payload, cell, 0)
        sample = shader.ray._diffuse_sample(
            shader.uvec2(cell), self.temporal, candidate, hit, proposal, self.surface_records
        )
        return pack_ray_signal(sample.radiance, sample.witness)
