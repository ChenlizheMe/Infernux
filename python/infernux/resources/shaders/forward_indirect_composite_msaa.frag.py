import infernux.shader as shader
from infernux.shader.lib.forward_indirect import apply_indirect


class ForwardIndirectCompositeMsaa(shader.fullscreen):
    shader_id = "infernux/internal/forward_indirect_composite_msaa"
    hidden = True
    source_tex = shader.input("color", shader.Color2DMS)
    opaque_depth = shader.input("depth", shader.Depth2DMS)
    surface_depth = shader.input("surface_depth", shader.Depth2D)
    delta = shader.input("delta", shader.Color2D)

    def main(self, ctx: shader.multisample_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        extent = shader.ivec2(shader.dimensions(self.surface_depth, 0)) - shader.ivec2(1)
        center = shader.load(self.surface_depth, pixel, 0)
        x = shader.ivec2(1, 0)
        y = shader.ivec2(0, 1)
        dx = shader.min(shader.abs(center - shader.load(self.surface_depth, shader.max(pixel - x, shader.ivec2(0)), 0)),
                        shader.abs(center - shader.load(self.surface_depth, shader.min(pixel + x, extent), 0)))
        dy = shader.min(shader.abs(center - shader.load(self.surface_depth, shader.max(pixel - y, shader.ivec2(0)), 0)),
                        shader.abs(center - shader.load(self.surface_depth, shader.min(pixel + y, extent), 0)))
        sample = int(ctx.sample_index)
        return apply_indirect(shader.load(self.source_tex, pixel, sample), shader.load(self.delta, pixel, 0),
                              shader.load(self.opaque_depth, pixel, sample), center, 0.5 * (dx + dy))
