import infernux.shader as shader
from infernux.shader.lib.forward_indirect import apply_indirect


class ForwardIndirectComposite(shader.fullscreen):
    shader_id = "infernux/internal/forward_indirect_composite"
    hidden = True
    source_tex = shader.input("color", shader.Color2D)
    opaque_depth = shader.input("depth", shader.Depth2D)
    surface_depth = shader.input("surface_depth", shader.Depth2D)
    delta = shader.input("delta", shader.Color2D)

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        return apply_indirect(shader.load(self.source_tex, pixel, 0), shader.load(self.delta, pixel, 0),
                              shader.load(self.opaque_depth, pixel, 0), shader.load(self.surface_depth, pixel, 0), 0.0)
