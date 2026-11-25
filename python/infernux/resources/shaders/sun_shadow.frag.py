import infernux.shader as shader
from infernux.shader.lib.deferred_surface import deferred_raster_context
from infernux.shader.lib.sun_shadow import contact_occlusion
from infernux.shader.lib.surface import decode_octahedral_normal


class SunShadow(shader.fullscreen):
    """Primary directional visibility moments and their receiver depth."""

    shader_id = "infernux/internal/sun_shadow"
    hidden = True
    normal_tex = shader.input("gbuffer_normal", shader.Color2D)
    surface_tex = shader.input("gbuffer_surface", shader.UInt2D)
    depth_tex = shader.input("depth", shader.Depth2D)
    surface_records = shader.input("surface_records", shader.Buffer[shader.uvec4])

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        depth = shader.load(self.depth_tex, pixel, 0)
        surface_id = shader.load(self.surface_tex, pixel, 0).x
        if depth <= 0.0 or surface_id == 0:
            return shader.vec4(1.0, 1.0, 0.0, 0.0)
        metadata = self.surface_records[surface_id * 3]
        normal = decode_octahedral_normal(shader.load(self.normal_tex, pixel, 0).xy)
        surface = deferred_raster_context(ctx.uv, ctx.position.xy, depth, normal, metadata, self.depth_tex)
        if not surface.receives_shadows:
            return shader.vec4(1.0, 1.0, surface.view_depth, 0.0)
        shadow = shader.lighting._sun_shadow(surface.position_ws, surface.shadow_plane_ws, surface.view_depth,
                                             ctx.position.xy)
        moments = shadow.xy
        if shadow.z > 0.0 and moments.x > 0.05:
            sun = shader.lighting.sun()
            if sun.w >= 0.0:
                lit = 1.0 - contact_occlusion(self.depth_tex, surface.position_ws, normal, sun.xyz, ctx.position.xy)
                moments = moments * shader.vec2(lit, lit * lit)
        return shader.vec4(moments, surface.view_depth, shadow.z)
