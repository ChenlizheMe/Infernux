import infernux.shader as shader
from infernux.shader.lib.deferred_surface import deferred_raster_context, deferred_shading_context
from infernux.shader.lib.sun_shadow import contact_occlusion
from infernux.shader.lib.surface import decode_octahedral_normal


class SunShadow(shader.fullscreen):
    """Directional visibility moments and their receiver depth."""

    shader_id = "infernux/internal/sun_shadow"
    hidden = True
    normal_tex = shader.input("gbuffer_normal", shader.Color2D)
    surface_tex = shader.input("gbuffer_surface", shader.UInt2D)
    depth_tex = shader.input("depth", shader.Depth2D)
    surface_records = shader.input("surface_records", shader.Buffer[shader.uvec4])
    contact_shadows = shader.parameter.bool(default=True)
    mobile_fast = shader.parameter.bool(default=False)
    mobile_low = shader.parameter.bool(default=False)

    def main(self, ctx: shader.fragment_input) -> shader.vec4:
        pixel = shader.ivec2(ctx.position.xy)
        depth = shader.load(self.depth_tex, pixel, 0)
        surface_id = shader.load(self.surface_tex, pixel, 0).x
        if depth <= 0.0 or surface_id == 0:
            return shader.vec4(1.0, 1.0, 0.0, 0.0)
        metadata = self.surface_records[surface_id * 3]
        normal = decode_octahedral_normal(shader.load(self.normal_tex, pixel, 0).xy)
        if metadata.z == 0:
            base_ctx = deferred_shading_context(ctx.uv, ctx.position.xy, depth, normal, metadata)
            return shader.vec4(1.0, 1.0, base_ctx.view_depth, 0.0)
        if self.mobile_fast:
            surface = deferred_shading_context(ctx.uv, ctx.position.xy, depth, normal, metadata)
            shadow_plane = normal
        else:
            surface = deferred_raster_context(ctx.uv, ctx.position.xy, depth, normal, metadata, self.depth_tex)
            shadow_plane = surface.shadow_plane_ws
        shadow = (shader.lighting._sun_shadow_low(surface.position_ws, shadow_plane, surface.view_depth,
                                                  ctx.position.xy)
                  if self.mobile_low else
                  (shader.lighting._sun_shadow_fast(surface.position_ws, shadow_plane, surface.view_depth,
                                                    ctx.position.xy)
                   if self.mobile_fast else
                   shader.lighting._sun_shadow(surface.position_ws, shadow_plane, surface.view_depth,
                                               ctx.position.xy)))
        contact = 0.0
        if self.contact_shadows and shadow.w > 0.0 and shadow.x > 0.05:
            sun = shader.lighting.sun()
            if sun.w >= 0.0:
                contact = contact_occlusion(self.depth_tex, surface.position_ws, normal, sun.xyz, ctx.position.xy)
        # w is zero without history, otherwise 1 plus the current contact occlusion.
        return shader.vec4(shadow.xy, surface.view_depth, shadow.z + contact)
