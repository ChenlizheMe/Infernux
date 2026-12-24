import infernux.shader as shader
from infernux.shader.lib.camera import raster_dependent_depth, raster_eye_depth, world_position
from infernux.shader.lib.temporal_aa import (
    taa_color_to_ycbcr, taa_history_depth_matches, taa_history_depth_sample, taa_history_sample, taa_ycbcr_to_color,
)


class TemporalAA(shader.fullscreen):
    shader_id = "infernux/post/temporal_aa"
    hidden = True
    source_tex = shader.input("color", shader.Color2D, domain="scene_linear_hdr")
    history_tex = shader.input("history", shader.History2D, domain="scene_linear_hdr")
    guide_tex = shader.input("guide", shader.History2D)
    depth_tex = shader.input("depth", shader.Depth2D)
    motion_tex = shader.input("motion", shader.Color2D)
    feedback = shader.parameter.float(default=0.875, range=(0.0, 0.98))
    mobile_fast = shader.parameter.bool(default=False)

    def main(self, ctx: shader.fragment_input) -> tuple[shader.vec4, shader.vec4]:
        uv_fwidth = shader.fwidth(ctx.uv)
        if self.mobile_fast:
            extent_m = shader.ivec2(shader.dimensions(self.source_tex, 0))
            source_size_m = shader.vec2(extent_m)
            pixel_m = shader.clamp(shader.ivec2(ctx.uv * source_size_m), shader.ivec2(0), extent_m - 1)
            c0 = taa_color_to_ycbcr(shader.load(self.source_tex, pixel_m, 0))
            c1 = taa_color_to_ycbcr(shader.load(self.source_tex, shader.max(pixel_m - shader.ivec2(1, 0), shader.ivec2(0)), 0))
            c2 = taa_color_to_ycbcr(shader.load(self.source_tex, shader.min(pixel_m + shader.ivec2(1, 0), extent_m - 1), 0))
            c3 = taa_color_to_ycbcr(shader.load(self.source_tex, shader.max(pixel_m - shader.ivec2(0, 1), shader.ivec2(0)), 0))
            c4 = taa_color_to_ycbcr(shader.load(self.source_tex, shader.min(pixel_m + shader.ivec2(0, 1), extent_m - 1), 0))
            mean_m = (c0 + c1 + c2 + c3 + c4) * 0.2
            moment_sq_m = (c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4) * 0.2
            deviation_m = shader.sqrt(shader.max(moment_sq_m - mean_m * mean_m, 0.0))
            color_min_m = shader.min(c0, shader.min(shader.min(c1, c2), shader.min(c3, c4)))
            color_max_m = shader.max(c0, shader.max(shader.max(c1, c2), shader.max(c3, c4)))
            current_m = shader.mix(c0, mean_m, 0.15)
            guide_out = shader.vec4(6.0, 0.0, 0.0, 0.0)
            if self.feedback <= 0.0 or not self.history_tex.valid:
                return (taa_ycbcr_to_color(current_m), guide_out)
            motion_extent_m = shader.ivec2(shader.dimensions(self.motion_tex, 0))
            motion_pixel_m = shader.clamp(shader.ivec2(ctx.uv * shader.vec2(motion_extent_m)), shader.ivec2(0), motion_extent_m - 1)
            motion_m = shader.load(self.motion_tex, motion_pixel_m, 0).xy
            previous_uv_m = ctx.uv - motion_m
            if shader.all(motion_m == shader.vec2(0.0)):
                depth_extent_m = shader.ivec2(shader.dimensions(self.depth_tex, 0))
                depth_pixel_m = shader.clamp(shader.ivec2(ctx.uv * shader.vec2(depth_extent_m)), shader.ivec2(0), depth_extent_m - 1)
                if shader.load(self.depth_tex, depth_pixel_m, 0) <= 0.0:
                    camera_m = shader.camera()
                    if shader.abs(camera_m.projection_matrix[3][3]) < 0.5:
                        jitter_uv_m = shader._view_jitter_pixels() / shader.view().size
                        far_point_m = world_position(ctx.uv + jitter_uv_m, 0.0, camera_m)
                        direction_m = far_point_m - shader.view().camera_position_ws
                        previous_sky_m = camera_m.previous_view_projection_matrix @ shader.vec4(direction_m, 0.0)
                        if previous_sky_m.w <= 0.0:
                            return (taa_ycbcr_to_color(current_m), guide_out)
                        previous_sky_ndc_m = previous_sky_m.xy / previous_sky_m.w
                        previous_uv_m = (shader.vec2(previous_sky_ndc_m.x, -previous_sky_ndc_m.y) * 0.5 + 0.5
                                         - jitter_uv_m + shader._view_jitter_delta_uv())
            if shader.any(previous_uv_m < 0.0) or shader.any(previous_uv_m >= 1.0):
                return (taa_ycbcr_to_color(current_m), guide_out)
            history_m = taa_color_to_ycbcr(shader.sample_level(self.history_tex, previous_uv_m, 0.0))
            lo_m = shader.max(mean_m - deviation_m * 1.25, color_min_m - deviation_m * 0.25)
            hi_m = shader.min(mean_m + deviation_m * 1.25, color_max_m + deviation_m * 0.25)
            clipped_m = shader.clamp(history_m, lo_m, hi_m)
            speed_m = shader.length((ctx.uv - previous_uv_m) * source_size_m)
            blend_m = shader.mix(1.0 - self.feedback, 0.25, shader.smoothstep(0.5, 4.0, speed_m))
            return (taa_ycbcr_to_color(shader.mix(clipped_m, current_m, blend_m)), guide_out)
        extent = shader.ivec2(shader.dimensions(self.source_tex, 0))
        source_size = shader.vec2(extent)
        source_position = ctx.uv * source_size
        pixel = shader.ivec2(source_position)
        source_to_output = source_size * uv_fwidth
        # The projection displacement moves geometry across the raster.
        # The corresponding sample lies on the opposite side of its pixel center.
        sample_offset = ((shader.vec2(pixel) + 0.5 - source_position) / source_to_output
                         - shader._view_jitter_pixels())
        near_scale = -10.0 * source_to_output.x * shader.min(4.0 * source_to_output.x, 1.0)
        wide_scale = -source_to_output.x * source_to_output.x
        offsets = shader.vec3(-1.0, 0.0, 1.0)
        x_distance = offsets / source_to_output.x + sample_offset.x
        y_distance = offsets / source_to_output.y + sample_offset.y
        x_squared = x_distance * x_distance
        y_squared = y_distance * y_distance
        # Each Gaussian separates across the two axes of the existing 3x3 footprint.
        near_x = shader.exp2(near_scale * x_squared)
        near_y = shader.exp2(near_scale * y_squared)
        wide_x = shader.exp2(wide_scale * x_squared)
        wide_y = shader.exp2(wide_scale * y_squared)
        ones = shader.vec3(1.0)
        current_weight = shader.dot(near_x, ones) * shader.dot(near_y, ones)
        inverse_moment_weight = 1.0 / (shader.dot(wide_x, ones) * shader.dot(wide_y, ones))
        current = shader.vec4(0.0)
        moment = shader.vec4(0.0)
        moment_sq = shader.vec4(0.0)
        color_min = shader.vec4(1.0e30)
        color_max = shader.vec4(-1.0e30)
        horizontal = shader.vec3(0.0)
        vertical = shader.vec3(0.0)
        color_stencil = shader._taa_color_stencil(self.source_tex, pixel, extent)
        for y in range(-1, 2):
            for x in range(-1, 2):
                offset = shader.ivec2(x, y)
                value = shader._taa_color_tap(self.source_tex, color_stencil, offset)
                if y == 0:
                    horizontal[x + 1] = value.x
                if x == 0:
                    vertical[y + 1] = value.x
                near = near_x[x + 1] * near_y[y + 1]
                wide = wide_x[x + 1] * wide_y[y + 1]
                current += value * near
                moment += value * wide
                moment_sq += value * value * wide
                color_min = shader.min(color_min, value)
                color_max = shader.max(color_max, value)
        current /= shader.max(1.0e-5, current_weight)
        detail_hold = 6.0
        if self.feedback <= 0.0:
            return (taa_ycbcr_to_color(current), shader.vec4(detail_hold, -32.0, 0.0, 0.0))

        depth_extent = shader.ivec2(shader.dimensions(self.depth_tex, 0))
        depth_size = shader.vec2(depth_extent)
        depth_pixel = shader.ivec2(ctx.uv * depth_size)
        camera = shader.camera()
        oblique = raster_dependent_depth(camera)
        depth_stencil = shader._taa_depth_stencil(self.depth_tex, depth_pixel, depth_extent)
        center_depth = shader._taa_depth_tap(self.depth_tex, depth_stencil, depth_pixel, shader.ivec2(0))
        center_uv = (shader.vec2(depth_pixel) + 0.5) / depth_size
        center_eye = raster_eye_depth(center_uv, center_depth, camera) if center_depth > 0.0 else camera.projection_params.y
        anchor_depth = center_depth
        anchor_pixel = depth_pixel
        nearest_depth = center_depth
        farthest_depth = center_depth
        nearest_eye = center_eye
        farthest_eye = center_eye
        depth_bend = 0.0
        depth_recess = 0.0
        for axis in range(2):
            offset = shader.ivec2(1 - axis, axis)
            low_pixel = shader.ivec2(shader.max(depth_pixel - offset, shader.ivec2(0)))
            high_pixel = shader.ivec2(shader.min(depth_pixel + offset, depth_extent - 1))
            left = shader._taa_depth_tap(self.depth_tex, depth_stencil, low_pixel, -offset)
            right = shader._taa_depth_tap(self.depth_tex, depth_stencil, high_pixel, offset)
            nearest_depth = shader.max(nearest_depth, shader.max(left, right))
            farthest_depth = shader.min(farthest_depth, shader.min(left, right))
            if oblique:
                left_eye = (raster_eye_depth((shader.vec2(low_pixel) + 0.5) / depth_size, left, camera)
                            if left > 0.0 else camera.projection_params.y)
                right_eye = (raster_eye_depth((shader.vec2(high_pixel) + 0.5) / depth_size, right, camera)
                             if right > 0.0 else camera.projection_params.y)
                nearest_eye = shader.min(nearest_eye, shader.min(left_eye, right_eye))
                farthest_eye = shader.max(farthest_eye, shader.max(left_eye, right_eye))
            if shader.min(left, right) > 0.0 and center_depth > 0.0:
                depth_bend = shader.max(depth_bend, shader.abs(left + right - 2.0 * center_depth))
                depth_recess = shader.max(depth_recess, shader.min(left, right) - center_depth)
            # Only a hole bounded on both sides can borrow a foreground guide.
            if center_depth == 0.0 and shader.min(left, right) > 0.0 and shader.max(left, right) > anchor_depth:
                anchor_pixel = low_pixel if left >= right else high_pixel
                anchor_depth = shader.max(left, right)
        depth_key = -32.0
        depth_span = 0.0
        if center_depth > 0.0:
            depth_key = shader.log2(center_eye)
        if oblique:
            depth_span = 1.0 - nearest_eye / farthest_eye
        elif nearest_depth > 0.0:
            depth_span = 1.0 - raster_eye_depth(center_uv, nearest_depth, camera) / raster_eye_depth(center_uv, farthest_depth, camera)

        mean = moment * inverse_moment_weight
        deviation = shader.sqrt(shader.max(moment_sq * inverse_moment_weight - mean * mean, 0.0))
        crest = shader.vec2(horizontal.y - shader.max(horizontal.x, horizontal.z),
                           vertical.y - shader.max(vertical.x, vertical.z))
        trough = shader.vec2(shader.min(horizontal.x, horizontal.z) - horizontal.y,
                            shader.min(vertical.x, vertical.z) - vertical.y)
        extremum = shader.max(crest, trough)
        # A real depth recess allows weak shadow detail to contribute at low
        # exposure. Require a local dark feature so a bright jitter sample
        # cannot seed the detail history of an otherwise dark gap.
        recess = (depth_recess > 0.001 * center_depth
                  and shader.max(trough.x, trough.y) > shader.max(0.00002, mean.x * 0.01))
        detail = recess or shader.max(extremum.x, extremum.y) > shader.max(0.001, mean.x * 0.02)
        detail_age = 0.0 if detail else detail_hold
        guide = shader.vec4(detail_age, depth_key, 0.0, 0.0)
        if not self.history_tex.valid or not self.guide_tex.valid:
            return (taa_ycbcr_to_color(current), guide)

        motion_size = shader.vec2(shader.dimensions(self.motion_tex, 0))
        anchor_uv = (shader.vec2(anchor_pixel) + 0.5) / depth_size
        motion_extent = shader.ivec2(motion_size)
        motion_pixel = shader.ivec2(anchor_uv * motion_size)
        motion = shader.load(self.motion_tex, motion_pixel, 0).xy
        moving_detail = False
        if detail and center_depth > 0.0:
            # Foreground boundaries can move past a stationary center pixel.
            # Keep their contrast out of the history that preserves thin gaps.
            for axis in range(2):
                offset = shader.ivec2(1 - axis, axis)
                left_motion_pixel = shader.ivec2(shader.max(motion_pixel - offset, shader.ivec2(0)))
                right_motion_pixel = shader.ivec2(shader.min(motion_pixel + offset, motion_extent - 1))
                left_motion = shader.load(self.motion_tex, left_motion_pixel, 0).xy
                right_motion = shader.load(self.motion_tex, right_motion_pixel, 0).xy
                relative = shader.max(shader.abs(left_motion - motion), shader.abs(right_motion - motion))
                moving_detail = moving_detail or shader.length(relative * source_size) > 0.75
            if moving_detail:
                detail = False
                detail_age = detail_hold
                guide.x = detail_hold
        if center_depth == 0.0 and shader.length(motion * source_size) > 3.0:
            anchor_depth = 0.0
            motion = shader.vec2(0.0)
        previous_uv = ctx.uv - motion
        if anchor_depth <= 0.0 and shader.abs(camera.projection_matrix[3][3]) < 0.5:
            # The sky has no motion-buffer fragment and moves with camera
            # rotation only. Reproject a direction through the previous view.
            jitter_uv = shader._view_jitter_pixels() / shader.view().size
            far_point = world_position(ctx.uv + jitter_uv, 0.0, camera)
            direction = far_point - shader.view().camera_position_ws
            previous_sky = camera.previous_view_projection_matrix @ shader.vec4(direction, 0.0)
            if previous_sky.w <= 0.0:
                return (taa_ycbcr_to_color(current), guide)
            previous_sky_ndc = previous_sky.xy / previous_sky.w
            previous_uv = (shader.vec2(previous_sky_ndc.x, -previous_sky_ndc.y) * 0.5 + 0.5
                           - jitter_uv + shader._view_jitter_delta_uv())
        if shader.any(previous_uv < 0.0) or shader.any(previous_uv >= 1.0):
            return (taa_ycbcr_to_color(current), guide)

        history_size = shader.vec2(shader.dimensions(self.history_tex, 0))
        raster_motion = shader.length((ctx.uv - previous_uv) * source_size)
        detail_confidence = 1.0 - shader.smoothstep(3.0, 8.0, raster_motion)
        residual_motion = shader.length(motion * history_size)
        previous_depth_key = depth_key
        if anchor_depth > 0.0:
            previous_depth_key = shader.log2(raster_eye_depth(anchor_uv, anchor_depth, camera))
            position_ws = world_position(anchor_uv, anchor_depth, camera)
            previous_clip = camera.previous_view_projection_matrix @ shader.vec4(position_ws, 1.0)
            if previous_clip.w > 0.0:
                previous_ndc = previous_clip.xyz / previous_clip.w
                previous_raster_uv = shader.vec2(previous_ndc.x, -previous_ndc.y) * 0.5 + 0.5
                jitter_delta = shader._view_jitter_delta_uv()
                camera_motion = anchor_uv - previous_raster_uv - jitter_delta
                residual_motion = shader.length((motion - camera_motion) * history_size)
                if residual_motion < 1.0:
                    if previous_ndc.z <= 0.0 or previous_ndc.z > 1.0:
                        return (taa_ycbcr_to_color(current), guide)
                    previous_depth_key = shader.log2(raster_eye_depth(previous_raster_uv + jitter_delta,
                                                                      previous_ndc.z, camera))

        guide_extent = shader.ivec2(shader.dimensions(self.guide_tex, 0))
        guide_pixel = shader.ivec2(previous_uv * shader.vec2(guide_extent))
        previous_guide = shader.load(self.guide_tex, guide_pixel, 0).xy
        # A nearer opaque surface can leave color behind when it moves out of
        # the way. For sky transitions, preserve thin-gap coverage that was
        # captured by a different jitter phase.
        history_is_sky = previous_guide.y <= -32.0
        opaque_disocclusion = (center_depth > 0.0 and not history_is_sky
                               and previous_depth_key - previous_guide.y > 0.025)
        sky_disocclusion = ((center_depth > 0.0 and history_is_sky)
                            or (anchor_depth <= 0.0 and not history_is_sky))
        preserve_gap = detail or previous_guide.x + 1.0 < detail_hold
        changed_surface = (raster_motion > 0.35
                           and (opaque_disocclusion or (sky_disocclusion and not preserve_gap)))
        # A grazing surface can move between depth taps with jitter alone.
        # Only expand the match when the motion is coherent with the camera.
        # Depth disagreement only bounds the history to this frame's neighborhood.
        # Discarding it outright re-exposes the undenoised lighting signal.
        depth_matches = True
        if shader.abs(previous_guide.y - previous_depth_key) > 0.025:
            depth_matches = False
            if not changed_surface and residual_motion <= 0.25 and detail_confidence >= 1.0:
                depth_matches = taa_history_depth_matches(self.guide_tex, guide_pixel, guide_extent,
                                                          previous_depth_key, previous_guide.y)

        history = shader.vec4(0.0)
        filtered_history = False
        if changed_surface or (raster_motion > 0.5 and depth_span > 0.002 and
                                detail_age == detail_hold and previous_guide.x + 1.0 >= detail_hold):
            color = taa_history_depth_sample(self.history_tex, self.guide_tex, previous_uv,
                                             history_size, guide_extent, previous_depth_key)
            if color.a < 0.0:
                if changed_surface:
                    return (taa_ycbcr_to_color(current), guide)
                depth_matches = False
            else:
                history = taa_color_to_ycbcr(color)
                filtered_history = True
                if changed_surface:
                    depth_matches = True
        if not filtered_history:
            history = taa_color_to_ycbcr(taa_history_sample(self.history_tex, previous_uv, history_size))
        if not depth_matches:
            # Thin geometry can miss the center sample at either jitter phase.
            # Use its wider color footprint while the history stays on this
            # output pixel. Moving silhouettes still need fast rejection.
            stable_coverage = (1.0 - shader.smoothstep(0.08, 0.35, raster_motion)) * (
                1.0 - shader.smoothstep(0.08, 0.35, residual_motion))
            extent_margin = deviation * (0.5 * stable_coverage)
            bounded = shader.clamp(history, color_min - extent_margin, color_max + extent_margin)
            feedback = shader.min(self.feedback, shader.lerp(0.5, 0.88, stable_coverage))
            resolved = shader.mix(current, bounded, feedback * detail_confidence)
            return (taa_ycbcr_to_color(resolved), guide)
        variation = deviation.x / (mean.x + 1e-5)
        scale = shader.mix(0.5, 1.0, shader.smoothstep(-0.1, 0.3, variation))
        # A bright neighbor can put the variance interval outside the colors
        # the current frame supports. Bound it before restoring stable edges.
        lo = shader.max(mean - deviation * scale, color_min)
        hi = shader.min(mean + deviation * scale, color_max)
        # At a stationary depth edge a single jitter phase underestimates the
        # set of colors an antialiased pixel covers. Keep the matching history
        # inside the full footprint as coverage moves across adjacent pixels.
        edge = shader.max(depth_span, depth_bend / shader.max(center_depth, 1.0e-6))
        stable_edge = (shader.smoothstep(0.003, 0.025, edge)
                       * (1.0 - shader.smoothstep(0.1, 0.65, raster_motion))
                       * (1.0 - shader.smoothstep(0.1, 0.5, residual_motion)))
        lo = shader.mix(lo, shader.min(lo, color_min - deviation), stable_edge)
        hi = shader.mix(hi, shader.max(hi, color_max + deviation), stable_edge)
        delta = shader.min(shader.abs(history.x - lo.x), shader.abs(history.x - hi.x))
        distance = delta / shader.max(1e-5, shader.max(history.x, mean.x))
        weight = (1.0 - self.feedback) * shader.mix(0.2, 1.0, shader.smoothstep(0.0, 2.0, distance))
        if not detail and not changed_surface and not moving_detail:
            detail_age = shader.min(previous_guide.x + 1.0, detail_hold)
        # Let history recover gaps between jitter phases on a supported surface.
        # Clear pixels and larger shifts rely on the current color bounds.
        retain_detail = 0.0
        if anchor_depth > 0.0 and detail_age < detail_hold:
            retain_detail = detail_confidence * (1.0 - shader.smoothstep(0.25, 1.0, residual_motion))
        detail_history = history
        if detail:
            spread = color_max - color_min
            detail_history = shader.clamp(history, color_min - spread, color_max + spread)
        clipped = shader.mix(shader.clamp(history, lo, hi), detail_history, retain_detail)
        weight = shader.mix(weight, (1.0 - self.feedback) * 0.5, retain_detail)
        weight = shader.lerp(weight, shader.min(weight, 0.045), stable_edge)
        # A subpixel opening borrows the surrounding surface's velocity. During
        # a pan, repeated reprojection spreads its coverage faster than the
        # stationary edge filter can restore it. Restore normal feedback only
        # on observed openings with coherent motion.
        if detail and center_depth == 0.0 and anchor_depth > 0.0:
            opening_motion = shader.smoothstep(0.0, 0.2, raster_motion) * retain_detail
            weight = shader.lerp(weight, 1.0 - self.feedback, opening_motion)
        # A fast depth discontinuity exposes new background within the filter footprint.
        uncovered = (1.0 - detail_confidence) * shader.smoothstep(0.025, 0.14, depth_span)
        # A raster depth plane is affine. A kink between opaque layers can
        # expose a different surface even when the pixel velocity is small.
        opaque_edge = shader.smoothstep(0.001, 0.008, depth_bend / shader.max(center_depth, 1e-6))
        uncovered = shader.max(uncovered, opaque_edge * shader.smoothstep(0.35, 1.5, raster_motion))
        weight = shader.mix(weight, 1.0, uncovered)
        resolved = taa_ycbcr_to_color(shader.mix(clipped, current, weight))
        return (resolved, shader.vec4(detail_age, depth_key, 0.0, 0.0))
