import infernux.shader as shader
from infernux.shader.lib.color import luminance


def taa_color_to_ycbcr(color: shader.vec4) -> shader.vec4:
    y = luminance(color.rgb)
    # Limit the influence of subpixel highlights on the reconstruction and
    # neighborhood variance. Keep ordinary scene-linear luminance near linear.
    scale = 1.0 / (1.0 + shader.max(y, 0.0) / 64.0)
    return shader.vec4(y * scale, (color.b - y) * scale / 1.8556,
                       (color.r - y) * scale / 1.5748, color.a)


def taa_ycbcr_to_color(color: shader.vec4) -> shader.vec4:
    rgb = color.x + shader.vec3(1.5748 * color.z, -0.187324 * color.y - 0.468124 * color.z,
                               1.8556 * color.y)
    # Store the history in scene-linear HDR for reprojection and later effects.
    scale = 1.0 / shader.max(1.0 - shader.max(color.x, 0.0) / 64.0, 1.0e-5)
    return shader.vec4(shader.max(rgb * scale, 0.0), shader.saturate(color.a))


def taa_history_depth_matches(guide: shader.History2D, pixel: shader.ivec2, extent: shader.ivec2,
                              expected: float, center: float) -> bool:
    tolerance = 0.025
    sky = -32.0
    lower = center if center > sky and center < expected else sky
    upper = center if center > expected else 32.0
    # At grazing angles a fraction of a pixel can move the depth sample a
    # long way along the surface. Check whether the reprojected depth lies
    # between nearby samples, never interpolating from sky to geometry.
    for y in range(-1, 2):
        for x in range(-1, 2):
            if x == 0 and y == 0:
                continue
            tap = shader.clamp(pixel + shader.ivec2(x, y), shader.ivec2(0), extent - 1)
            observed = shader.load(guide, tap, 0).y
            if shader.abs(observed - expected) <= tolerance:
                return True
            if observed > sky:
                if observed < expected:
                    lower = shader.max(lower, observed)
                else:
                    upper = shader.min(upper, observed)
    # Cap the interval at a factor of two in eye depth. Isolated depth
    # discontinuities must still expire instead of bridging distant layers.
    return upper - lower <= 1.0


def taa_history_depth_sample(history: shader.History2D, guide: shader.History2D, uv: shader.vec2,
                             size: shader.vec2, extent: shader.ivec2, expected: float) -> shader.vec4:
    """Sample the reprojected surface. Negative alpha marks insufficient coverage."""
    point = uv * size - 0.5
    first = shader.ivec2(shader.floor(point))
    fraction = point - shader.vec2(first)
    wx = shader.vec2(1.0 - fraction.x, fraction.x)
    wy = shader.vec2(1.0 - fraction.y, fraction.y)
    color = shader.vec4(0.0)
    coverage = 0.0
    for y in range(2):
        for x in range(2):
            at = shader.clamp(first + shader.ivec2(x, y), shader.ivec2(0), extent - 1)
            depth = shader.load(guide, at, 0).y
            if shader.abs(depth - expected) <= 0.025:
                weight = wx[x] * wy[y]
                color += weight * shader.load(history, at, 0)
                coverage += weight
    if coverage < 0.125:
        return shader.vec4(0.0, 0.0, 0.0, -1.0)
    return color / coverage


def taa_history_sample(history: shader.History2D, uv: shader.vec2, size: shader.vec2) -> shader.vec4:
    point = uv * size
    center = shader.floor(point - 0.5) + 0.5
    f = point - center
    squared = f * f
    w0 = f * (-0.5 + f * (1.0 - 0.5 * f))
    w2 = f * (0.5 + f * (2.0 - 1.5 * f))
    w3 = squared * (-0.5 + 0.5 * f)
    middle = 1.0 + squared * (-2.5 + 1.5 * f) + w2
    # Combine the central pair into one bilinear lookup. Omitting the four
    # corner taps leaves a five-tap cross with a new normalization.
    left_top = (center - 1.0) / size
    right_bottom = (center + 2.0) / size
    middle_uv = (center + w2 / middle) / size
    top = w0.y * middle.x
    left = w0.x * middle.y
    main = middle.x * middle.y
    right = w3.x * middle.y
    bottom = w3.y * middle.x
    color = shader.sample_level(history, shader.vec2(middle_uv.x, left_top.y), 0.0) * top
    color += shader.sample_level(history, shader.vec2(left_top.x, middle_uv.y), 0.0) * left
    color += shader.sample_level(history, middle_uv, 0.0) * main
    color += shader.sample_level(history, shader.vec2(right_bottom.x, middle_uv.y), 0.0) * right
    color += shader.sample_level(history, shader.vec2(middle_uv.x, right_bottom.y), 0.0) * bottom
    return color / (top + left + main + right + bottom)
