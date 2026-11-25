import infernux.shader as shader
from infernux.shader.lib.surface import decode_octahedral_normal


def sh_facing(view_normal: shader.vec3) -> float:
    projection = shader.camera().projection_matrix
    # Reverse-Z perspective and orthographic projections both increase
    # clip-W minus clip-Z in the forward direction.
    toward_eye = -shader.sign(projection[3][2] - projection[2][2])
    return shader.max(0.3, toward_eye * view_normal.z)


def sh_depth_falloff(relative_depth: float, facing: float) -> float:
    return shader.min(30.0, 80.0 * facing * relative_depth)


def sh_bilateral(depth: float, other_depth: float, facing: float, visibility: float, other_visibility: float) -> float:
    relative_depth = shader.abs(1.0 - other_depth / shader.max(depth, 1.0e-8))
    return shader.exp2(-sh_depth_falloff(relative_depth, facing) -
                       20.0 * shader.abs(visibility - other_visibility))


def sh_normal_weight(normal: shader.vec3, other: shader.vec3) -> float:
    alignment = shader.dot(normal, other)
    facing = shader.saturate(alignment)
    falloff = 1.0 - 0.9 * facing * facing
    return 0.01 * facing / (falloff * falloff)


def sh_history_mismatch(state: shader.vec4, depth: float, normal: shader.vec3) -> float:
    """Relative depth error plus orientation error of a stored state (age, depth, octahedral normal)."""
    if state.x <= 0.0:
        return 1.0
    relative = shader.abs(state.y - depth) / shader.max(depth, 1.0e-8)
    return relative + 0.5 * (1.0 - shader.dot(decode_octahedral_normal(state.zw), normal))


def sh_history_error_limit() -> float:
    return 0.075


def sh_clip_history(coefficients: shader.vec4) -> shader.vec4:
    return shader.vec4(shader.max(0.0, coefficients.x), shader.clamp(coefficients.yzw, -1024.0, 1024.0))


def sh_lag_rate() -> float:
    """Blend rate of a lag estimate: (age - 1) times each frame's change, averaged.

    An average of age frames trails a moving signal by (age - 1) frames of change.
    """
    return 0.0625


def sh_half(coefficients: shader.vec4) -> shader.vec4:
    """Round to stored half precision, so a lag estimate sees exactly the stored change."""
    return shader.vec4(shader.unpack_half_2x16(shader.pack_half_2x16(coefficients.xy)),
                       shader.unpack_half_2x16(shader.pack_half_2x16(coefficients.zw)))


def sh_guide_phase(index: shader.uint) -> shader.ivec2:
    phase = shader.int(index & shader.uint(3))
    return shader.ivec2(phase >> 1, (phase ^ (phase >> 1)) & 1)


def sh_guide_pixel(cell: shader.ivec2, full: shader.ivec2, phase: shader.ivec2) -> shader.ivec2:
    # The coefficient grid and the half-resolution guide share texel coordinates.
    return shader.min(2 * cell + phase, full - 1)


def sh_trace_pixel(cell: shader.ivec2, divisor: int, full: shader.ivec2, index: shader.uint) -> shader.ivec2:
    # Advance through the half-resolution guide cells before repeating the ray footprint.
    # Each cell shares the guide's four-phase full-resolution sample pattern.
    stride = divisor >> 1
    if stride == 3:
        # Medium's 3x3 footprint covers all nine guide sites before repeating.
        phase = (index >> 2) % shader.uint(9)
        offset = shader.ivec2(phase // shader.uint(3), phase % shader.uint(3))
    else:
        phase = (index >> 2) & shader.uint(stride * stride - 1)
        phase ^= phase >> 1
        offset = shader.ivec2(phase // shader.uint(stride), phase & shader.uint(stride - 1))
    guide = shader.min(cell * stride + offset, shader.max(full >> 1, shader.ivec2(1)) - 1)
    return shader.min(2 * guide + sh_guide_phase(index), full - 1)


def sh_guide_normal(packed: shader.uint) -> shader.vec3:
    bits = shader.ivec3(shader.uvec3(packed, packed >> 8, packed >> 16) & shader.uvec3(255))
    return shader.vec3(bits - (bits >> 7) * 256) / 127.0


def sh_blue_noise(texture: shader.Color2D, pixel: shader.ivec2, index: shader.uint) -> shader.vec2:
    offset = shader.frac(0.5 + shader.float(index) * shader.vec2(0.7548776865, 0.5698403120))
    texel = (pixel + shader.ivec2(offset * 256.0)) & shader.ivec2(255)
    return shader.load(texture, texel, 0).xy * (255.0 / 256.0) + (0.5 / 256.0)
