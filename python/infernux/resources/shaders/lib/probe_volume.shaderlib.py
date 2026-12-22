import infernux.shader as shader

# Camera-centered world probe volume, toroidally addressed: the probe of world cell c
# lives at texel (c.x + c.y * size.x, c.z) modulo the grid in meta (xyz = window
# generation floor(c / size) traced, w = age, negative inside geometry, zero never
# traced), and shift its position inside the cell, in cells (xyz). Irradiance and depth
# hold an 8x8 tile per probe texel: a 6x6 octahedral map inside a one-texel border that
# mirrors the map edges, so bilinear sampling never leaves the tile. Irradiance texels
# hold irradiance / pi around their direction, depth texels the mean and mean square
# hit distance.
#
# Each frame traces the probe rows z = phase (mod 4), one ray per texel of a
# (size.x * size.y, 8 * size.z / 4) image: row = ray * slots + z / 4. Python mirrors
# these counts in renderstack/_probe_volume.py.

def probe_grid(cell_size: float, size: shader.vec4) -> shader.vec4:
    """Minimum cell of the window around the camera, and the cell size."""
    center = shader.floor(shader.view().camera_position_ws / cell_size)
    return shader.vec4(center - shader.floor(size.xyz * 0.5), cell_size)


def probe_generation(cell: shader.ivec3, size: shader.ivec3) -> shader.vec3:
    return shader.floor((shader.vec3(cell) + 0.5) / shader.vec3(size))


def probe_cell(texel: shader.ivec2, grid: shader.vec4, size: shader.vec4) -> shader.ivec3:
    """World cell whose probe lives at this texel in the current window."""
    counts = shader.ivec3(size.xyz)
    wrapped = shader.ivec3(texel.x % counts.x, texel.x // counts.x, texel.y)
    low = shader.ivec3(grid.xyz)
    return low + (wrapped - low) % counts


def probe_texel(cell: shader.ivec3, size: shader.ivec3) -> shader.ivec2:
    wrapped = cell % size
    return shader.ivec2(wrapped.x + wrapped.y * size.x, wrapped.z)


def probe_ray_address(pixel: shader.ivec2, size: shader.vec4, index: shader.uint) -> shader.ivec3:
    """Probe texel and ray index addressed by a pixel of this frame's trace."""
    rows = shader.int(size.z) // 4
    phase = shader.int(index % shader.uint(4))
    return shader.ivec3(pixel.x, (pixel.y % rows) * 4 + phase, pixel.y // rows)


def probe_random(cell: shader.ivec2, index: shader.uint) -> float:
    state = (shader.uint(cell.x) * shader.uint(0x8DA6B343)) ^ (shader.uint(cell.y) * shader.uint(0xD8163841)) \
        ^ (index * shader.uint(0xCB1AB31F))
    state = (state ^ (state >> 16)) * shader.uint(0x7FEB352D)
    state = (state ^ (state >> 15)) * shader.uint(0x846CA68B)
    state = state ^ (state >> 16)
    return shader.float(state >> 8) * (1.0 / 16777216.0)


def probe_direction(texel: shader.ivec2, index: shader.uint, ray: int) -> shader.vec3:
    """Jittered spherical Fibonacci direction of one probe ray, coherent within an 8-probe warp strip."""
    group = shader.ivec2(texel.x >> 3, texel.y & 3)
    twist = probe_random(shader.ivec2(group.x, group.y + 4099), index)
    lift = probe_random(shader.ivec2(group.y, group.x + 7919), index)
    z = 1.0 - (2.0 * (shader.float(ray) + lift)) / 8.0
    radius = shader.sqrt(shader.max(0.0, 1.0 - z * z))
    phi = 6.283185307 * (shader.float(ray) * 0.6180339887 + twist)
    return shader.vec3(radius * shader.cos(phi), radius * shader.sin(phi), z)


def probe_octahedral(direction: shader.vec3) -> shader.vec2:
    d = direction / (shader.abs(direction.x) + shader.abs(direction.y) + shader.abs(direction.z))
    p = d.xy
    if d.z < 0.0:
        p = (1.0 - shader.abs(d.yx)) * shader.vec2(1.0 if p.x >= 0.0 else -1.0, 1.0 if p.y >= 0.0 else -1.0)
    return p * 0.5 + 0.5


def probe_octahedral_direction(uv: shader.vec2) -> shader.vec3:
    p = uv * 2.0 - 1.0
    z = 1.0 - shader.abs(p.x) - shader.abs(p.y)
    if z < 0.0:
        p = (1.0 - shader.abs(p.yx)) * shader.vec2(1.0 if p.x >= 0.0 else -1.0, 1.0 if p.y >= 0.0 else -1.0)
    return shader.normalize(shader.vec3(p, z))


def probe_tile_direction(local: shader.ivec2) -> shader.vec3:
    """Direction of a texel of an 8x8 tile; border texels repeat the mirrored edge."""
    inner = local - 1
    x = inner.x
    y = inner.y
    if (x < 0 or x > 5) and (y < 0 or y > 5):
        x = 5 if x < 0 else 0
        y = 5 if y < 0 else 0
    elif y < 0 or y > 5:
        x = 5 - x
        y = shader.clamp(y, 0, 5)
    elif x < 0 or x > 5:
        y = 5 - y
        x = shader.clamp(x, 0, 5)
    return probe_octahedral_direction((shader.vec2(x, y) + 0.5) / 6.0)


def probe_tile_uv(texel: shader.ivec2, size: shader.vec4, direction: shader.vec3) -> shader.vec2:
    extent = shader.vec2(size.x * size.y, size.z) * 8.0
    return (shader.vec2(texel) * 8.0 + 1.0 + probe_octahedral(direction) * 6.0) / extent


def probe_visibility(depth: shader.Color2D, texel: shader.ivec2, size: shader.vec4, direction: shader.vec3,
                     distance: float) -> float:
    """Chebyshev bound on the probe seeing a point at this distance in this direction."""
    moments = shader.sample_level(depth, probe_tile_uv(texel, size, direction), 0.0).xy
    if distance <= moments.x:
        return 1.0
    variance = shader.abs(moments.y - moments.x * moments.x) + 1.0e-4
    excess = distance - moments.x
    bound = variance / (variance + excess * excess)
    return bound * bound * bound


def probe_irradiance(meta: shader.Color2D, shift: shader.Color2D, irradiance: shader.Color2D, depth: shader.Color2D,
                     grid: shader.vec4, size: shader.vec4, position: shader.vec3, normal: shader.vec3) -> shader.vec4:
    """Irradiance / pi in rgb and the probe coverage in a (0 without a valid probe)."""
    counts = shader.ivec3(size.xyz)
    cell_size = grid.w
    g = (position + normal * (0.05 * cell_size)) / cell_size - 0.5
    base = shader.floor(g)
    f = g - base
    sum = shader.vec3(0.0)
    total = 0.0
    for i in range(8):
        offset = shader.ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1)
        cell = shader.ivec3(base) + offset
        local = cell - shader.ivec3(grid.xyz)
        if shader.any(local < shader.ivec3(0)) or shader.any(local >= counts):
            continue
        texel = probe_texel(cell, counts)
        info = shader.load(meta, texel, 0)
        if shader.any(info.xyz != probe_generation(cell, counts)) or info.w <= 0.0:
            continue
        trilinear = shader.mix(1.0 - f, f, shader.vec3(offset))
        probe = (shader.vec3(cell) + 0.5 + shader.load(shift, texel, 0).xyz) * cell_size
        toward = shader.normalize(probe - position)
        # A probe behind the tangent plane cannot stand for light reaching the front:
        # outdoor probes beside a thin wall are far brighter than the room behind it.
        facing = shader.saturate(shader.dot(toward, normal))
        from_probe = position + normal * (0.05 * cell_size) - probe
        distance = shader.length(from_probe)
        visible = probe_visibility(depth, texel, size, from_probe / shader.max(distance, 1.0e-6), distance)
        weight = facing * visible
        # Crush tiny weights so nearly invisible probes cannot tint the result.
        if weight < 0.2:
            weight *= weight * weight * 25.0
        weight *= trilinear.x * trilinear.y * trilinear.z
        sum += weight * shader.sample_level(irradiance, probe_tile_uv(texel, size, normal), 0.0).rgb
        total += weight
    if total <= 1.0e-3:
        return shader.vec4(0.0)
    return shader.vec4(sum / total, shader.saturate(total * 8.0))
