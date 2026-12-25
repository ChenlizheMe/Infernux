"""Target-owned quality limits for built-in render pipelines.

Scene assets keep their authored desktop values. Platform hosts may publish a
render profile that bounds expensive built-in resources at runtime without
rewriting the scene or changing third-party pipelines.
"""

from __future__ import annotations

import os


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def mobile_profile_active() -> bool:
    return os.environ.get("INFERNUX_RENDER_PROFILE", "").strip().casefold() == "mobile"


def lighting_profile_signature():
    # Desktop quality uses authored settings only. On mobile, include the
    # quality-specific overrides as well as the common limits.
    if not mobile_profile_active():
        return None
    return tuple(sorted((name, os.environ[name]) for name in os.environ if name.startswith("INFERNUX_MOBILE_")))


def effective_shadow_resolution(requested: int, quality_name: str = "") -> int:
    requested = max(256, min(8192, int(requested)))
    if not mobile_profile_active():
        return requested
    if "INFERNUX_MOBILE_MAX_SHADOW_RESOLUTION" in os.environ:
        limit = _bounded_int("INFERNUX_MOBILE_MAX_SHADOW_RESOLUTION", 1024, 256, 8192)
        return min(requested, limit)
    default_limit = 512 if quality_name.strip().upper() == "LIGHTWEIGHT" else 1024
    return min(requested, default_limit)


def effective_msaa_samples(requested: int) -> int:
    requested = int(requested)
    if requested not in (1, 2, 4, 8):
        raise ValueError(f"Unsupported MSAA sample count: {requested}")
    if not mobile_profile_active():
        return requested
    limit = _bounded_int("INFERNUX_MOBILE_MAX_MSAA_SAMPLES", 1, 1, 8)
    supported_limits = tuple(samples for samples in (1, 2, 4, 8) if samples <= limit)
    return min(requested, supported_limits[-1])


_MOBILE_RAY_DIVISORS: dict[str, int] = {
    "LIGHTWEIGHT": 20,
    "STANDARD": 14,
    "HIGH": 12,
}

_MOBILE_PROBE_GRIDS: dict[str, tuple[tuple[int, int, int], float]] = {
    "LIGHTWEIGHT": ((6, 4, 4), 4.0),
    "STANDARD": ((10, 5, 8), 2.4),
    "HIGH": ((10, 6, 8), 2.4),
}


def effective_sh_divisor(quality_name: str = "") -> int:
    if not mobile_profile_active():
        return 2
    key = quality_name.strip().upper()
    if key and f"INFERNUX_MOBILE_SH_DIVISOR_{key}" in os.environ:
        raw = _bounded_int(f"INFERNUX_MOBILE_SH_DIVISOR_{key}", 4, 2, 4)
        return 4 if raw >= 3 else 2
    raw = _bounded_int("INFERNUX_MOBILE_SH_DIVISOR", 4, 2, 4)
    return 4 if raw >= 3 else 2


def effective_ray_trace_divisor(requested: int, quality_name: str = "") -> int:
    requested = max(1, int(requested))
    if not mobile_profile_active():
        return requested
    key = quality_name.strip().upper()
    if key:
        override_key = f"INFERNUX_MOBILE_RAY_DIVISOR_{key}"
        if override_key in os.environ:
            override = _bounded_int(override_key, requested, 2, 32)
            return override if (override % 2) == 0 else override + 1
    if "INFERNUX_MOBILE_RAY_DIVISOR_SCALE" not in os.environ and key in _MOBILE_RAY_DIVISORS:
        limit = _bounded_int("INFERNUX_MOBILE_MAX_RAY_DIVISOR", 24, 2, 32)
        preset = min(_MOBILE_RAY_DIVISORS[key], limit)
        return preset if (preset % 2) == 0 else preset + 1
    scale = _bounded_int("INFERNUX_MOBILE_RAY_DIVISOR_SCALE", 2, 1, 4)
    limit = _bounded_int("INFERNUX_MOBILE_MAX_RAY_DIVISOR", 24, 2, 32)
    scaled = min(requested * scale, limit)
    return scaled if (scaled % 2) == 0 else scaled + 1


def effective_probe_grid(
    counts: tuple[int, int, int],
    cell_size: float,
    quality_name: str = "",
) -> tuple[tuple[int, int, int], float]:
    if not mobile_profile_active():
        return counts, cell_size
    key = quality_name.upper()
    default_counts, default_cell = _MOBILE_PROBE_GRIDS.get(key, (counts, cell_size))
    cx = _bounded_int(f"INFERNUX_MOBILE_PROBE_X_{key}", default_counts[0], 4, 32)
    cy = _bounded_int(f"INFERNUX_MOBILE_PROBE_Y_{key}", default_counts[1], 4, 32)
    cz = _bounded_int(f"INFERNUX_MOBILE_PROBE_Z_{key}", default_counts[2], 4, 32)
    cz = max(4, (cz // 4) * 4)
    if default_counts != counts and f"INFERNUX_MOBILE_PROBE_X_{key}" not in os.environ:
        return (cx, cy, cz), default_cell
    scale = counts[0] / float(cx)
    return (cx, cy, cz), cell_size * scale
