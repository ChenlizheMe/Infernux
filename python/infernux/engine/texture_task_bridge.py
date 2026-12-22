from __future__ import annotations

import os
import hashlib
import zlib
from typing import Tuple

from infernux.engine.path_utils import resolved_path


_U64 = 0xFFFFFFFFFFFFFFFF


def safe_mtime_ns(path: str) -> int:
    try:
        return int(os.stat(path).st_mtime_ns)
    except OSError:
        return 0


def texture_stamp(path: str, *tags: str) -> int:
    from infernux.engine.platform_player_bootstrap import mounted_project_vfs

    registry = mounted_project_vfs(path)
    if registry is not None:
        entry = registry.stat(path)
        if entry is None:
            return 0
        # Packaged content is immutable. Its validated archive identity
        # replaces mutable filesystem mtimes as the texture generation.
        identity = (
            os.environ.get("_INFERNUX_PLAYER_CONTENT_ARCHIVE_SHA256", ""),
            entry.mount_id,
            entry.virtual_path,
            entry.archive_file_offset,
            entry.raw_bytes,
            tags,
        )
        return int.from_bytes(hashlib.sha256(repr(identity).encode("utf-8")).digest()[:8], "little") or 1
    image_mtime = safe_mtime_ns(path)
    meta_mtime = safe_mtime_ns(f"{path}.meta")
    stamp = int((image_mtime ^ ((meta_mtime * 2654435761) & _U64)) & _U64)
    if stamp == 0:
        return 0

    if tags:
        seed = 0
        for t in tags:
            seed = int(zlib.crc32(str(t).encode("utf-8"), seed) & 0xFFFFFFFF)
        stamp = int((stamp ^ seed) & _U64)
    return stamp


def query_or_schedule_texture(
    native,
    resource_key: str,
    texture_file_path: str,
    stamp: int,
    *,
    nearest: bool = False,
    srgb: bool = False,
    pump: bool = True,
) -> Tuple[int, int, int]:
    if native is None:
        return 0, 0, 0
    if not resource_key or not texture_file_path or int(stamp) == 0:
        return 0, 0, 0

    tex_id, w, h = native.query_or_schedule_texture_preview(
        resource_key,
        resolved_path(texture_file_path),
        int(stamp),
        nearest=bool(nearest),
        srgb=bool(srgb),
        pump=bool(pump),
    )
    return int(tex_id), int(w), int(h)
