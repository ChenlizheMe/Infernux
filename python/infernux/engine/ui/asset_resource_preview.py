"""Resource preview bridge for editor UI.

This module intentionally keeps only a thin Python wrapper and delegates
preview generation/caching to the native C++ preview task system.
C++ manages all caching and change-detection internally via generation
counters.  Python just passes content hints and gets back texture IDs.
"""

from __future__ import annotations

import os
import time
import zlib
from typing import Any, Optional

from infernux.engine.path_utils import resolved_path
from infernux.engine.texture_task_bridge import safe_mtime_ns
from infernux.core.asset_types import IMAGE_EXTENSIONS, MESH_EXTENSIONS


_IMAGE_EXTS = IMAGE_EXTENSIONS
_MATERIAL_EXTS = {".mat"}
_MODEL_EXTS = MESH_EXTENSIONS
_PREFAB_EXTS = {".prefab"}
_AUTHORING_PREVIEW_KEYS: set[str] = set()
_MTIME_CACHE: dict[str, tuple[float, int]] = {}
_MTIME_CACHE_TTL_SECONDS = 0.5


def _cached_mtime_ns(path: str) -> int:
    now = time.monotonic()
    cached = _MTIME_CACHE.get(path)
    if cached is not None and now - cached[0] < _MTIME_CACHE_TTL_SECONDS:
        return cached[1]
    value = safe_mtime_ns(path)
    _MTIME_CACHE[path] = (now, value)
    return value


def _invalidate_mtime_cache(path: str) -> None:
    _MTIME_CACHE.pop(path, None)
    _MTIME_CACHE.pop(f"{path}.meta", None)


def _resolve_native_engine(panel: Any) -> Any:
    from infernux.engine.ui.editor_services import EditorServices

    _ = panel
    return EditorServices.instance().native_engine


def _try_get_cpp_mesh_preview(native: Any, norm_path: str) -> int:
    """Query or schedule a mesh/model/prefab preview via the unified C++ API."""
    if native is None:
        return 0
    cache_key = f"mesh|{norm_path}"
    # The native task observes the same published dependency revision used by
    # Project, including in-memory material edits and transitive texture edits.
    native.pump_preview_tasks()
    return int(
        native.query_or_schedule_mesh_preview(
            cache_key,
            norm_path,
            0,
        )
    )


def _try_get_cpp_texture_preview(native: Any, norm_path: str,
                                 texture_settings: Optional[Any]) -> tuple[int, int, int]:
    """Return (tex_id, width, height) via the unified C++ query.

    C++ manages caching / generation counter internally.
    Python just passes a content-stamp hint (mtime combo) for change detection.
    """
    if native is None:
        return (0, 0, 0)

    cache_key = f"tex|{norm_path}"
    authoring = texture_settings is not None
    nearest = False
    srgb = False
    max_size = 2048
    texture_format = "auto"
    texture_type = "default"
    settings_stamp = 0
    if texture_settings is not None:
        filter_mode = getattr(texture_settings, "filter_mode", None)
        mode_name = getattr(filter_mode, "name", "")
        nearest = str(mode_name).upper() == "POINT"
        srgb = bool(getattr(texture_settings, "srgb", False))
        max_size = int(getattr(texture_settings, "max_size", 2048))
        format_value = getattr(texture_settings, "format", None)
        to_string = getattr(format_value, "to_string", None)
        texture_format = str(to_string() if callable(to_string) else "auto")
        type_value = getattr(texture_settings, "texture_type", None)
        texture_type = str(getattr(type_value, "name", "default") or "default").lower()
        settings_values = (
            getattr(getattr(texture_settings, "texture_type", None), "value", 0),
            getattr(filter_mode, "value", 0),
            getattr(getattr(texture_settings, "wrap_mode", None), "value", 0),
            int(bool(getattr(texture_settings, "generate_mipmaps", True))),
            int(srgb),
            max_size,
            int(getattr(texture_settings, "aniso_level", -1)),
            getattr(format_value, "value", 0),
            getattr(getattr(texture_settings, "compression", None), "value", 0),
            getattr(getattr(texture_settings, "compression_quality", None), "value", 0),
        )
        settings_stamp = zlib.crc32("|".join(str(value) for value in settings_values).encode("ascii"))

    # Content stamp: image mtime XOR meta mtime.
    # C++ uses this to detect changes and bump its generation counter.
    image_mtime = _cached_mtime_ns(norm_path)
    meta_mtime = _cached_mtime_ns(f"{norm_path}.meta")
    content_stamp = (image_mtime ^ ((meta_mtime * 2654435761) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    content_stamp ^= (int(settings_stamp) << 32) | int(settings_stamp)

    tex_id, w, h = native.query_or_schedule_texture_preview(
        cache_key, norm_path, int(content_stamp), nearest=bool(nearest), srgb=bool(srgb),
        max_size=max_size, texture_format=texture_format, texture_type=texture_type,
        authoring=authoring, pump=True)
    if authoring:
        _AUTHORING_PREVIEW_KEYS.add(cache_key)
    return (int(tex_id), int(w), int(h))


def _try_get_cpp_material_preview_texture(native: Any, norm_path: str,
                                          material_json: str = "",
                                          file_mtime_hint: int = 0) -> int:
    """Query or schedule a material preview via the unified C++ API.

    C++ manages all caching / change-detection internally.
    Python just passes the content (JSON or mtime hint) and gets back a texture id.
    """
    if native is None:
        return 0

    cache_key = f"mat|{norm_path}"
    authoring = bool(material_json)
    native.pump_preview_tasks()
    tex_id = int(native.query_or_schedule_material_preview(
        cache_key, norm_path, material_json, int(file_mtime_hint), authoring))
    if authoring:
        _AUTHORING_PREVIEW_KEYS.add(cache_key)
    if tex_id == 0:
        native.pump_preview_tasks()
        tex_id = int(native.get_material_preview_texture_id(cache_key) or 0)
    return tex_id


def get_resource_preview_texture_id(panel: Any, file_path: str, preview_size: int = 128,
                                    texture_settings: Optional[Any] = None,
                                    cache_tag: str = "",
                                    material_async: bool = True,
                                    material_json: str = "") -> int:
    """Return ImGui texture ID for a resource path.

    This function only delegates to native C++ preview tasks.
    """
    _ = preview_size
    _ = material_async

    if not file_path:
        return 0

    native = _resolve_native_engine(panel)
    if not native:
        return 0

    norm_path = resolved_path(file_path)
    ext = os.path.splitext(norm_path)[1].lower()

    if "::submat:" in norm_path:
        # Passive read of the shared "mat|" key (mtime=0): the C++ Project panel
        # owns mtime-based change detection. Python and C++ compute mtimes on
        # different epochs, so if both passed a hint the generation would ping-pong
        # and re-render every frame. Live edits temporarily own this same key.
        return _try_get_cpp_material_preview_texture(
            native, norm_path, material_json=material_json, file_mtime_hint=0)

    if "::subtex:" in norm_path or ext in _IMAGE_EXTS:
        tex_id, _, _ = _try_get_cpp_texture_preview(native, norm_path, texture_settings)
        return tex_id

    if ext in _MATERIAL_EXTS:
        # Passive read (mtime=0) of the shared "mat|" key — see note above.
        return _try_get_cpp_material_preview_texture(
            native, norm_path, material_json=material_json, file_mtime_hint=0)

    if "::submesh:" in norm_path or ext in _MODEL_EXTS or ext in _PREFAB_EXTS:
        return _try_get_cpp_mesh_preview(native, norm_path)

    return 0


def render_resource_preview_rect(ctx: Any, panel: Any, file_path: str, width: float, height: float,
                                 preview_size: int = 128, texture_settings: Optional[Any] = None,
                                 preserve_aspect: bool = False, center: bool = False,
                                 cache_tag: str = "") -> bool:
    """Render a resource preview image directly to an ImGui rect."""
    if not file_path:
        return False

    native = _resolve_native_engine(panel)
    if not native:
        return False

    norm_path = resolved_path(file_path)
    ext = os.path.splitext(norm_path)[1].lower()
    tex_id = 0
    src_w = 0
    src_h = 0

    if "::submat:" in norm_path:
        # Passive read of the shared "mat|" key (mtime=0); C++ Project panel owns
        # mtime change detection. Live edits temporarily own this same key.
        tex_id = _try_get_cpp_material_preview_texture(
            native, norm_path, material_json=cache_tag, file_mtime_hint=0)
        if tex_id != 0:
            src_w = 200
            src_h = 200
    elif "::submesh:" in norm_path or ext in _MODEL_EXTS or ext in _PREFAB_EXTS:
        tex_id = _try_get_cpp_mesh_preview(native, norm_path)
        if tex_id == 0:
            return False
        src_w = 256
        src_h = 256
    elif "::subtex:" in norm_path or ext in _IMAGE_EXTS:
        tex_id, src_w, src_h = _try_get_cpp_texture_preview(native, norm_path, texture_settings)
    elif ext in _MATERIAL_EXTS:
        # Passive read (mtime=0) of the shared "mat|" key; C++ Project panel owns
        # mtime change detection. Live edits temporarily own this same key.
        tex_id = _try_get_cpp_material_preview_texture(
            native, norm_path, material_json=cache_tag, file_mtime_hint=0)
        if preserve_aspect:
            src_w = 200
            src_h = 200

    if tex_id == 0:
        return False

    from .dpi import editor_dpi_scale
    _draw_preview_image(ctx, tex_id, width, height, src_w, src_h, preserve_aspect, center,
                        max_scale=editor_dpi_scale(ctx))
    return True


def render_preview_wait(ctx, identity: str, message: str, height: float) -> None:
    """Keep asynchronous preview activity inside its reserved image rectangle."""
    from .editor_modal import render_editor_activity_card
    from .theme import ImGuiWindowFlags

    visible = ctx.begin_child(f"##preview_wait:{identity}", 0.0, float(height), False,
                              ImGuiWindowFlags.NoInputs | ImGuiWindowFlags.NoScrollbar, True)
    try:
        if visible:
            render_editor_activity_card(ctx, message, None, height=18.0)
            ctx.record_semantic_item("status", message, False, "editor.preview_wait", string_value=identity)
    finally:
        ctx.end_child()


def render_preview_placeholder(ctx, file_path: str, icon: str, height: float) -> None:
    """Keep pending previews distinct from failures without querying the renderer again."""
    from infernux.engine.i18n import t
    from .asset_load_errors import AssetLoadErrors
    errors = AssetLoadErrors.instance()
    error = errors.error(file_path) if errors is not None else ""
    if not error:
        render_preview_wait(ctx, file_path, t("asset.preview_rendering"), height)
        return
    ctx.empty_state(f"preview:{file_path}", "warning",
                    t("asset.preview_failed"), t("asset.preview_console"), height)
    if ctx.is_item_hovered():
        ctx.set_tooltip(error)


def render_document_image(ctx: Any, panel: Any, file_path: str, width: float, height: float) -> bool:
    """Display source illustration pixels without game texture import effects."""
    native = _resolve_native_engine(panel)
    if native is None or not file_path:
        return False
    norm_path = resolved_path(file_path)
    texture_id, source_w, source_h = native.query_or_schedule_texture_preview(
        f"document|{norm_path}", norm_path, _cached_mtime_ns(norm_path),
        nearest=False, srgb=True, max_size=65536, texture_format="auto",
        texture_type="ui", authoring=False, pump=True, use_imported_texture=True,
    )
    if not texture_id:
        return False
    _draw_preview_image(ctx, int(texture_id), width, height, int(source_w), int(source_h), True, False)
    return True


def _draw_preview_image(ctx: Any, tex_id: int, width: float, height: float,
                        src_w: int, src_h: int, preserve_aspect: bool, center: bool,
                        *, max_scale: float | None = None) -> None:
    draw_w = float(width)
    draw_h = float(height)

    if preserve_aspect and src_w > 0 and src_h > 0:
        scale = min(float(width) / float(src_w), float(height) / float(src_h))
        if max_scale is not None:
            scale = min(scale, max_scale)
        draw_w = max(1.0, float(src_w) * scale)
        draw_h = max(1.0, float(src_h) * scale)

    if center:
        offset_y = max((float(height) - draw_h) * 0.5, 0.0)
        if offset_y > 0.0:
            ctx.dummy(1.0, offset_y)

        offset_x = max((float(width) - draw_w) * 0.5, 0.0)
        if offset_x > 0.0:
            ctx.set_cursor_pos_x(ctx.get_cursor_pos_x() + offset_x)

    ctx.image(tex_id, draw_w, draw_h)

    if center:
        remaining_y = max(float(height) - draw_h - max((float(height) - draw_h) * 0.5, 0.0), 0.0)
        if remaining_y > 0.0:
            ctx.dummy(1.0, remaining_y)


def invalidate_resource_preview(file_path: str) -> None:
    """Invalidate native preview task/cache entries for one file path."""
    if not file_path:
        return

    norm = resolved_path(file_path)
    from .inspector_support import invalidate_inspector_preview

    invalidate_inspector_preview(norm)
    _invalidate_mtime_cache(norm)
    native = _resolve_native_engine(None)
    if native is None:
        return

    ext = os.path.splitext(norm)[1].lower()
    if ext in _IMAGE_EXTS:
        native.invalidate_texture_preview_task(f"tex|{norm}")
        native.invalidate_texture_preview_task(f"document|{norm}")
    if ext in _MATERIAL_EXTS:
        native.invalidate_material_preview_task(f"mat|{norm}")


def invalidate_live_texture_preview(file_path: str) -> None:
    """Release Inspector ownership of the shared texture preview."""
    if file_path:
        from .inspector_support import invalidate_inspector_preview

        invalidate_inspector_preview(file_path, domain="texture")
    native = _resolve_native_engine(None)
    if native is None or not file_path:
        return
    key = f"tex|{resolved_path(file_path)}"
    native.release_preview_authoring(key)
    _AUTHORING_PREVIEW_KEYS.discard(key)


def invalidate_live_material_preview(file_path: str) -> None:
    """Release Inspector ownership of the shared material preview."""
    if file_path:
        from .inspector_support import invalidate_inspector_preview

        invalidate_inspector_preview(file_path, domain="material")
    native = _resolve_native_engine(None)
    if native is None or not file_path:
        return
    key = f"mat|{resolved_path(file_path)}"
    native.release_preview_authoring(key)
    _AUTHORING_PREVIEW_KEYS.discard(key)


def release_all_preview_authoring() -> None:
    """Return all Inspector-owned previews to passive asset observation."""
    keys = tuple(_AUTHORING_PREVIEW_KEYS)
    if not keys:
        return
    native = _resolve_native_engine(None)
    if native is None:
        _AUTHORING_PREVIEW_KEYS.clear()
        return
    for key in keys:
        native.release_preview_authoring(key)
        _AUTHORING_PREVIEW_KEYS.discard(key)


def invalidate_all_resource_previews() -> None:
    """Flush queued native preview work.

    Native layer currently exposes per-resource invalidation only, so we just
    pump pending tasks to converge queued work.
    """
    native = _resolve_native_engine(None)
    if native is not None:
        native.pump_preview_tasks()
