"""
Material Asset Inspector — body renderer for the unified asset inspector.

This module provides ``render_material_body(ctx, panel, state)`` which renders
the material-specific UI sections: shader selection, render settings,
dynamic properties, and auto-save scheduling.

State is managed by the unified ``asset_details_renderer`` module.
"""

from __future__ import annotations

import copy
import json
import os
import time as _time
from types import SimpleNamespace
from typing import Optional

from infernux.lib import InxGUIContext
from infernux.engine.i18n import get_locale, t
from . import inspector_support as _inspector_support
from .asset_execution_layer import AssetAccessMode, get_asset_execution_layer
from .inspector_utils import (
    max_label_w,
    field_label, pretty_field_name,
    render_compact_section_header,
    _render_color_bar,
)
from .theme import Theme, ImGuiCol, ImGuiStyleVar
from . import inspector_shader_utils as shader_utils
from infernux.debug import Debug
from infernux.engine.path_utils import resolved_path
import logging
from ._inspector_references import (
    _project_texture_guid_and_path,
)


_PROFILE_ENABLED = _inspector_support.is_inspector_profile_enabled()


def _profile_start() -> float:
    return _time.perf_counter() if _PROFILE_ENABLED else 0.0


def _record_profile_timing(bucket: str, start_time: float) -> None:
    if _PROFILE_ENABLED:
        _inspector_support.record_inspector_profile_timing(
            bucket, (_time.perf_counter() - start_time) * 1000.0,
        )


def _render_virtualized_material_block(ctx, state, block_key, renderer, empty_result):
    heights = state.extra.setdefault("_material_virtual_block_heights", {})
    cached_height = heights.get(block_key, 0.0)
    visibility_query = getattr(ctx, "is_virtualized_region_visible", None)
    if cached_height > 0.0 and callable(visibility_query) and not visibility_query(cached_height):
        ctx.dummy(0.0, cached_height)
        return empty_result

    start_y = ctx.get_cursor_pos_y()
    try:
        return renderer()
    finally:
        measured_height = max(0.0, ctx.get_cursor_pos_y() - start_y)
        if measured_height > 0.0:
            heights[block_key] = measured_height
        else:
            heights.pop(block_key, None)


def _draw_centered_texture(ctx: InxGUIContext, tex_id: int, width: float, height: float,
                           src_w: int = 200, src_h: int = 200) -> bool:
    """Draw a cached preview texture without touching the preview query path."""
    if tex_id == 0 or width <= 0.0 or height <= 0.0 or src_w <= 0 or src_h <= 0:
        return False

    scale = min(float(width) / float(src_w), float(height) / float(src_h))
    draw_w = max(1.0, float(src_w) * scale)
    draw_h = max(1.0, float(src_h) * scale)

    offset_y = max((float(height) - draw_h) * 0.5, 0.0)
    if offset_y > 0.0:
        ctx.dummy(1.0, offset_y)

    offset_x = max((float(width) - draw_w) * 0.5, 0.0)
    if offset_x > 0.0:
        ctx.set_cursor_pos_x(ctx.get_cursor_pos_x() + offset_x)

    ctx.image(tex_id, draw_w, draw_h)

    remaining_y = max(float(height) - draw_h - offset_y, 0.0)
    if remaining_y > 0.0:
        ctx.dummy(1.0, remaining_y)

    return True


def _query_material_preview_tex(panel, native_mat, mat_data, state, cache_tag, preview_path) -> tuple[int, str]:
    """Resolve the material preview texture and its native cache key.

    The Inspector uses the key to retrieve the current descriptor on later frames.
    """
    from .asset_resource_preview import (
        _resolve_native_engine,
        _try_get_cpp_material_preview_texture,
        get_resource_preview_texture_id,
    )

    embedded = isinstance(preview_path, str) and "::submat:" in preview_path
    json_blob = (cache_tag or "").strip()
    if not json_blob and not embedded:
        try:
            json_blob = state.extra.get("cached_json") or json.dumps(
                mat_data, sort_keys=True, ensure_ascii=False)
        except Exception:
            json_blob = ""

    if embedded and preview_path:
        tex = int(get_resource_preview_texture_id(
            panel, preview_path, material_json="") or 0)
        return tex, f"mat|{resolved_path(preview_path)}"

    native = _resolve_native_engine(panel)
    if native is None:
        return 0, ""

    # Read preview values directly from the native material.
    if native_mat is not None and not embedded and hasattr(native, "query_or_schedule_live_material_preview"):
        guid = (getattr(native_mat, "guid", "") or "").strip()
        path_hint = preview_path or f"inline:{guid or id(native_mat)}"
        key = f"mat|{resolved_path(preview_path)}" if preview_path else f"mat|{path_hint}"
        tex = int(native.query_or_schedule_live_material_preview(
            key, path_hint, native_mat, True) or 0)
        return tex, key

    # Fallback when live native_mat is unavailable:
    if json_blob:
        guid = (getattr(native_mat, "guid", "") or "").strip()
        path_hint = preview_path or f"inline:{guid or id(native_mat)}"
        tex = int(_try_get_cpp_material_preview_texture(
            native, path_hint, material_json=json_blob, file_mtime_hint=0) or 0)
        return tex, f"mat|{path_hint}"

    if not preview_path:
        return 0, ""

    tex = int(get_resource_preview_texture_id(
        panel, preview_path, material_json="") or 0)
    return tex, f"mat|{resolved_path(preview_path)}"


def _is_material_preview_ready(panel, native_key) -> bool:
    """Return true only when the native texture is for the requested content."""
    from .asset_resource_preview import _resolve_native_engine

    native = _resolve_native_engine(panel)
    if native is None:
        return False

    return bool(native.is_material_preview_ready(native_key))


_MATERIAL_LIVE_PREVIEW_INTERVAL_S = 0.066


def _get_cached_material_preview_tex(panel, native_mat, mat_data, state, preview_path) -> int:
    """Cache preview lookups for a stable material.

    While dragging, submit at most once every 66 ms. Submit immediately
    when the drag ends.
    """
    now = _time.monotonic()
    preview_key = (preview_path or "", id(native_mat), native_mat.get_version())
    cached_key = state.extra.get("_material_preview_query_key")
    gesture_active = bool(state.extra.get("_material_gesture_active", False))
    last_submit_at = float(state.extra.get("_material_preview_last_submit_at", 0.0) or 0.0)
    native_key = state.extra.get("_material_preview_native_key") or ""

    if (
        cached_key is not None
        and cached_key != preview_key
        and gesture_active
        and native_key
        and (now - last_submit_at) < _MATERIAL_LIVE_PREVIEW_INTERVAL_S
    ):
        state.extra["_material_preview_deferred"] = True
        try:
            from .asset_resource_preview import _resolve_native_engine

            native = _resolve_native_engine(panel)
            if native is not None:
                native.request_full_speed_frame()
                live_tex = int(native.get_material_preview_texture_id(native_key) or 0)
                if live_tex:
                    return live_tex
        except Exception as exc:
            Debug.log(f"[Suppressed] {type(exc).__name__}: {exc}")

    if cached_key != preview_key or state.extra.pop("_material_preview_deferred", False):
        # Avoid per-frame JSON serialization when C++ zero-JSON live preview is supported
        from .asset_resource_preview import _resolve_native_engine
        _nat = _resolve_native_engine(panel)
        if native_mat is not None and _nat is not None and hasattr(_nat, "query_or_schedule_live_material_preview"):
            state.extra["_material_cache_tag"] = f"live:{id(native_mat)}:{native_mat.get_version()}"
        else:
            state.extra["_material_cache_tag"] = json.dumps(mat_data, sort_keys=True, ensure_ascii=False)
        state.extra["_material_preview_last_submit_at"] = now
    cache_tag = state.extra["_material_cache_tag"]
    cached_ready = bool(state.extra.get("_material_preview_tex_ready", False))
    if cached_key == preview_key and cached_ready and native_key:
        try:
            from .asset_resource_preview import _resolve_native_engine
            native = _resolve_native_engine(panel)
            if native is not None:
                live_tex = int(native.get_material_preview_texture_id(native_key) or 0)
                if live_tex:
                    return live_tex
                # Preview texture was replaced or evicted; fall through and
                # re-query so a fresh render gets scheduled.
        except Exception as exc:
            Debug.log(f"[Suppressed] {type(exc).__name__}: {exc}")

    tex, native_key = _query_material_preview_tex(
        panel, native_mat, mat_data, state, cache_tag, preview_path,
    )
    ready = bool(tex) and _is_material_preview_ready(panel, native_key)
    state.extra["_material_preview_query_key"] = preview_key
    state.extra["_material_preview_native_key"] = native_key
    state.extra["_material_preview_tex_ready"] = ready
    if not ready:
        try:
            from .asset_resource_preview import _resolve_native_engine
            native = _resolve_native_engine(panel)
            if native is not None:
                native.request_full_speed_frame()
        except RuntimeError as exc:
            Debug.log_suppressed("material_preview.request_frame", exc)
    return int(tex or 0)


# ═══════════════════════════════════════════════════════════════════════════
#  Material property renderer (native material type system)
# ═══════════════════════════════════════════════════════════════════════════

def _get_asset_database():
    """Return the AssetManager-owned database for this engine lifetime."""
    from infernux.core.assets import AssetManager

    return AssetManager.require_asset_database()


def _texture_display_name(database, path):
    if "::subtex:" in path:
        metadata = database.get_meta_by_path(path)
        if metadata is not None:
            return metadata.get_string("resource_name")
    return os.path.basename(path)


def _resolve_texture_display(prop):
    """Return display text for a texture property's GUID."""
    tex_guid = prop.get("guid", "")
    if not isinstance(tex_guid, str) or not tex_guid:
        return t("igui.none")
    if tex_guid in {"white", "black", "normal"}:
        return t("igui.none")
    adb = _get_asset_database()
    tex_path = adb.get_path_from_guid(tex_guid)
    if tex_path:
        return _texture_display_name(adb, tex_path)
    return f"{t('material.missing_texture')} ({tex_guid[:8]}...)"


def _render_texture2d_property(ctx, prop, prop_name, wid_prefix, plw,
                              reference_cache=None):
    """Render a canonical GUID-backed Texture2D property. Returns True if changed."""
    changed = False
    tex_guid = str(prop.get("guid", "") or "")
    if isinstance(reference_cache, dict):
        if "database" not in reference_cache:
            reference_cache["database"] = _get_asset_database()
        adb = reference_cache["database"]
        database_generation = getattr(adb, "query_generation", -1)
        cache_key = (id(adb), int(database_generation or 0), tex_guid)
        if reference_cache.get("key") != cache_key:
            builtin = tex_guid in {"white", "black", "normal"}
            tex_path = "" if builtin else (adb.get_path_from_guid(tex_guid) if tex_guid else "")
            reference_cache["key"] = cache_key
            reference_cache["path"] = tex_path or ""
            reference_cache["display"] = (
                t("igui.none") if builtin else _texture_display_name(adb, tex_path) if tex_path else (
                    f"{t('material.missing_texture')} ({tex_guid[:8]}...)"
                    if tex_guid else t("igui.none")
                )
            )
        display = reference_cache["display"]
        texture_path = reference_cache["path"]
    else:
        display = _resolve_texture_display(prop)
        texture_path = ""
    field_label(ctx, prop.get("label", prop_name), plw)

    from .igui import IGUI

    def _assign_texture(payload):
        nonlocal changed
        guid, path = _project_texture_guid_and_path(payload, allow_render_texture=True)
        if not guid:
            logging.getLogger(__name__).warning(
                "Texture must belong to the current project's Assets folder: %s", payload)
            return
        prop["guid"] = guid
        changed = True

    def _on_tex_clear():
        nonlocal changed
        prop["guid"] = ""
        changed = True

    def _texture_path():
        if texture_path:
            return texture_path
        if not tex_guid or tex_guid in {"white", "black", "normal"}:
            return ""
        adb = _get_asset_database()
        return adb.get_path_from_guid(tex_guid) if tex_guid else ""

    IGUI.asset_reference_field(
        ctx,
        f"{wid_prefix}_{prop_name}_tex",
        display, "Texture",
        asset_type="Texture.Sampled",
        clickable=True,
        on_assign=_assign_texture,
        on_clear=_on_tex_clear,
        ping_path=_texture_path() or None,
        has_value=bool(prop.get("guid")),
        reference_value={
            "asset_type": "Texture",
            "guid": str(prop.get("guid", "") or ""),
            "path_hint": texture_path or _texture_path(),
        },
    )
    return changed


def _resolve_texture_slot_state(prop, prop_name, reference_cache=None):
    """Resolve display string and asset path for a Texture2D property."""
    tex_guid = str(prop.get("guid", "") or "")
    if isinstance(reference_cache, dict):
        if "database" not in reference_cache:
            reference_cache["database"] = _get_asset_database()
        adb = reference_cache["database"]
        slot_cache = reference_cache.setdefault("_slots", {}).setdefault(prop_name, {})
        database_generation = getattr(adb, "query_generation", -1)
        cache_key = (id(adb), int(database_generation or 0), tex_guid)
        if slot_cache.get("key") != cache_key:
            builtin = tex_guid in {"white", "black", "normal"}
            tex_path = "" if builtin else (adb.get_path_from_guid(tex_guid) if tex_guid else "")
            slot_cache["key"] = cache_key
            slot_cache["path"] = tex_path or ""
            slot_cache["display"] = (
                t("igui.none") if builtin else _texture_display_name(adb, tex_path) if tex_path else (
                    f"{t('material.missing_texture')} ({tex_guid[:8]}...)"
                    if tex_guid else t("igui.none")
                )
            )
        return tex_guid, slot_cache["display"], slot_cache["path"]
    return tex_guid, _resolve_texture_display(prop), ""


def _resolve_texture_thumbnail_id(tex_guid: str) -> int:
    """Return a live ImGui thumbnail texture ID for an assigned Texture2D GUID."""
    if not tex_guid or tex_guid in {"white", "black", "normal"}:
        return 0
    try:
        from .editor_services import EditorServices

        native = EditorServices.instance().native_engine
        getter = getattr(native, "_get_imported_texture_ui_texture_id", None) if native is not None else None
        if not callable(getter):
            return 0
        tex_id, _ = getter(f"matprop_thumb|{tex_guid}", tex_guid)
        return int(tex_id or 0)
    except Exception:
        return 0


def _render_texture2d_property(ctx, prop, prop_name, wid_prefix, plw,
                               reference_cache=None, compact=False):
    """Render a canonical GUID-backed Texture2D property. Returns True if changed."""
    changed = False
    tex_guid, display, texture_path = _resolve_texture_slot_state(prop, prop_name, reference_cache)
    if not compact:
        field_label(ctx, prop.get("label", prop_name), plw)

    from .igui import IGUI

    def _assign_texture(payload):
        nonlocal changed
        guid, _ = _project_texture_guid_and_path(payload, allow_render_texture=True)
        if not guid:
            logging.getLogger(__name__).warning(
                "Texture must belong to the current project's Assets folder: %s", payload)
            return
        prop["guid"] = guid
        changed = True

    def _on_tex_clear():
        nonlocal changed
        prop["guid"] = ""
        changed = True

    def _texture_path():
        if texture_path:
            return texture_path
        if not tex_guid or tex_guid in {"white", "black", "normal"}:
            return ""
        adb = _get_asset_database()
        return adb.get_path_from_guid(tex_guid) if tex_guid else ""

    kwargs = {
        "on_assign": _assign_texture,
        "on_clear": _on_tex_clear,
        "ping_path": _texture_path() or None,
        "has_value": bool(tex_guid) and tex_guid not in {"white", "black", "normal"},
        "reference_value": {
            "asset_type": "Texture",
            "guid": tex_guid,
            "path_hint": texture_path or _texture_path(),
        },
    }
    if compact:
        IGUI.compact_texture_slot(
            ctx,
            f"{wid_prefix}_{prop_name}_tex",
            display,
            texture_id=_resolve_texture_thumbnail_id(tex_guid),
            clickable=True,
            **kwargs,
        )
    else:
        IGUI.asset_reference_field(
            ctx,
            f"{wid_prefix}_{prop_name}_tex",
            display, "Texture",
            asset_type="Texture.Sampled",
            clickable=True,
            **kwargs,
        )
    return changed


def _is_material_prop_truthy(prop: dict | None) -> bool:
    if not isinstance(prop, dict):
        return False
    ptype = int(prop.get("type", 0))
    if ptype == 6:
        guid = str(prop.get("guid", "") or "")
        return bool(guid) and guid not in {"white", "black", "normal"}
    return bool(prop.get("value", False))


def _matches_condition_value(actual, expected) -> bool:
    if isinstance(expected, (tuple, list)):
        return any(_matches_condition_value(actual, item) for item in expected)
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) == isinstance(expected, bool) and actual == expected
    return actual == expected


def _eval_ui_condition(condition, props: dict) -> bool:
    if condition is None:
        return True
    if isinstance(condition, str):
        negated = condition.startswith("!")
        key = condition[1:] if negated else condition
        truthy = _is_material_prop_truthy(props.get(key))
        return (not truthy) if negated else truthy
    if isinstance(condition, (tuple, list)) and len(condition) == 2:
        key, expected = condition[0], condition[1]
        prop = props.get(key)
        if not isinstance(prop, dict):
            return False
        actual = str(prop.get("guid", "") or "") if int(prop.get("type", 0)) == 6 else prop.get("value")
        return _matches_condition_value(actual, expected)
    return True


def render_material_property(
    ctx, prop_name, prop, ptype, value, plw, wid_prefix="mp", reference_cache=None,
    *, ui=None, render_label=True,
) -> bool:
    """Adapt shader metadata to the same fields used by components and resources."""
    from infernux.components.fields import FieldMetadata, FieldType
    from .field_draw import draw_field_value

    ui = ui if isinstance(ui, dict) else {}
    label = prop.get("label", pretty_field_name(prop_name)) if render_label else ""
    wid = f"##{wid_prefix}_{prop_name}"
    changed = False
    if ptype == 6:
        changed = _render_texture2d_property(ctx, prop, prop_name, wid_prefix, plw,
                                             reference_cache=reference_cache)
    elif ptype in (5, 12):
        size = 3 if ptype == 12 else 4
        values = list(value)
        for row in range(size):
            indices = [column * size + row for column in range(size)]
            before = [values[index] for index in indices]
            metadata = FieldMetadata(prop_name, FieldType.VEC3 if size == 3 else FieldType.VEC4, None)
            row_label = f"{label} [{row + 1}]" if render_label else ""
            after = draw_field_value(ctx, f"{wid}_{row}", row_label, metadata, before, plw)
            after = [getattr(after, axis) for axis in ("x", "y", "z", "w")[:size]] if after is not before else before
            if after != before:
                for index, channel in zip(indices, after):
                    values[index] = channel
                changed = True
        if changed:
            prop["value"] = values
    elif ptype == 3 and bool(ui.get("st", False)):
        vec = [float(c) for c in (value if isinstance(value, (list, tuple)) and len(value) == 4 else (1.0, 1.0, 0.0, 0.0))]
        step = ui.get("step", prop.get("drag_speed"))
        tiling_meta = FieldMetadata(prop_name + "_tiling", FieldType.VEC2, None, drag_speed=step)
        offset_meta = FieldMetadata(prop_name + "_offset", FieldType.VEC2, None, drag_speed=step)
        new_tiling = draw_field_value(ctx, f"{wid}_tiling", "Tiling" if render_label else "", tiling_meta, vec[:2], plw)
        if new_tiling is not vec[:2]:
            nx = float(getattr(new_tiling, "x", new_tiling[0]))
            ny = float(getattr(new_tiling, "y", new_tiling[1]))
            if [nx, ny] != vec[:2]:
                vec[0], vec[1] = nx, ny
                changed = True
        new_offset = draw_field_value(ctx, f"{wid}_offset", "Offset" if render_label else "", offset_meta, vec[2:], plw)
        if new_offset is not vec[2:]:
            ox = float(getattr(new_offset, "x", new_offset[0]))
            oy = float(getattr(new_offset, "y", new_offset[1]))
            if [ox, oy] != vec[2:]:
                vec[2], vec[3] = ox, oy
                changed = True
        if changed:
            prop["value"] = vec
    elif ptype in (4, 11) and isinstance(ui.get("choices"), (list, tuple)) and ui["choices"]:
        choices = [str(item) for item in ui["choices"]]
        current_idx = max(0, min(len(choices) - 1, int(value)))
        if render_label:
            field_label(ctx, label, plw)
        else:
            ctx.set_next_item_width(-1)
        new_idx = int(ctx.combo(wid, current_idx, choices, -1))
        if new_idx != current_idx and 0 <= new_idx < len(choices):
            prop["value"] = new_idx
            changed = True
    elif ptype == 11:
        if render_label:
            field_label(ctx, label, plw)
        else:
            ctx.set_next_item_width(-1)
        updated = int(ctx.input_uint(wid, int(value)))
        if prop.get("range"):
            lo, hi = prop["range"]
            updated = max(int(lo), min(int(hi), updated))
        if updated != value:
            prop["value"] = updated
            changed = True
    else:
        field_types = {0: FieldType.FLOAT, 1: FieldType.VEC2, 2: FieldType.VEC3,
                       3: FieldType.VEC4, 4: FieldType.INT, 7: FieldType.COLOR, 10: FieldType.BOOL}
        field_type = field_types[ptype]
        metadata = FieldMetadata(
            prop_name, field_type, None,
            range=tuple(prop["range"]) if prop.get("range") else None,
            slider=bool(ui.get("slider", prop.get("slider", True))),
            hdr=bool(prop.get("hdr", False)),
            drag_speed=ui.get("step", prop.get("drag_speed")),
        )
        updated = draw_field_value(ctx, wid, label, metadata, value, plw)
        if field_type in (FieldType.VEC2, FieldType.VEC3, FieldType.VEC4):
            count = {FieldType.VEC2: 2, FieldType.VEC3: 3, FieldType.VEC4: 4}[field_type]
            updated = [getattr(updated, name) for name in ("x", "y", "z", "w")[:count]] if updated is not value else value
        if updated != value:
            prop["value"] = updated
            changed = True

    tooltip = ui.get("tooltip")
    if tooltip and ctx.is_item_hovered():
        ctx.set_tooltip(str(tooltip))
    return changed


def _render_inline_material_row(
    ctx, props, host_name, inline_name, ui_map, plw, wid_prefix="mp", reference_cache=None,
) -> tuple[bool, bool, str]:
    """Render a paired ``host + inline`` shader property row.

    Returns ``(changed, requires_deserialize, change_key)``.
    """
    from .dpi import editor_dpi_scale

    host_prop = props[host_name]
    target_prop = props[inline_name]
    host_ptype = int(host_prop.get("type", 0))
    target_ptype = int(target_prop.get("type", 0))
    host_ui = ui_map.get(host_name, {})
    target_ui = ui_map.get(inline_name, {})

    if not _eval_ui_condition(host_ui.get("visible_if"), props):
        return False, False, ""

    dpi = editor_dpi_scale(ctx)
    row_start_x = float(ctx.get_cursor_pos_x())
    indent_px = int(host_ui.get("indent", 0) or 0) * 14.0 * dpi
    val_x = row_start_x + plw

    host_enabled = _eval_ui_condition(host_ui.get("enabled_if"), props)
    host_label = host_prop.get("label", pretty_field_name(host_name))
    host_changed = False
    target_changed = False
    if not host_enabled:
        ctx.begin_disabled(True)
    try:
        if indent_px > 0.0:
            ctx.set_cursor_pos_x(row_start_x + indent_px)
        if host_ptype == 6:
            host_changed = _render_texture2d_property(
                ctx, host_prop, host_name, wid_prefix, 0.0,
                reference_cache=reference_cache, compact=True,
            )
            ctx.same_line(0.0, 4.0 * dpi)
            field_label(ctx, host_label, val_x)
            tooltip = host_ui.get("tooltip")
            if tooltip and ctx.is_item_hovered():
                ctx.set_tooltip(str(tooltip))
        else:
            host_changed = render_material_property(
                ctx, host_name, host_prop, host_ptype, host_prop.get("value"),
                val_x, wid_prefix=wid_prefix, reference_cache=reference_cache, ui=host_ui,
            )

        target_visible = _eval_ui_condition(target_ui.get("visible_if"), props)
        if target_visible:
            if host_ptype != 6:
                ctx.same_line(0.0, 4.0 * dpi)
            target_enabled = _eval_ui_condition(target_ui.get("enabled_if"), props)
            if not target_enabled:
                ctx.begin_disabled(True)
            try:
                target_changed = render_material_property(
                    ctx, inline_name, target_prop, target_ptype, target_prop.get("value"),
                    0.0, wid_prefix=wid_prefix, reference_cache=reference_cache,
                    ui=target_ui, render_label=False,
                )
            finally:
                if not target_enabled:
                    ctx.end_disabled()
        elif host_ptype == 6:
            # Close the trailing SameLine() opened by field_label when no inline widget follows.
            ctx.dummy(0.0, 0.0)
    finally:
        if not host_enabled:
            ctx.end_disabled()

    if host_changed:
        if host_ptype == 6:
            _apply_native_prop(host_name, host_prop.get("guid", ""), host_ptype)
        else:
            _apply_native_prop(host_name, host_prop["value"], host_ptype)
    if target_changed:
        _apply_native_prop(inline_name, target_prop["value"], target_ptype)

    changed = host_changed or target_changed
    requires_deserialize = (host_changed and host_ptype == 6) or (target_changed and target_ptype == 6)
    change_key = f"property.{host_name}" if host_changed else (f"property.{inline_name}" if target_changed else "")
    return changed, requires_deserialize, change_key


_SURFACE_BATCH_SCHEMA = 2

def _shader_value_token(value):
    """Return the durable identity key for a serialized shader reference."""
    if isinstance(value, dict):
        return (
            str(value.get("guid", "") or ""),
            str(value.get("shader_id", "") or ""),
            str(value.get("builtin", "") or ""),
        )
    return (type(value).__name__, str(value or ""))


def _shader_annotation_key(vertex, fragment):
    return (_shader_value_token(vertex), _shader_value_token(fragment),
            shader_utils.get_shader_property_generation(),
            shader_utils.get_shader_property_revision(vertex, ".vert"),
            shader_utils.get_shader_property_revision(fragment, ".frag"))


def _bump_material_schema_revision(state) -> int:
    revision = int(state.extra.get("_material_schema_revision", 0)) + 1
    state.extra["_material_schema_revision"] = revision
    state.extra.pop("_material_property_layout_cache", None)
    state.extra.pop("_material_shader_ui_cache", None)
    return revision


def _get_material_shader_ui_cache(state, vert_ref, frag_ref):
    """Cache dropdown catalogs and stable display/path data per shader revision."""
    generation = int(state.extra.get("_shader_catalog_generation", -1))
    key = (
        generation,
        _shader_value_token(vert_ref),
        _shader_value_token(frag_ref),
    )
    cache = state.extra.get("_material_shader_ui_cache")
    if isinstance(cache, dict) and cache.get("key") == key:
        return cache

    vert_items = shader_utils.get_shader_candidates(".vert", _shader_cache)
    frag_items = shader_utils.get_shader_candidates(".frag", _shader_cache)
    cache = {
        "key": key,
        "vertex_items": vert_items,
        "fragment_items": frag_items,
        "vertex_id": shader_utils.shader_ref_id(vert_ref),
        "fragment_id": shader_utils.shader_ref_id(frag_ref),
        "vertex_display": shader_utils.shader_display_from_value(vert_ref, vert_items),
        "fragment_display": shader_utils.shader_display_from_value(frag_ref, frag_items),
        "vertex_path": _shader_reference_path(vert_ref, ".vert"),
        "fragment_path": _shader_reference_path(frag_ref, ".frag"),
    }
    from infernux.core.assets import AssetManager

    metadata = (AssetManager.require_asset_database().get_meta_by_path(cache["fragment_path"])
                if cache["fragment_path"] else None)
    cache["fragment_domain"] = metadata.get_string("shader_domain") if metadata is not None else "mesh"
    state.extra["_material_shader_ui_cache"] = cache
    return cache


def _build_material_property_groups(prop_names, props, ui_map):
    """Arrange shader properties into ordered sections and inline pairs."""
    visible_set = {
        name for name in prop_names
        if name in props and not bool(ui_map.get(name, {}).get("hidden", False))
    }
    inlined_targets: set[str] = set()
    inline_pairs: dict[str, str] = {}
    for name in prop_names:
        if name not in visible_set:
            continue
        target = ui_map.get(name, {}).get("inline")
        if target and target in visible_set and target != name and target not in inlined_targets:
            inline_pairs[name] = target
            inlined_targets.add(target)

    groups: list[tuple[str | None, list[tuple[str, str | None]]]] = []
    current_section = None
    for name in prop_names:
        if name not in visible_set or name in inlined_targets:
            continue
        section = ui_map.get(name, {}).get("section")
        if section is not None:
            section = str(section).strip() or None
        if section is not None:
            current_section = section
        row = (name, inline_pairs.get(name))
        if groups and groups[-1][0] == current_section:
            groups[-1][1].append(row)
        else:
            groups.append((current_section, [row]))
    return groups


def _get_material_property_layout_cache(ctx, state, mat_data):
    """Cache property order and UI groups; geometry follows the current panel width."""
    locale = get_locale()
    prop_names = tuple(shader_utils.get_material_property_display_order(mat_data))
    ui_map = shader_utils.get_material_property_ui_map(mat_data)
    key = (
        id(ctx),
        locale,
        int(state.extra.get("_material_schema_revision", 0)),
        prop_names,
    )
    cache = state.extra.get("_material_property_layout_cache")
    if isinstance(cache, dict) and cache.get("key") == key:
        return cache

    groups = _build_material_property_groups(prop_names, mat_data.get("properties", {}), ui_map)
    cache = {
        "key": key,
        "property_names": prop_names,
        "ui_map": ui_map,
        "groups": groups,
    }
    state.extra["_material_property_layout_cache"] = cache
    return cache


def _shader_reference_path(value, ext: str) -> str:
    reference = shader_utils.make_shader_reference(value, ext)
    path = str(reference.get("path_hint", "") or "")
    if not path and not reference.get("guid"):
        path = str(shader_utils.get_shader_file_path(
            shader_utils.shader_ref_id(reference), ext,
        ) or "")
    return path


def _surface_batch_cache_is_current(entries) -> bool:
    """Check the Python/native descriptor contract before reusing a plan."""
    if not isinstance(entries, list):
        return False
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            return False
        descriptor = entry[1]
        if not isinstance(descriptor, dict):
            return False
        try:
            property_type = int(descriptor.get("t", -1))
        except (TypeError, ValueError):
            return False
        required_keys = {
            0: ("f",),
            1: ("i",),
            2: ("b",),
            3: ("s",),
            4: ("f", "f2"),
            5: ("f", "f2", "f3"),
            6: ("f", "f2", "f3", "f4"),
            7: ("ei", "en"),
            8: ("f", "f2", "f3", "f4"),
        }.get(property_type)
        if required_keys is None or any(key not in descriptor for key in required_keys):
            return False
    return True


# ═══════════════════════════════════════════════════════════════════════════
# Extracted section renderers (called from render_material_body)
# ═══════════════════════════════════════════════════════════════════════════

def _render_shader_section(ctx, mat_data, state, is_builtin, default_open,
                           layout_cache=None):
    """Render the vertex/fragment shader selection section.

    Returns ``(changed, requires_deserialize, requires_pipeline_refresh, change_key)``.
    """
    changed = False
    requires_deserialize = False
    requires_pipeline_refresh = False
    change_key = ""

    if is_builtin:
        ctx.begin_disabled(True)
    section_t0 = _profile_start()
    section_label = (
        layout_cache["shader_section_label"]
        if isinstance(layout_cache, dict)
        else t("material.shader_section")
    )
    if render_compact_section_header(ctx, section_label, level="secondary",
                                     default_open=default_open):
        shaders = mat_data.setdefault("shaders", {})
        vert_ref = shaders.get("vertex", "")
        frag_ref = shaders.get("fragment", "")
        if isinstance(layout_cache, dict):
            s_lw = layout_cache["shader_label_width"]
        else:
            s_lw = max_label_w(ctx, [t("material.vertex"), t("material.fragment")])
        def _apply_shader(shader_key, new_value, other_key):
            nonlocal changed, requires_deserialize, requires_pipeline_refresh, change_key
            old_val = shaders.get(shader_key, "")
            ext = ".vert" if shader_key == "vertex" else ".frag"
            new_ref = shader_utils.make_shader_reference(new_value, ext)
            if not new_ref["guid"] and not new_ref["shader_id"]:
                return
            shaders[shader_key] = new_ref
            if new_ref != old_val:
                _bump_material_schema_revision(state)
            changed = True
            change_key = f"shader.{shader_key}"
            requires_deserialize = True
            requires_pipeline_refresh = True
            if new_ref != old_val:
                other_ref = shaders.get(other_key, "")
                v, f = (new_ref, other_ref) if shader_key == "vertex" else (other_ref, new_ref)
                shader_utils.sync_all_shader_properties(mat_data, v, f, remove_unknown=True)
                state.extra["shader_sync_key"] = _shader_annotation_key(v, f)

        # Vertex shader
        shader_ui = _get_material_shader_ui_cache(state, vert_ref, frag_ref)
        domain = shader_ui["fragment_domain"]
        producer_geometry = domain in {"particle", "screen_ui", "world_ui"}
        shader_labels = (
            layout_cache["shader_labels"]
            if isinstance(layout_cache, dict)
            else (t("material.vertex"), t("material.fragment"))
        )
        if not producer_geometry:
            field_label(ctx, shader_labels[0], s_lw)
            vert_display = shader_ui["vertex_display"]

            _render_obj_field(
                ctx, "mat_vert", vert_display, "Vert", "SHADER_FILE",
                lambda p: _apply_shader("vertex", p, "fragment"),
                ping_path=shader_ui["vertex_path"] or None,
                has_value=bool(shader_ui["vertex_id"]),
                semantic_id="asset.material.shader.vertex",
            )

        # Fragment shader
        field_label(ctx, shader_labels[1], s_lw)
        frag_display = shader_ui["fragment_display"]

        _render_obj_field(
            ctx, "mat_frag", frag_display, "Frag", "SHADER_FILE",
            lambda p: _apply_shader("fragment", p, "vertex"),
            ping_path=shader_ui["fragment_path"] or None,
            has_value=bool(shader_ui["fragment_id"]),
            semantic_id="asset.material.shader.fragment",
            asset_type="Shader.Particle" if domain == "particle" else "Shader.UI" if producer_geometry else "Shader.Fragment",
        )
    _record_profile_timing("materialShader", section_t0)
    if is_builtin:
        ctx.end_disabled()
    return changed, requires_deserialize, requires_pipeline_refresh, change_key


def _prepare_surface_options_batch(ctx, rs, so_lw, cache=None, *, domain="mesh"):
    """Prepare the reusable native surface plan and its current values.

    The native batch still receives fresh values every frame so controls remain
    fully interactive. Descriptor dictionaries and the native plan only depend
    on the shape of the surface section, the label width, and the context that
    owns the plan, so those objects are reused by inline material inspectors.
    """
    blend_enabled = bool(rs.get("blendEnable", False))
    alpha_clip = bool(rs.get("alphaClipEnabled", False))
    depth_enabled = bool(rs.get("depthTestEnable", True))
    # ``ei`` is part of the native enum descriptor contract even when the
    # current value is refreshed through ``render_property_batch_plan_values``.
    # Keep it on every cached enum descriptor so first-use plan construction
    # and cache reuse have the same complete schema.
    surface_index = 1 if blend_enabled else 0
    cull_index = {0: 0, 1: 1, 2: 2}.get(int(rs.get("cullMode", 2)), 2)
    depth_compare = int(rs.get("depthCompareOp", 1))
    depth_index = depth_compare if depth_enabled else 7
    src = int(rs.get("srcColorBlendFactor", 6))
    dst = int(rs.get("dstColorBlendFactor", 7))
    blend_index = 1 if (src, dst) == (1, 1) else 2 if (src, dst) == (1, 7) else 0
    rq_min, rq_max = (2501, 5000) if blend_enabled else (0, 2500)
    render_queue = max(rq_min, min(int(rs.get("renderQueue", 2000)), rq_max))
    locale = get_locale()
    shape_key = (
        _SURFACE_BATCH_SCHEMA, id(ctx), locale, float(so_lw),
        blend_enabled, alpha_clip, depth_enabled, domain,
    )
    cached_entries = cache.get("entries") if isinstance(cache, dict) else None
    cached_schema_valid = _surface_batch_cache_is_current(cached_entries)
    if (isinstance(cache, dict) and cache.get("shape_key") == shape_key
            and cache.get("context") is ctx and cached_schema_valid
            and cache.get("plan") is not None):
        entries = cache["entries"]
        plan = cache["plan"]
    else:
        entries = []

        def add(key, desc):
            entries.append((key, desc))

        surface_items = [t("material.opaque"), t("material.transparent")]
        add("surface", {"t": 7, "w": "##mat_surface_type", "n": t("material.surface_type"),
                        "ei": surface_index, "en": surface_items,
                        "sid": "asset.material.surface.type"})

        cull_items = [t("material.cull_none"), t("material.cull_front"), t("material.cull_back")]
        add("cull", {"t": 7, "w": "##mat_cull_mode", "n": t("material.cull_mode"),
                     "ei": cull_index, "en": cull_items,
                     "sid": "asset.material.surface.cull"})

        add("depth_write", {"t": 2, "w": "##mat_depth_write", "n": t("material.depth_write"),
                             "b": bool(rs.get("depthWriteEnable", True)), "fl": True,
                             "sid": "asset.material.surface.depth_write"})

        compare_items = [t("material.compare_never"), t("material.compare_less"),
                         t("material.compare_equal"), t("material.compare_less_equal"),
                         t("material.compare_greater"), t("material.compare_not_equal"),
                         t("material.compare_greater_equal"), t("material.compare_always")]
        depth_names = compare_items if depth_enabled else ["Off"] + compare_items[1:]
        add("depth_test", {"t": 7, "w": "##mat_depth_test", "n": t("material.depth_test"),
                            "ei": depth_index, "en": depth_names,
                            "sid": "asset.material.surface.depth_test"})

        if blend_enabled:
            add("blend", {"t": 7, "w": "##mat_blend_mode", "n": t("material.blend_mode"),
                           "ei": blend_index,
                           "en": [t("material.blend_alpha"), t("material.blend_additive"),
                                  t("material.blend_premultiply")],
                           "sid": "asset.material.surface.blend"})

        add("alpha_clip", {"t": 2, "w": "##mat_alpha_clip", "n": t("material.alpha_clip"),
                           "b": alpha_clip, "fl": True,
                           "sid": "asset.material.surface.alpha_clip"})
        if alpha_clip:
            add("alpha_threshold", {"t": 0, "w": "##mat_alpha_threshold", "n": t("material.threshold"),
                                     "f": float(rs.get("alphaClipThreshold", 0.5)),
                                     "mn": 0.0, "mx": 1.0, "sl": True,
                                     "sid": "asset.material.surface.alpha_threshold"})

        add("render_queue", {"t": 1, "w": "##mat_render_queue", "n": t("material.render_queue"),
                             "i": render_queue,
                             "sp": 1.0, "mn": rq_min, "mx": rq_max,
                             "sid": "asset.material.surface.render_queue"})

        if domain in {"screen_ui", "world_ui"}:
            entries = [(key, desc) for key, desc in entries if key in {"alpha_clip", "alpha_threshold"}]

        # The per-document cache owns the native plan.  Keeping a module-level
        # map keyed by ``id(ctx)`` lets a recycled Python object identity reuse
        # a plan compiled from a different descriptor schema.
        plan = ctx.create_property_batch_plan([desc for _, desc in entries])
        if isinstance(cache, dict):
            cache.clear()
            cache.update({
                "shape_key": shape_key,
                "context": ctx,
                "entries": entries,
                "plan": plan,
            })

    depth_op = depth_compare
    cull_idx = cull_index
    blend_idx = blend_index
    rq = render_queue
    value_by_key = {
        "surface": 1 if blend_enabled else 0,
        "cull": cull_idx,
        "depth_write": bool(rs.get("depthWriteEnable", True)),
        "depth_test": depth_op if depth_enabled else 7,
        "blend": blend_idx,
        "alpha_clip": alpha_clip,
        "alpha_threshold": float(rs.get("alphaClipThreshold", 0.5)),
        "render_queue": rq,
    }
    values = [value_by_key[key] for key, _ in entries]
    return entries, plan, values, depth_enabled, depth_op


def _apply_surface_option_changes(changes, entries, rs, mat_data, overrides,
                                  depth_enabled, depth_op):
    change_key = ""
    for raw_index, value in changes.items():
        key = entries[int(raw_index)][0]
        if key == "surface":
            if int(value) == 1:
                rs.update({"blendEnable": True, "srcColorBlendFactor": 6,
                           "dstColorBlendFactor": 7, "colorBlendOp": 0,
                           "srcAlphaBlendFactor": 0, "dstAlphaBlendFactor": 1,
                           "alphaBlendOp": 0, "depthWriteEnable": False,
                           "renderQueue": 3000})
            else:
                rs.update({"blendEnable": False, "depthWriteEnable": True, "renderQueue": 2000})
            overrides |= 0x80 | 0x10 | 0x20 | 0x02 | 0x40
        elif key == "cull":
            rs["cullMode"] = int(value)
            overrides |= 0x01
        elif key == "depth_write":
            rs["depthWriteEnable"] = bool(value)
            overrides |= 0x02
        elif key == "depth_test":
            new_op = int(value)
            if not depth_enabled and new_op > 0:
                rs["depthTestEnable"] = True
                rs["depthCompareOp"] = new_op
                overrides |= 0x04 | 0x08
            elif depth_enabled and new_op != depth_op:
                rs["depthCompareOp"] = new_op
                overrides |= 0x08
        elif key == "blend":
            rs["srcColorBlendFactor"], rs["dstColorBlendFactor"] = {
                0: (6, 7), 1: (1, 1), 2: (1, 7),
            }[int(value)]
            rs["colorBlendOp"] = 0
            overrides |= 0x20
        elif key == "alpha_clip":
            rs["alphaClipEnabled"] = bool(value)
            if value and "alphaClipThreshold" not in rs:
                rs["alphaClipThreshold"] = 0.5
            overrides |= 0x100
        elif key == "alpha_threshold":
            rs["alphaClipThreshold"] = float(value)
            overrides |= 0x100
        elif key == "render_queue":
            rs["renderQueue"] = int(value)
            overrides |= 0x40
        change_key = f"render_state.{key}"

    if change_key:
        mat_data["renderStateOverrides"] = overrides
    return overrides, change_key


def _render_surface_options_batch(ctx, rs, mat_data, overrides, so_lw, cache=None, *, domain="mesh"):
    """Render all steady-state surface controls through one native bridge call."""
    entries, plan, values, depth_enabled, depth_op = _prepare_surface_options_batch(
        ctx, rs, so_lw, cache=cache, domain=domain)
    changes = ctx.render_property_batch_plan_values(plan, values, so_lw)
    return _apply_surface_option_changes(
        changes, entries, rs, mat_data, overrides, depth_enabled, depth_op)


def _render_surface_options_section(ctx, mat_data, is_builtin, default_open,
                                    cache=None, layout_cache=None, *, domain="mesh"):
    """Render surface options (cull, depth, blend, alpha clip, render queue).

    Returns ``(changed, requires_deserialize, requires_pipeline_refresh, change_key)``.
    """
    changed = False
    requires_deserialize = False
    requires_pipeline_refresh = False
    change_key = ""

    if is_builtin:
        ctx.begin_disabled(True)
    section_t0 = _profile_start()
    section_label = (
        layout_cache["surface_section_label"]
        if isinstance(layout_cache, dict)
        else t("material.surface_options")
    )
    if render_compact_section_header(ctx, section_label, level="secondary",
                                     default_open=default_open):
        rs = mat_data.setdefault("renderState", {})
        overrides = int(mat_data.get("renderStateOverrides", 0))

        so_lw = (
            layout_cache["surface_label_width"]
            if isinstance(layout_cache, dict)
            else max_label_w(ctx, [
                t("material.surface_type"), t("material.cull_mode"),
                t("material.depth_write"), t("material.depth_test"),
                t("material.blend_mode"), t("material.alpha_clip"),
                t("material.render_queue"),
            ])
        )

        overrides, change_key = _render_surface_options_batch(
            ctx, rs, mat_data, overrides, so_lw, cache=cache, domain=domain)
        if change_key:
            changed = True
            requires_deserialize = True
            requires_pipeline_refresh = True

    _record_profile_timing("materialSurface", section_t0)
    if is_builtin:
        ctx.end_disabled()
    return changed, requires_deserialize, requires_pipeline_refresh, change_key


def _render_property_rows(ctx, props, rows, ui_map, plw, reference_cache):
    """Render standalone and inline shader property rows; returns (changed, change_key, requires_deserialize)."""
    from .dpi import editor_dpi_scale

    changed = False
    change_key = ""
    requires_deserialize = False
    dpi = editor_dpi_scale(ctx)

    for prop_name, inline_name in rows:
        if inline_name and inline_name in props:
            row_changed, row_deser, row_key = _render_inline_material_row(
                ctx, props, prop_name, inline_name, ui_map, plw, reference_cache=reference_cache,
            )
            if row_changed:
                changed = True
                change_key = row_key
                requires_deserialize |= row_deser
            continue

        ui = ui_map.get(prop_name, {})
        if not _eval_ui_condition(ui.get("visible_if"), props):
            continue
        enabled = _eval_ui_condition(ui.get("enabled_if"), props)
        prop = props[prop_name]
        ptype = int(prop.get("type", 0))
        value = prop.get("value")
        indent_px = int(ui.get("indent", 0) or 0) * 14.0 * dpi
        if not enabled:
            ctx.begin_disabled(True)
        try:
            row_plw = plw
            if indent_px > 0.0:
                start_x = float(ctx.get_cursor_pos_x())
                ctx.set_cursor_pos_x(start_x + indent_px)
                row_plw = start_x + plw
            prop_changed = render_material_property(
                ctx, prop_name, prop, ptype, value, row_plw,
                reference_cache=reference_cache, ui=ui,
            )
        finally:
            if not enabled:
                ctx.end_disabled()

        if prop_changed:
            if ptype == 6:
                _apply_native_prop(prop_name, prop.get("guid", ""), ptype)
            else:
                _apply_native_prop(prop_name, prop["value"], ptype)
            changed = True
            change_key = f"property.{prop_name}"
            if ptype == 6:
                requires_deserialize = True
    return changed, change_key, requires_deserialize


def _render_properties_section(ctx, mat_data, state, is_builtin, default_open):
    """Render material shader properties.

    Returns ``(changed, change_key, requires_deserialize)``.
    """
    changed = False
    change_key = ""
    requires_deserialize = False

    if is_builtin:
        ctx.begin_disabled(True)
    section_t0 = _profile_start()
    layout_cache = _get_material_layout_cache(ctx, state)
    if render_compact_section_header(
            ctx, layout_cache["properties_section_label"], level="secondary",
                                     default_open=default_open):
        props = mat_data.get("properties", {})
        if not props:
            ctx.label(layout_cache["no_properties_label"])
        else:
            prop_layout = _get_material_property_layout_cache(ctx, state, mat_data)
            ui_map = prop_layout["ui_map"]
            groups = prop_layout["groups"]
            plw = ctx.inspector_label_width()
            reference_cache = state.extra.setdefault(
                "_material_texture_reference_cache", {},
            )
            for idx, (sec_name, rows) in enumerate(groups):
                if sec_name:
                    sec_open = sec_name.strip().lower() != "advanced"
                    if not render_compact_section_header(
                        ctx, sec_name, level="tertiary",
                        header_id=f"mat_prop_sec_{idx}_{sec_name}",
                        default_open=sec_open,
                    ):
                        continue
                g_changed, g_key, g_deser = _render_property_rows(
                    ctx, props, rows, ui_map, plw, reference_cache,
                )
                if g_changed:
                    changed = True
                    change_key = g_key
                    requires_deserialize |= g_deser
    _record_profile_timing("materialProperties", section_t0)
    if is_builtin:
        ctx.end_disabled()
    return changed, change_key, requires_deserialize


def _apply_material_changes(panel, state, mat_data, native_mat,
                            requires_deserialize, requires_pipeline_refresh,
                            old_document, change_key, exec_layer):
    """Serialize and save material changes, record undo."""
    del exec_layer
    from infernux.engine.interaction import AuthoringMutationService

    try:
        embedded_path = getattr(state, "file_path", "") or ""
        is_embedded = "::submat:" in embedded_path

        if is_embedded:
            state.extra["cached_json"] = json.dumps(mat_data)
            try:
                state.extra["_applied_version"] = native_mat.get_version()
            except (AttributeError, RuntimeError):
                pass
            return

        controller = getattr(state, "resource_controller", None)
        document_id = str(getattr(state, "document_id", "") or "")
        if controller is None and not document_id and not embedded_path:
            # Runtime material clones intentionally have no durable .mat
            # document. They remain editable in Play Mode, but their changes
            # are memory/GPU-local and must never be queued as asset writes.
            if requires_deserialize:
                if not native_mat.deserialize_document(copy.deepcopy(mat_data)):
                    raise RuntimeError(
                        "transient material live-preview document was rejected"
                    )
            if requires_pipeline_refresh:
                _refresh_pipeline(panel, native_mat)
            state.extra["cached_json"] = json.dumps(mat_data)
            state.extra["cached_data"] = mat_data
            state.extra["_inline_autosave_pending"] = False
            try:
                state.extra["_applied_version"] = native_mat.get_version()
            except (AttributeError, RuntimeError):
                pass
            return

        if not AuthoringMutationService.require().can_record():
            _restore_rejected_material_edit(
                panel, state, native_mat, mat_data, old_document
            )
            raise RuntimeError(
                "Material edit requires an available global Action Journal"
            )
        if controller is None or not document_id:
            raise RuntimeError("Material edit requires a formal Material document")

        # ── Deferred undo ───────────────────────────────────────────
        # During continuous drag (60 fps), calling json.dumps every frame
        # costs ~1-5 ms and is the main source of drag stutter.  Instead,
        # we save the pre-drag JSON once and mark a pending undo commit.
        # The actual json.dumps + record happens in render_material_body
        # on the first frame where changed=False (drag ended).
        # Native memory follows each rendered input frame so previews remain
        # live. The Action Journal receives one document transaction when the
        # gesture ends; intermediate text values are not separate user actions.
        if requires_deserialize:
            if not native_mat.deserialize_document(copy.deepcopy(mat_data)):
                raise RuntimeError("material live-preview document was rejected")
            if requires_pipeline_refresh:
                _refresh_pipeline(panel, native_mat)
        _update_material_edit_session(
            panel,
            state,
            native_mat,
            old_document,
            mat_data,
            change_key,
        )
    except Exception:
        _restore_rejected_material_edit(
            panel, state, native_mat, mat_data, old_document
        )
        raise


def _restore_rejected_material_edit(
    panel,
    state,
    native_mat,
    mat_data,
    old_document,
) -> None:
    """Restore both cached and native material state after a rejected edit."""
    restored = copy.deepcopy(old_document)
    mat_data.clear()
    mat_data.update(restored)
    state.extra["cached_data"] = mat_data
    state.extra["cached_json"] = json.dumps(restored)
    if not native_mat.deserialize_document(restored):
        raise RuntimeError("material rollback document was rejected")
    _refresh_pipeline(panel)
    try:
        state.extra["_applied_version"] = native_mat.get_version()
    except (AttributeError, RuntimeError):
        pass


def _document_before_material_edit(state, mat_data) -> dict:
    """Recover the pre-edit document only on frames that actually changed it."""
    cached_json = state.extra.get("cached_json", "")
    if cached_json:
        try:
            cached_document = json.loads(cached_json)
            if isinstance(cached_document, dict):
                return cached_document
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    return copy.deepcopy(mat_data)


def _material_edit_session_key(state, native_mat) -> str:
    identity = (
        getattr(state, "file_path", "")
        or getattr(native_mat, "file_path", "")
        or getattr(native_mat, "guid", "")
        or str(id(native_mat))
    )
    return f"inspector:material:{identity}"


def _commit_material_edit_session(panel, state, native_mat, session) -> None:
    if callable(getattr(native_mat, "has_preview_overlay", None)) and native_mat.has_preview_overlay():
        native_mat.end_preview_overlay(True)
    old_document = copy.deepcopy(session.initial_value)
    new_document = copy.deepcopy(session.current_value)
    if new_document != old_document:
        controller = getattr(state, "resource_controller", None)
        if controller is None or not getattr(state, "document_id", ""):
            _restore_rejected_material_edit(
                panel, state, native_mat, new_document, old_document
            )
            raise RuntimeError("Material edit requires a formal Material document")
        if not controller.commit_applied_document(
            old_document,
            new_document,
            view_id="inspector",
            edit_key=str(session.metadata.get("edit_key", "")),
            description="Edit Material",
        ):
            _restore_rejected_material_edit(
                panel, state, native_mat, new_document, old_document
            )
            raise RuntimeError("Material document transaction was rejected")

    state.extra["cached_json"] = json.dumps(new_document)
    state.extra["cached_data"] = new_document


def _cancel_material_edit_session(panel, state, native_mat, session) -> None:
    old_document = copy.deepcopy(session.initial_value)
    if callable(getattr(native_mat, "has_preview_overlay", None)) and native_mat.has_preview_overlay():
        native_mat.end_preview_overlay(False)
    elif not native_mat.deserialize_document(old_document):
        raise RuntimeError("material rollback document was rejected")
    cached_data = state.extra.get("cached_data")
    if isinstance(cached_data, dict):
        cached_data.clear()
        cached_data.update(copy.deepcopy(old_document))
    else:
        state.extra["cached_data"] = copy.deepcopy(old_document)
    state.extra["cached_json"] = json.dumps(old_document)
    _refresh_pipeline(panel, native_mat)


def _update_material_edit_session(
    panel,
    state,
    native_mat,
    old_document,
    mat_data,
    change_key,
) -> None:
    from infernux.engine.interaction import ContinuousEditService

    edits = ContinuousEditService.instance()
    session_key = _material_edit_session_key(state, native_mat)
    session = edits.get(session_key)
    if session is not None and session.metadata.get("edit_key", "") != change_key:
        edits.commit(session_key)
        session = None
    if session is None:
        if callable(getattr(native_mat, "begin_preview_overlay", None)) and not native_mat.has_preview_overlay():
            # Push the pre-gesture baseline before recording overlay edits:
            # restore old_document onto the overlay base if native_mat was already mutated this frame.
            current_live = copy.deepcopy(mat_data)
            if native_mat.deserialize_document(copy.deepcopy(old_document)):
                native_mat.begin_preview_overlay()
                native_mat.deserialize_document(current_live)
        session = edits.begin(
            session_key,
            owner_id="inspector",
            document_id=str(getattr(state, "document_id", "") or ""),
            description="Edit Material",
            initial_value=old_document,
            metadata={"edit_key": str(change_key or "")},
            on_commit=lambda item: _commit_material_edit_session(
                panel, state, native_mat, item
            ),
            on_cancel=lambda item: _cancel_material_edit_session(
                panel, state, native_mat, item
            ),
        )
    edits.update(session.key, mat_data)


def _flush_deferred_undo(
    panel,
    state,
    mat_data,
    native_mat,
    *,
    input_active: bool = False,
    force: bool = False,
):
    """Commit the Core-owned material edit session when a gesture ends."""
    del panel, mat_data
    if input_active and not force:
        return
    from infernux.engine.interaction import ContinuousEditService

    edits = ContinuousEditService.instance()
    session_key = _material_edit_session_key(state, native_mat)
    if force:
        edits.commit(session_key)
    else:
        edits.commit_if_idle(session_key, idle_seconds=0.75)


# ═══════════════════════════════════════════════════════════════════════════
# Body renderer (called from asset_details_renderer)
# ═══════════════════════════════════════════════════════════════════════════


def _sync_shader_annotations(mat_data, state):
    """Synchronise shader property annotations into *mat_data*.

    Returns ``(changed, requires_deserialize)`` — True if new/removed
    properties were detected and pushed to the native material.
    """
    shaders = mat_data.get("shaders", {})
    vert_ref = shaders.get("vertex", "")
    frag_ref = shaders.get("fragment", "")
    prop_gen = shader_utils.get_shader_property_generation()
    if state.extra.get("_shader_catalog_generation", -1) != prop_gen:
        state.extra["_shader_catalog_generation"] = prop_gen
        if isinstance(state.extra.get("shader_cache"), dict):
            state.extra["shader_cache"][".vert"] = None
            state.extra["shader_cache"][".frag"] = None
        state.extra.pop("_material_shader_ui_cache", None)
    sync_key = _shader_annotation_key(vert_ref, frag_ref)
    last_sync_key = state.extra.get("shader_sync_key", "")
    last_validation_key = state.extra.get("shader_validation_key", "")
    current_property_names = tuple(sorted(
        str(name) for name in mat_data.get("properties", {}).keys()))
    last_validation_property_names = tuple(
        state.extra.get("shader_validation_property_names", ()))
    needs_validation = (
        sync_key != last_validation_key
        or "_shader_property_order" not in mat_data
        or current_property_names != last_validation_property_names
    )
    missing_shader_props = False
    if needs_validation and (vert_ref or frag_ref):
        current_props = mat_data.get("properties", {})
        expected_shader_props = shader_utils.get_all_shader_property_names(vert_ref, frag_ref)
        missing_shader_props = any(name not in current_props for name in expected_shader_props)
        state.extra["shader_validation_key"] = sync_key
        state.extra["shader_validation_property_names"] = current_property_names

    changed = False
    requires_deserialize = False
    if sync_key != last_sync_key:
        _bump_material_schema_revision(state)
    if (vert_ref or frag_ref) and (sync_key != last_sync_key or missing_shader_props):
        remove = bool(last_sync_key) and last_sync_key[:2] == sync_key[:2]
        state.extra["shader_sync_key"] = sync_key
        old_prop_names = set(mat_data.get("properties", {}).keys())
        shader_utils.sync_all_shader_properties(mat_data, vert_ref, frag_ref,
                                                remove_unknown=remove)
        new_prop_names = set(mat_data.get("properties", {}).keys())
        if new_prop_names != old_prop_names:
            changed = True
            requires_deserialize = True
    return changed, requires_deserialize


def _prepare_shader_annotations(mat_data, state, *, read_only: bool):
    """Synchronize shader metadata without inventing a user edit.

    Defaults and annotations are a view of the current shader. Refreshing that
    view must not create an edit, autosave, GPU rebuild or undo entry, including
    while history is restoring an editable material.
    """
    del read_only
    changed, _ = _sync_shader_annotations(mat_data, state)
    if changed:
        state.extra["cached_data"] = mat_data
        state.extra["cached_json"] = json.dumps(mat_data)
    return False, False


def _get_material_layout_cache(ctx, state):
    """Cache translated labels/widths while keeping locale changes observable."""
    cache = state.extra.setdefault("_material_layout_cache", {})
    key = (id(ctx), get_locale(), round(ctx.inspector_label_width(), 1))
    if cache.get("key") != key:
        shader_labels = (t("material.vertex"), t("material.fragment"))
        surface_labels = (
            t("material.surface_type"), t("material.cull_mode"),
            t("material.depth_write"), t("material.depth_test"),
            t("material.blend_mode"), t("material.alpha_clip"),
            t("material.render_queue"),
        )
        cache.clear()
        cache.update({
            "key": key,
            "shader_labels": shader_labels,
            "surface_labels": surface_labels,
            "shader_section_label": t("material.shader_section"),
            "surface_section_label": t("material.surface_options"),
            "properties_section_label": t("material.properties_section"),
            "no_properties_label": t("material.no_properties"),
            "shader_label_width": max_label_w(ctx, shader_labels),
            "surface_label_width": max_label_w(ctx, surface_labels),
        })
    return cache




def _render_material_preview(ctx, panel, state, mat_data):
    from .dpi import editor_dpi_scale
    from .asset_resource_preview import render_preview_placeholder

    native_mat = state.extra.get("native_mat")
    avail_w = max(1.0, ctx.get_content_region_avail_width())
    preview_size = min(avail_w, 200.0 * editor_dpi_scale(ctx))
    preview_path = getattr(state, "file_path", "")
    if not preview_path and native_mat is not None:
        preview_path = _ensure_material_file_path(panel, native_mat)
    previous_preview_path = state.extra.get("_material_preview_path", "")
    if preview_path != previous_preview_path:
        if previous_preview_path:
            from .asset_resource_preview import invalidate_live_material_preview
            invalidate_live_material_preview(previous_preview_path)
        state.extra["_material_preview_path"] = preview_path
    preview_tex_id = 0
    if preview_path or native_mat is not None:
        preview_tex_id = _get_cached_material_preview_tex(panel, native_mat, mat_data, state, preview_path)
    if not _draw_centered_texture(ctx, preview_tex_id, avail_w, preview_size, 200, 200):
        render_preview_placeholder(ctx, preview_path, "material", preview_size)


def _render_material_top(ctx, panel, state, mat_data, section_readonly,
                         default_open_sections, is_embedded_slot):
    """Render the material shader, surface, and preview controls."""
    changed = False
    requires_deserialize = False
    requires_pipeline_refresh = False
    change_key = ""

    from .dpi import editor_dpi_scale
    wide = ctx.get_content_region_avail_width() >= 640.0 * editor_dpi_scale(ctx)
    did_split = wide and ctx.begin_table("##material_top_split", 2, 0, 0.0)
    if did_split:
        ctx.table_setup_column("##properties", 1 << 3, 0.64, 0)
        ctx.table_setup_column("##preview", 1 << 3, 0.36, 1)
        ctx.table_next_column()
    else:
        _render_material_preview(ctx, panel, state, mat_data)
        ctx.dummy(0, 8 * editor_dpi_scale(ctx))

    layout_cache = _get_material_layout_cache(ctx, state)
    s_ch, s_ds, s_pr, s_ck = _render_shader_section(
        ctx, mat_data, state, section_readonly, default_open_sections,
        layout_cache=layout_cache)
    changed |= s_ch
    requires_deserialize |= s_ds
    requires_pipeline_refresh |= s_pr
    if s_ck:
        change_key = s_ck

    ctx.separator()
    surface_cache = state.extra.setdefault("_material_surface_batch_cache", {})
    shaders = mat_data.get("shaders", {})
    domain = _get_material_shader_ui_cache(state, shaders.get("vertex", ""), shaders.get("fragment", ""))["fragment_domain"]
    so_ch, so_ds, so_pr, so_ck = _render_surface_options_section(
        ctx, mat_data, section_readonly, default_open_sections,
        cache=surface_cache, layout_cache=layout_cache, domain=domain)
    changed |= so_ch
    requires_deserialize |= so_ds
    requires_pipeline_refresh |= so_pr
    if so_ck:
        change_key = so_ck

    if did_split:
        ctx.table_next_column()
        _render_material_preview(ctx, panel, state, mat_data)
        ctx.end_table()
    ctx.separator()
    return (
        changed,
        requires_deserialize,
        requires_pipeline_refresh,
        change_key,
        bool(ctx.is_any_item_active()),
        bool(ctx.is_item_deactivated_after_edit()),
    )


def render_material_body(ctx: InxGUIContext, panel, state):
    """Render a material while guaranteeing balanced ImGui state on errors."""
    native_mat = state.extra["native_mat"]
    is_embedded_slot = "::submat:" in (
        getattr(native_mat, "file_path", "") or getattr(state, "file_path", "") or ""
    )
    pushed_style_vars = 0
    disabled = False
    try:
        ctx.push_style_var_vec2(ImGuiStyleVar.FramePadding, *Theme.INSPECTOR_FRAME_PAD)
        pushed_style_vars += 1
        ctx.push_style_var_vec2(ImGuiStyleVar.ItemSpacing, *Theme.INSPECTOR_ITEM_SPC)
        pushed_style_vars += 1
        if is_embedded_slot:
            ctx.begin_disabled(True)
            disabled = True
        _render_material_body_impl(ctx, panel, state)
    finally:
        try:
            if disabled:
                ctx.end_disabled()
        finally:
            if pushed_style_vars:
                ctx.pop_style_var(pushed_style_vars)


def _render_material_body_impl(ctx: InxGUIContext, panel, state):
    """Render the material-specific inspector body.

    *state* is the ``_State`` object from ``asset_details_renderer``.  Relevant
    fields: ``state.settings`` (Material wrapper), ``state.extra``
    (native_mat, cached_data, shader_cache), ``state.exec_layer``.
    """
    global _native_mat, _cached_data, _shader_cache

    _native_mat = state.extra["native_mat"]
    _cached_data = state.extra["cached_data"]
    _shader_cache = state.extra["shader_cache"]
    exec_layer = state.exec_layer
    mat_data = _cached_data
    is_builtin = bool(getattr(_native_mat, "is_builtin", False) or mat_data.get("builtin", False))
    if is_builtin:
        mat_data["builtin"] = True

    is_embedded_slot = "::submat:" in (
        getattr(_native_mat, "file_path", "") or getattr(state, "file_path", "") or ""
    )
    # Generated and imported materials can be inspected without acquiring an
    # editable asset document. Embedded slots also have an outer disabled scope.
    is_runtime_material = not (
        getattr(_native_mat, "guid", "")
        or getattr(_native_mat, "file_path", "")
        or getattr(state, "file_path", "")
    )
    from infernux.engine.interaction import AuthoringMutationService
    section_readonly = (
        is_builtin or is_embedded_slot or is_runtime_material
        or not AuthoringMutationService.require().can_record()
    )

    default_open_sections = bool(state.extra.get("default_open_sections", True))

    if is_builtin:
        ctx.label(t("material.builtin_locked"))
    elif is_embedded_slot:
        ctx.label(t("material.embedded_model_slot"))

    changed = False
    requires_deserialize = False
    requires_pipeline_refresh = False
    change_key = ""

    # Sync shader annotations (both vertex + fragment properties)
    sync_ch, sync_ds = _prepare_shader_annotations(
        mat_data,
        state,
        read_only=section_readonly,
    )
    changed |= sync_ch
    requires_deserialize |= sync_ds

    # ── Top row: Shader + Surface + live preview ───────────────────────
    # Shader ObjectFields own live ImGui popups. Keep their chrome and popup
    # contents on the shared field call path instead of folding them into the
    # native material-top batch, whose return boundary breaks popup identity.
    # Surface controls remain native-batched inside the shared implementation.
    top_result = _render_material_top(
        ctx, panel, state, mat_data, section_readonly,
        default_open_sections, is_embedded_slot)
    (
        top_changed,
        top_deserialize,
        top_pipeline_refresh,
        top_change_key,
        top_edit_active,
        top_edit_finished,
    ) = top_result
    changed |= top_changed
    requires_deserialize |= top_deserialize
    requires_pipeline_refresh |= top_pipeline_refresh
    if top_change_key:
        change_key = top_change_key

    # ── Properties ─────────────────────────────────────────────────────
    p_ch, p_ck, p_ds = _render_virtualized_material_block(
        ctx, state, "properties",
        lambda: _render_properties_section(
            ctx, mat_data, state, section_readonly, default_open_sections,
        ),
        (False, "", False),
    )
    changed |= p_ch
    requires_deserialize |= p_ds
    if p_ck:
        change_key = p_ck

    ctx.separator()

    input_active_now = bool(
        top_edit_active or ctx.is_any_item_active() or ctx.want_text_input()
    )
    was_active = bool(state.extra.get("_material_gesture_active", False))
    state.extra["_material_gesture_active"] = input_active_now
    gesture_deactivated = bool(
        top_edit_finished
        or ctx.is_item_deactivated_after_edit()
        or (was_active and not input_active_now)
    )

    # ── Auto-save on change ─────────────────────────────────────────────
    if changed:
        state.extra["_inline_autosave_pending"] = True
        old_document = _document_before_material_edit(state, mat_data)
        _apply_material_changes(panel, state, mat_data, _native_mat,
                                requires_deserialize, requires_pipeline_refresh,
                                old_document, change_key, exec_layer)
        if gesture_deactivated:
            _flush_deferred_undo(
                panel, state, mat_data, _native_mat, force=True
            )
        # Mark the native version as "ours" so _refresh_material (called once
        # per frame by asset_details_renderer) can skip the expensive
        # serialize -> json.loads -> merge -> json.dumps round-trip.
        try:
            state.extra["_applied_version"] = _native_mat.get_version()
        except (AttributeError, RuntimeError):
            pass
    else:
        # Drag ended (or no edit this frame) — commit deferred undo snapshot immediately on release.
        _flush_deferred_undo(
            panel,
            state,
            mat_data,
            _native_mat,
            input_active=input_active_now,
            force=gesture_deactivated,
        )

def render_inline_material_body(ctx: InxGUIContext, panel, native_mat, cache_key: str | None = None) -> None:
    """Render a MeshRenderer-linked material using the shared material inspector."""
    if native_mat is None:
        return
    inline_t0 = _profile_start()
    state = _build_inline_state(panel, native_mat)
    ctx.push_id_str(cache_key or f"inline_material_{id(native_mat)}")
    try:
        render_material_body(ctx, panel, state)
    finally:
        ctx.pop_id()
        _record_profile_timing("materialInline", inline_t0)

    # Inline materials don't go through render_asset_inspector's footer,
    # so the debounced save would never be flushed.  Drive it here.
    _inline_layer = getattr(panel, "_inline_material_exec_layer", None)
    if _inline_layer is not None and state.extra.get("_inline_autosave_pending", False):
        if _inline_layer.flush_rw_autosave():
            state.extra["_inline_autosave_pending"] = False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _render_obj_field(ctx: InxGUIContext, fid: str, display: str, type_hint: str,
                      drag_type: str, on_assign,
                      on_clear=None,
                      on_ping=None, ping_path=None, has_value=None,
                      semantic_id: str = "", asset_type: str = "",
                      reference_value=None) -> bool:
    """Simplified object-field renderer accepting drag-drop."""
    from . import inspector_components as comp_ui
    resolved_asset_type = asset_type or type_hint
    return comp_ui.render_asset_reference_field(ctx, fid, display, type_hint,
                                       asset_type=resolved_asset_type,
                                       clickable=True,
                                       accept_drag_type=drag_type,
                                       on_assign=on_assign,
                                       on_clear=on_clear,
                                       on_ping=on_ping,
                                       ping_path=ping_path,
                                       has_value=has_value,
                                       reference_value=(
                                           reference_value
                                           if reference_value is not None
                                           else ({
                                               "asset_type": resolved_asset_type,
                                               "path_hint": str(ping_path or ""),
                                           } if has_value else None)
                                       ),
                                       semantic_id=semantic_id)


def _apply_native_prop(prop_name: str, value, ptype: int):
    """Forward a property change to the C++ material."""
    if not _native_mat:
        return
    if ptype == 6:
        _native_mat.set_texture_guid(prop_name, str(value))
        return
    if ptype in (5, 12):
        size = 3 if ptype == 12 else 4
        value = [[value[column * size + row] for column in range(size)] for row in range(size)]
    _native_mat.set_param(prop_name, value)


class _InlineMaterialExecLayer:
    """Lightweight adapter so inline material editing uses the same autosave path."""

    # The adapter exists for view-local rendering state and may disappear or
    # temporarily fail to resolve the selected slot.  Durable asset writes
    # must therefore use the controller's stable category/path directly.
    view_scoped_persistence = True

    def __init__(self, panel):
        self._panel = panel

    def schedule_rw_save(self, resource_obj):
        file_path = _ensure_material_file_path(self._panel, resource_obj)
        if not file_path:
            return
        current_layer = getattr(self._panel, "_inline_material_exec_layer", None)
        layer = get_asset_execution_layer(
            current_layer,
            "material",
            file_path,
            AssetAccessMode.READ_WRITE_RESOURCE,
            autosave_debounce_sec=0.25,
        )
        self._panel._inline_material_exec_layer = layer
        layer.schedule_rw_save(resource_obj)

    def flush_rw_autosave(self, *, force: bool = False):
        layer = getattr(self._panel, "_inline_material_exec_layer", None)
        if layer is None or layer is self:
            return False
        return layer.flush_rw_autosave(force=force)

    def cancel_rw_autosave(self) -> bool:
        layer = getattr(self._panel, "_inline_material_exec_layer", None)
        if layer is None or layer is self:
            return False
        return bool(layer.cancel_rw_autosave())

    def refresh_binding(self, category: str, file_path: str) -> None:
        del category, file_path


def _build_inline_state(panel, native_mat):
    extra = _get_inline_material_extra(panel, native_mat)
    mat_path = getattr(native_mat, "file_path", "") or ""
    state = extra.get("_inline_state")
    if state is None:
        state = SimpleNamespace(
            extra=extra,
            exec_layer=_InlineMaterialExecLayer(panel),
            file_path=mat_path,
            category="material",
            settings=native_mat,
            resource_controller=None,
            document_id="",
        )
        extra["_inline_state"] = state
    else:
        state.file_path = mat_path
    binding_key = (
        mat_path,
        str(getattr(native_mat, "guid", "") or ""),
        id(state.exec_layer),
    )
    if (mat_path and "::submat:" not in mat_path and not bool(
        getattr(native_mat, "is_builtin", False)
    ) and (
        state.resource_controller is None
        or extra.get("_inline_document_binding_key") != binding_key
    )):
        from infernux.engine.interaction import (
            DocumentKind,
            ensure_editable_resource_document,
        )

        controller = ensure_editable_resource_document(
            category="material",
            document_kind=DocumentKind.MATERIAL,
            file_path=mat_path,
            resource=native_mat,
            guid=str(getattr(native_mat, "guid", "") or ""),
            title=os.path.basename(mat_path),
            view_id="inspector",
            exec_layer=state.exec_layer,
            on_restored=notify_material_document_restored,
            autosave_debounce_sec=0.25,
        )
        state.resource_controller = controller
        state.settings = getattr(controller, "resource", native_mat)
        state.document_id = controller.document_id
        extra["_inline_document_binding_key"] = binding_key
    return state


def _get_inline_material_extra(panel, native_mat) -> dict:
    cache = getattr(panel, "_inline_material_cache", None)
    if cache is None:
        cache = {}
        panel._inline_material_cache = cache

    mat_id = id(native_mat)
    try:
        mat_version = native_mat.get_version()
    except (AttributeError, RuntimeError):
        mat_version = -1

    extra = cache.get(mat_id)
    cache_hit = (extra is not None and (
        mat_version == -1
        or extra.get("mat_version", -1) == mat_version
        or extra.get("_applied_version", -2) == mat_version
    ))
    if cache_hit:
        extra["mat_version"] = mat_version
        return extra

    try:
        fresh = native_mat.serialize_document()
    except (RuntimeError, ValueError, TypeError):
        fresh = {}

    shader_cache = extra.get("shader_cache") if isinstance(extra, dict) else None
    if not isinstance(shader_cache, dict):
        shader_cache = {".vert": None, ".frag": None}

    extra = {
        "native_mat": native_mat,
        "cached_data": fresh,
        "cached_json": json.dumps(fresh),
        "shader_cache": shader_cache,
        "shader_sync_key": extra.get("shader_sync_key", "") if isinstance(extra, dict) else "",
        "mat_version": mat_version,
        "mat_ref": native_mat,
        "default_open_sections": True,
    }
    cache[mat_id] = extra
    return extra


def _refresh_pipeline(panel, native_mat=None):
    """Ask the engine to rebuild the material pipeline."""
    engine = None
    if panel and hasattr(panel, '_get_native_engine'):
        engine = panel._get_native_engine()
    if engine is None:
        try:
            from infernux.engine.ui.editor_services import EditorServices
            svc = EditorServices.instance()
            if svc:
                engine = svc.native_engine
        except Exception as _exc:
            Debug.log(f"[Suppressed] {type(_exc).__name__}: {_exc}")
            pass
    material = native_mat or _native_mat
    if engine and material and hasattr(engine, 'refresh_material_pipeline'):
        engine.refresh_material_pipeline(material)


def notify_material_document_restored(resource) -> None:
    """Publish a restored Material document to rendering and preview views."""
    native_mat = getattr(resource, "native", None) or resource
    _refresh_pipeline(None, native_mat)
    file_path = str(getattr(native_mat, "file_path", "") or "")
    if file_path:
        from .asset_resource_preview import invalidate_live_material_preview

        invalidate_live_material_preview(file_path)


def _ensure_material_file_path(panel, native_mat) -> str:
    """Ensure a native material has a stable file path for autosave/undo replay."""
    if not native_mat:
        return ""
    file_path = getattr(native_mat, "file_path", "") or ""
    if file_path:
        return file_path
    if panel and hasattr(panel, "_ensure_material_file_path"):
        return panel._ensure_material_file_path(native_mat)
    return ""


