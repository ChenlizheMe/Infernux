"""GUID-owned project font references used by UI text renderers.

Font fields persist an imported asset GUID. The Editor resolves that GUID from
its live database, while Player resolves it directly to the cooked primary
payload in the frozen runtime catalog. A stale ``path_hint`` is never promoted
to a second resource identity.
"""

from __future__ import annotations

import os

from infernux import resources
from infernux.application import Application
from infernux.components.fields import get_raw_field_value
from infernux.core.asset_ref import AssetRefBase, get_asset_type_for_ref
from infernux.core.assets import AssetManager
from infernux.engine.project_context import resolve_runtime_asset_guid

_font_asset_revision = 1
_reported_font_errors = set()
_editor_font_catalog = None
_editor_font_paths: dict[str, str] = {}
_materialized_player_fonts: set[str] = set()


class FontAssetUnavailable(FileNotFoundError):
    def __init__(self, path: str, guid: str, message: str):
        super().__init__(message)
        self.path, self.guid = path, guid


def report_font_asset_error(error: FontAssetUnavailable) -> None:
    key = (_font_asset_revision, error.guid, str(error))
    if key not in _reported_font_errors:
        _reported_font_errors.add(key)
        from infernux.application import Application

        if Application.is_player():
            from infernux.debug import Debug

            Debug.log_error(str(error))
            return
        from infernux.core.asset_load_reporting import report_asset_load_error

        report_asset_load_error(error.path or f"Font GUID {error.guid}", str(error))


def invalidate_ui_font_asset(path: str, native) -> None:
    """Publish a committed Font change without probing files during rendering."""
    global _font_asset_revision
    _reported_font_errors.clear()
    _editor_font_paths.clear()
    _materialized_player_fonts.clear()
    if native is not None and native.has_renderer:
        native.invalidate_ui_font_asset(path)
    _font_asset_revision += 1
    from .ui_render_revision import mark_runtime_ui_dirty

    mark_runtime_ui_dirty()


def _font_reference_guid(reference) -> str:
    if reference is None:
        return ""
    if not isinstance(reference, AssetRefBase):
        raise TypeError("UI font fields require a Font asset reference")
    if get_asset_type_for_ref(reference) != "Font":
        raise TypeError("UI font fields only accept Font assets")
    return str(reference.guid or "").strip()


def ui_font_reference_path(reference) -> str:
    """Resolve one Font reference by GUID through the active asset catalog."""
    guid = _font_reference_guid(reference)
    if not guid:
        return ""

    if Application.is_player():
        # Player managed resources are already identified by GUID. Resolve the
        # cooked payload directly; do not round-trip through a source alias or
        # let ``path_hint`` become a second runtime identity.
        cooked_path = str(resolve_runtime_asset_guid(guid) or "")
        if not cooked_path:
            raise FontAssetUnavailable(
                "", guid, f"Font asset GUID is absent from the Player catalog: {guid}"
            )
        if cooked_path not in _materialized_player_fonts:
            from infernux.engine.platform_player_bootstrap import (
                _materialize_project_files, mounted_project_vfs,
            )
            if mounted_project_vfs(cooked_path) is not None:
                # ImGui's native font loader requires an OS file. Keep GUID
                # identity and materialize only this immutable cooked payload.
                try:
                    _materialize_project_files((cooked_path,))
                except (OSError, RuntimeError) as error:
                    raise FontAssetUnavailable(
                        cooked_path, guid, f"Player font payload is unavailable for GUID {guid}: {error}"
                    ) from error
                _materialized_player_fonts.add(cooked_path)
        return cooked_path

    global _editor_font_catalog
    database = AssetManager.require_asset_database()
    catalog = database, database.query_generation
    if _editor_font_catalog != catalog:
        _editor_font_catalog = catalog
        _editor_font_paths.clear()
    cached = _editor_font_paths.get(guid)
    if cached is not None:
        return cached

    authored_path = str(database.get_path_from_guid(guid) or "").strip()
    if not authored_path:
        raise FontAssetUnavailable("", guid, f"Font asset GUID is unavailable: {guid}")
    if not os.path.isfile(authored_path):
        raise FontAssetUnavailable(authored_path, guid, f"Font asset GUID is unavailable: {guid}")
    _editor_font_paths[guid] = authored_path
    return authored_path


def ui_font_references(component, primary_field: str = "font",
                       fallback_field: str = "fallback_fonts"):
    """Return raw GUID references without triggering eager asset loading."""
    primary = get_raw_field_value(component, primary_field)
    fallbacks = list(get_raw_field_value(component, fallback_field) or ())
    return primary, fallbacks


def ui_font_paths(component, primary_field: str = "font",
                  fallback_field: str = "fallback_fonts") -> tuple[str, list[str]]:
    """Resolve the component's primary and ordered fallback font chain."""
    primary, fallbacks = ui_font_references(
        component, primary_field, fallback_field,
    )
    default_path = str(resources.engine_font_path)
    primary_path = ui_font_reference_path(primary)
    if not primary_path:
        primary_path = default_path
    fallback_paths = [ui_font_reference_path(reference) for reference in fallbacks]
    fallback_paths = [path for path in fallback_paths if path]
    # Authored faces keep their priority; the bundled face covers remaining glyphs.
    if primary_path != default_path and default_path not in fallback_paths:
        fallback_paths.append(default_path)
    return primary_path, fallback_paths


def ui_font_signature(component, primary_field: str = "font",
                      fallback_field: str = "fallback_fonts") -> tuple[int, str, tuple[str, ...]]:
    """Return committed font revision and GUID identities for layout caches."""
    primary, fallbacks = ui_font_references(
        component, primary_field, fallback_field,
    )
    return (
        _font_asset_revision,
        _font_reference_guid(primary),
        tuple(_font_reference_guid(reference) for reference in fallbacks),
    )


__all__ = [
    "ui_font_paths",
    "ui_font_reference_path",
    "ui_font_references",
    "ui_font_signature",
]
