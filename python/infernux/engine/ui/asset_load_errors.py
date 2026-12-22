"""Present failed asset loads without changing their source files."""

from __future__ import annotations

from infernux.debug import Debug, DebugConsole
from infernux.core.asset_load_reporting import (
    clear_asset_load_error,
    publish_asset_load_diagnostic,
    report_asset_load_error,
    set_asset_load_error_presenter,
)
from infernux.engine.path_utils import lexical_path_key
from infernux.engine.i18n import t


class AssetLoadErrors:
    _instance = None

    def __init__(self, database, project_assets):
        self.database = database
        self.project_assets = project_assets
        self.generation = -1
        self.errors = {}
        self._listeners = []
        self._published_errors = ()
        AssetLoadErrors._instance = self
        # Runtime reporters publish through this editor presenter from now on.
        set_asset_load_error_presenter(self)

    @classmethod
    def instance(cls):
        return cls._instance

    def add_listener(self, callback) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _publish_changes(self) -> None:
        current = tuple(sorted((key, str(entry.get("guid", "")), entry["error"])
                               for key, entry in self.errors.items()))
        if current == self._published_errors:
            return
        self._published_errors = current
        for callback in tuple(self._listeners):
            callback()
        try:
            from infernux.host.queries import emit_signal
        except ImportError:
            return
        emit_signal("assets.changed")

    def report(self, path: str, error: str) -> None:
        guid = self.database.get_guid_from_path(path)
        if guid and self.database.get_import_error(guid) != error:
            self.database.report_asset_load_failure(guid, error)
        key = lexical_path_key(path)
        entry = dict(self.errors.get(key, {}))
        entry.update(guid=guid, path=path, error=error)
        self.errors[key] = entry
        self._publish_diagnostic(entry)
        self._publish_changes()

    def clear(self, path: str) -> None:
        """A successful import or deletion ends a path-only failure."""
        key = lexical_path_key(path)
        self.errors.pop(key, None)
        Debug.resolve_diagnostic("asset.import", key)
        self._publish_changes()

    @staticmethod
    def _publish_diagnostic(entry) -> None:
        publish_asset_load_diagnostic(entry["path"], entry["error"])

    def error(self, path: str) -> str:
        # Catalog paths are canonical; Inspector lookups must not resolve them on disk again.
        entry = self.errors.get(lexical_path_key(path))
        return entry["error"] if entry is not None else ""

    def render_recovery(self, ctx, path: str) -> None:
        entry = self.errors.get(lexical_path_key(path))
        if entry is None:
            return
        ctx.text_wrapped(entry["error"])
        path = entry["path"]
        if entry["guid"]:
            ctx.button(f'{t("asset.load_error_retry")}##asset.load_error.retry', lambda: self._retry(path))
        if self.project_assets is not None:
            ctx.button(f'{t("asset.load_error_reveal")}##asset.load_error.reveal',
                       lambda: self.project_assets.reveal(path))
            ctx.button(f'{t("editor.modal.delete")}##asset.load_error.delete',
                       lambda: self.project_assets.request_delete((path,)))

    def _retry(self, path: str) -> None:
        from infernux.core.assets import AssetManager

        AssetManager.reimport_asset(path, database=self.database)
        self.poll()

    def poll(self) -> None:
        generation = self.database.query_generation
        if generation == self.generation:
            return

        from infernux.core.assets import AssetManager
        from infernux.engine.path_utils import path_key

        self.generation = generation
        entries = self.database.get_import_failures()
        errors = {key: entry for key, entry in self.errors.items() if not entry["guid"]}
        errors.update((lexical_path_key(entry["path"]), entry) for entry in entries)
        for entry in DebugConsole.instance().get_diagnostics("asset.import"):
            if entry.diagnostic_key not in errors:
                Debug.resolve_diagnostic("asset.import", entry.diagnostic_key)
        self.errors = errors
        for entry in entries:
            if path_key(entry["path"]) not in AssetManager._shader_refresh_diagnostics:
                self._publish_diagnostic(entry)
        self._publish_changes()


__all__ = [
    "AssetLoadErrors",
    "clear_asset_load_error",
    "report_asset_load_error",
]
