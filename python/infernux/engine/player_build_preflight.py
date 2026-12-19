"""Shared publication barrier for standalone Player builds.

Every build entry point hands GameBuilder an immutable snapshot of the
AssetIndex published after pending document writes reach disk.
"""

from __future__ import annotations

import os
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from infernux._source_kinds import is_host_python_source
from infernux.engine.path_utils import resolved_path, same_path


class _EditorPlayerCatalog:
    """Publish a Player snapshot through the editor resource service."""

    def __init__(self, root):
        from infernux.core.assets import AssetManager

        self.result = Future()
        self.stage = "writes"
        self._root = root
        self._refresh = None
        self._inputs = None
        self._script_publication = None
        AssetManager.begin_asset_write_flush()

    def advance(self, database, resources):
        from infernux.core.assets import AssetManager
        from infernux.renderstack.discovery import discover_effect_features

        if self.result.done():
            return
        try:
            if self._refresh is None:
                if not AssetManager.asset_writes_idle() or database.refresh_pending:
                    return
                _require_model_apply_success(database.complete_pending_model_reimport())
                discover_effect_features()
                self._refresh = resources.request_catalog_refresh()
                self.stage = "scan"
                return
            if not self._refresh.done():
                return
            self._refresh.result()
            if self._inputs is None:
                if resources._startup_work_pending():
                    return
                self._inputs = _read_player_catalog(self._root, database)
                paths = self._inputs.reload_paths
                if paths:
                    handler = resources._ensure_event_handler()
                    sources = self._inputs.published_sources(handler)
                    if sources is None:
                        self._script_publication = (handler, handler.begin_script_source_publication(paths))
                        self.stage = "scripts"
                        return
                else:
                    sources = {}
            else:
                handler, publication = self._script_publication
                sources = handler.poll_script_source_publication(publication)
                if sources is None:
                    return
            self.result.set_result(self._inputs.freeze(sources))
        except Exception as error:
            self.result.set_exception(error)

    def cancel(self):
        if self._script_publication is not None:
            handler, publication = self._script_publication
            handler.cancel_script_source_publication(publication)
        self.result.cancel()


def _require_model_apply_success(applied):
    if applied is not None and not applied:
        raise RuntimeError(f"Model Apply failed before export for {applied.path!r}: {applied.error}")


def publish_player_asset_catalog(project_root: str, asset_database: Any) -> dict[str, Any]:
    """Flush authoring writes, rebuild derived products, and snapshot AssetIndex."""

    requested_root = str(project_root or "").strip()
    if not requested_root:
        raise RuntimeError("No project root found")
    root = resolved_path(requested_root)
    if asset_database is None:
        raise RuntimeError("The editor asset database is unavailable")

    from infernux.core.assets import AssetManager
    from infernux.renderstack.discovery import discover_effect_features

    _require_model_apply_success(AssetManager.flush_all_asset_writes(database=asset_database))
    discover_effect_features()
    # A headless/editor worker can arrive here while the initial scan is still
    # pending. Commit that owner-side scan before requesting the build refresh;
    # AssetDatabase intentionally rejects overlapping refresh transactions.
    if bool(getattr(asset_database, "refresh_pending", False)):
        complete = getattr(asset_database, "complete_pending_refresh", None)
        if callable(complete):
            AssetManager._run_catalog_refresh(complete)
    AssetManager._run_catalog_refresh(asset_database.refresh)
    from infernux.engine.resources_manager import ResourcesManager

    manager = ResourcesManager.instance()
    if manager is not None:
        manager._wait_for_startup_idle()
    inputs = _read_player_catalog(root, asset_database)
    if not inputs.reload_paths:
        return inputs.freeze({})
    if manager is not None:
        return inputs.capture(manager._ensure_event_handler())

    from infernux.application import Application
    from infernux.engine.resources_manager import ResourceChangeHandler

    handler = ResourceChangeHandler(Application._current_engine()._engine, project_path=root)
    try:
        # A fresh build host has no live scene instances. Rebuild imported
        # helper subclasses together with their bases, as on first Play.
        return inputs.freeze(handler.publish_script_sources(inputs.reload_paths, rebuild_helpers=True))
    finally:
        handler.cleanup()


def _read_player_catalog(root, asset_database):
    from infernux.particle.artifact import ParticleArtifactRegistry

    try:
        ParticleArtifactRegistry.ensure_project_compiled(root, raise_on_error=True)
    except Exception as exc:
        raise RuntimeError(f"Particle artifact compile failed: {exc}") from exc

    asset_database.flush_derived_index()
    index_path = str(getattr(asset_database, "asset_index_path", "") or "")
    if not index_path or not os.path.isfile(index_path):
        raise RuntimeError(
            "The editor could not publish the current Library/AssetIndex.json"
        )

    from infernux.engine.runtime_artifact_catalog import load_asset_index

    return _PlayerBuildInputs(root, load_asset_index(root), index_path)


class _PlayerBuildInputs:
    """Freeze asset revisions and their owner-published type semantics together."""

    def __init__(self, root, entries, path):
        from infernux.engine.path_utils import relative_path, resolve_project_path
        from infernux.engine.project_context import (
            is_editor_asset_path, is_project_script, is_preload_python_library,
        )
        from infernux.engine.runtime_artifact_catalog import source_fingerprint, source_path_for_entry
        from infernux.engine.script_source import validate_loaded_preload_sources

        self._root, self._entries, self._path = root, entries, path
        self._scripts = {}
        for entry in entries:
            raw = str(entry.get("normalized_path", ""))
            if not is_host_python_source(raw):
                continue
            candidate = resolve_project_path(raw, root)
            if is_project_script(candidate, root) and not is_editor_asset_path(relative_path(candidate, root)):
                source = source_path_for_entry(root, entry)
                source_fingerprint(root, entry)
                self._scripts[source] = entry
        validate_loaded_preload_sources(self._scripts)
        self.reload_paths = tuple(source for source in self._scripts if not is_preload_python_library(source))

    def published_sources(self, handler):
        from infernux.components.script_loader import get_script_error_by_path

        graph = handler.dependency_graph
        sources = {}
        for path in self.reload_paths:
            source = graph.published_source(path)
            if source is None or get_script_error_by_path(path) or source != Path(path).read_bytes():
                return None
            sources[path] = source
        return sources

    def capture(self, handler):
        sources = self.published_sources(handler)
        if sources is None:
            sources = handler.publish_script_sources(self.reload_paths)
        return self.freeze(sources)

    def freeze(self, sources):
        from infernux.engine.player_script_catalog import capture_runtime_type_records
        from infernux.engine.runtime_artifact_catalog import source_fingerprint
        from infernux.engine.script_source import validate_loaded_preload_sources

        types = capture_runtime_type_records(self._root, self._scripts.values(), sources)
        for entry in self._scripts.values():
            source_fingerprint(self._root, entry)
        validate_loaded_preload_sources(self._scripts)
        return {"path": self._path, "entries": self._entries, "runtime_type_records": types}


def publish_player_asset_catalog_for_host(project_root: str) -> dict[str, Any]:
    """Publish a current catalog from either the active Editor or a headless host."""

    root = resolved_path(project_root)
    from infernux.lib import AssetRegistry

    active_database = AssetRegistry.instance().get_asset_database()
    if active_database is not None:
        active_root = str(getattr(active_database, "project_root", "") or "")
        if active_root and same_path(active_root, root):
            if active_database.is_owner_thread():
                return publish_player_asset_catalog(root, active_database)
            from infernux.host.commands import MainThreadCommandQueue

            def request_catalog():
                from infernux.engine.resources_manager import ResourcesManager

                manager = ResourcesManager.instance()
                if manager is None:
                    return publish_player_asset_catalog(root, active_database)
                return manager.request_player_asset_catalog().result

            return MainThreadCommandQueue.instance().run_sync(
                "player.build.publish_asset_catalog",
                request_catalog,
                timeout_ms=600000,
                await_completion=True,
            )
        if active_root:
            raise RuntimeError(
                "The active AssetDatabase belongs to another project; run this build "
                "in an isolated headless process"
            )

    from infernux.engine.engine import Engine
    from infernux.engine.library_sync import sync_resources
    from infernux.lib import LogLevel, RuntimeMode
    from infernux.resources import activate_library

    # Use the same built-in source identities as graphical Editor startup.
    sync_resources(root)
    activate_library(root)
    engine = Engine(LogLevel.Info, mode=RuntimeMode.Headless)
    try:
        engine.init_headless(root)
        return publish_player_asset_catalog(root, engine.get_asset_database())
    finally:
        engine.exit()


__all__ = [
    "publish_player_asset_catalog",
    "publish_player_asset_catalog_for_host",
]
