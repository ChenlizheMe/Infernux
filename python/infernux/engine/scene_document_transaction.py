"""Editor scene transaction wrapper.

The commit algorithm lives in :mod:`runtime_scene_transaction` so packaged
Players never need to import editor Gizmo services. The editor wrapper keeps
the historical public API and publishes its additional scene-view invalidation
after Python registries have been rebuilt.
"""

from __future__ import annotations

import time

from .runtime_scene_transaction import (
    SceneDocumentTransaction as _RuntimeSceneDocumentTransaction,
    SceneDocumentTransactionError,
    SceneDocumentTransactionState,
)


class SceneDocumentTransaction(_RuntimeSceneDocumentTransaction):
    """Complete an editor scene transaction and refresh editor Gizmos."""

    def __init__(self, scene, *, prepare_content=None, after_publish=None, publish_disk_scripts=True, **kwargs):
        self.content_reconciliation_count = 0
        self._publish_disk_scripts = publish_disk_scripts
        self._pending_catalog_guids: set[str] | None = None
        self._disk_script_preflight = None
        if not publish_disk_scripts:
            kwargs.setdefault("prefer_loaded_types", True)

        def finish_content():
            if after_publish is not None:
                after_publish()
            if prepare_content is not None:
                self.content_reconciliation_count = int(bool(prepare_content()))

        super().__init__(scene, after_publish=finish_content, **kwargs)

    def _poll_disk_script_preflight(self, resources, *, bounded):
        if self._disk_script_preflight is None:
            self._disk_script_preflight = resources.iter_prepare_disk_scene_scripts(self._scene, self._document)
        started = time.perf_counter()
        try:
            while True:
                try:
                    pending = next(self._disk_script_preflight)
                except StopIteration as completed:
                    self._disk_script_preflight = None
                    return True, completed.value
                if pending is not None:
                    if bounded:
                        return False, None
                    pending.result()
                if bounded and time.perf_counter() - started >= self._preflight_slice:
                    return False, None
        finally:
            elapsed = (time.perf_counter() - started) * 1000.0
            timings = self._phase_timings_ms
            timings["disk_script_preflight"] = timings.get("disk_script_preflight", 0.0) + elapsed
            timings["disk_script_preflight_max_poll"] = max(
                timings.get("disk_script_preflight_max_poll", 0.0), elapsed)

    def _close_disk_script_preflight(self):
        iterator, self._disk_script_preflight = self._disk_script_preflight, None
        if iterator is not None:
            iterator.close()

    def cancel(self) -> bool:
        cancelled = super().cancel()
        if cancelled:
            self._close_disk_script_preflight()
        return cancelled

    def _waiting_for_scene_catalog(self) -> bool:
        database = self._asset_database
        if not (database.refresh_pending or database._watcher_import_pending or database.model_reimport_pending):
            return False
        if self._pending_catalog_guids is None:
            from infernux.components.registry import get_type_by_identity

            from .component_restore import (
                _collect_scene_document_python_descriptors,
                _decode_python_component_record,
            )

            _, _, scripts = _collect_scene_document_python_descriptors(self._document)
            self._pending_catalog_guids = {guid for guid, _ in self._collect_document_dependencies()}
            identities = {_decode_python_component_record(record, location) for _, location, record in scripts}
            for script_guid, type_guid, _, _, type_name in identities:
                component_type = get_type_by_identity(type_name, script_guid, type_guid)
                if component_type is None or component_type._asset_script_guid_:
                    self._pending_catalog_guids.add(script_guid)
        self._pending_catalog_guids = {
            guid for guid in self._pending_catalog_guids if not database.get_path_from_guid(guid)
        }
        return bool(self._pending_catalog_guids)

    def poll(self, *, admit_assets: bool = False, wait_for_physics: bool = False) -> bool:
        if (
            self.state is SceneDocumentTransactionState.DOCUMENT_READY
            and self._native_engine is not None
            and self._native_engine.has_renderer
            and self._asset_database is not None
        ):
            self._require_owner_thread()
            try:
                if admit_assets:
                    self._asset_database._complete_runtime_artifact_publication()
                elif self._waiting_for_scene_catalog():
                    return False
            except Exception as exc:
                self._fail(exc)
                return True
        if (not self._publish_disk_scripts or self._path is None
                or self.state is not SceneDocumentTransactionState.RESOURCES_READY):
            return super().poll(admit_assets=admit_assets, wait_for_physics=wait_for_physics)

        self._require_owner_thread()
        from infernux.engine.resources_manager import ResourcesManager

        resources = ResourcesManager.instance()
        if resources is None:
            return super().poll(admit_assets=admit_assets, wait_for_physics=wait_for_physics)
        try:
            ready, scripts = self._poll_disk_script_preflight(
                resources, bounded=not admit_assets and bool(getattr(self._native_engine, "has_renderer", False)))
        except Exception as exc:
            self._close_disk_script_preflight()
            self._fail(exc)
            self._error = f"script preflight: {self._error}"
            return True
        if not ready:
            return False
        if scripts is None:
            return super().poll(admit_assets=admit_assets, wait_for_physics=wait_for_physics)

        # Keep the temporarily published schema and the world swap in the
        # same editor safe point. A failed scene restores the old script state.
        self._atomic_script_preflight = True
        try:
            complete = super().poll(admit_assets=admit_assets, wait_for_physics=wait_for_physics)
            if self.state is SceneDocumentTransactionState.READY_TO_COMMIT:
                complete = super().poll(admit_assets=admit_assets, wait_for_physics=True)
            return complete
        finally:
            self._atomic_script_preflight = False
            resources.finish_disk_scene_scripts(scripts, published=self.succeeded)

    def _rebuild_python_registries(self) -> None:
        # Rollback restores the retained native world and its Python owners.
        super()._rebuild_python_registries()
        self._invalidate_editor_projections()

    def _reconcile_resident_python_registries(self) -> None:
        # Successful publication takes this path instead of the rollback-only
        # rebuild hook. A partial registry update still replaces native owners.
        super()._reconcile_resident_python_registries()
        self._invalidate_editor_projections()

    @staticmethod
    def _invalidate_editor_projections() -> None:
        from infernux.gizmos.collector import notify_scene_changed
        from infernux.engine.ui.inspector_snapshot import invalidate_rebuilt_scene

        invalidate_rebuilt_scene()
        notify_scene_changed()


__all__ = [
    "SceneDocumentTransaction",
    "SceneDocumentTransactionError",
    "SceneDocumentTransactionState",
]
