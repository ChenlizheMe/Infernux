"""Scene physics settings in the existing Project asset Inspector."""
from __future__ import annotations

import json
import os

from infernux.engine.interaction import (
    AuthoringAssetSnapshot, AuthoringDocumentController, AuthoringMutationService,
    DocumentActionResult, DocumentActionStatus, DocumentCapability, DocumentKey,
    DocumentKind, DocumentRegistry,
)
from infernux.engine.undo import UndoCommand
from infernux.engine.i18n import t


def _scene_files():
    from infernux.engine.scene_manager import SceneFileManager
    return SceneFileManager.instance()


def _loaded_scene(document_id):
    files = _scene_files()
    return files.scene_for_document(document_id) if files is not None else None


def _backend_name(value):
    if isinstance(value, str):
        if value not in {"cpu", "gpu"}:
            raise ValueError(f"Unknown Scene physics backend: {value}")
        return value
    from infernux.physics import PhysicsBackend
    if not isinstance(value, PhysicsBackend):
        raise ValueError(f"Unknown Scene physics backend: {value}")
    if value == PhysicsBackend.CPU:
        return "cpu"
    if value == PhysicsBackend.GPU:
        return "gpu"
    raise ValueError(f"Unknown Scene physics backend: {value}")


def _read_scene_asset(path):
    from infernux.core.assets import AssetManager
    from infernux.core.document_store import read_document_text_snapshot

    source, file_state = read_document_text_snapshot(path)
    if source is None:
        raise FileNotFoundError(path)
    metadata = AssetManager.require_asset_database().get_meta_by_path(path)
    if (metadata is not None and metadata.has_key("scene_physics_backend")
            and metadata.has_key("scene_resource_references")):
        index = json.loads(metadata.get_string("scene_resource_references"))
        if index["source_fingerprint"] == file_state.content_hash:
            return source, _backend_name(metadata.get_string("scene_physics_backend")), file_state

    # A watcher can deliver the edit before its new import has been published.
    from infernux.engine.scene_authoring import decode_scene_document
    data = json.loads(source.removeprefix("\ufeff"))
    decode_scene_document(data)
    return source, _backend_name(data.get("physics_backend", "cpu")), file_state


def _can_edit(document_id):
    scene = _loaded_scene(document_id)
    if scene is None:
        return True
    files = _scene_files()
    # Includes queued Play/preparation, Play, Pause and scene transactions.
    return bool(scene.physics_backend_writable and files is not None and files._can_replace_scene())


class _SceneAssetDraft:
    """A world-free document model; persistence uses the shared controller."""

    def __init__(self, path, source, backend, file_state):
        self.path = path
        self.document_id = ""
        self._set_source(source, backend, file_state)

    def _set_source(self, source, backend, file_state):
        self._source = source
        self._source_hash = file_state.content_hash
        self.backend = self.saved_backend = backend

    def capture_authoring_snapshot(self):
        return self.backend

    def restore_authoring_snapshot(self, snapshot):
        self.backend = _backend_name(snapshot)

    def current_authoring_content_token(self):
        return f"{self._source_hash:x}/{self.backend}"

    def capture_authoring_save_snapshot(self, target):
        scene = json.loads(self._source.removeprefix("\ufeff"))
        scene["physics_backend"] = self.backend
        return AuthoringAssetSnapshot(
            target, json.dumps(scene, ensure_ascii=False, indent=2) + "\n",
            self.current_authoring_content_token(), os.path.splitext(os.path.basename(target))[0], self.backend,
        )

    def publish_authoring_save_snapshot(self, snapshot):
        from infernux.core.assets import AssetManager

        database = AssetManager.require_asset_database()
        publish = AssetManager.reimport_asset if database.contains_path(snapshot.target_path) else AssetManager.import_asset
        result = publish(snapshot.target_path, database=database)
        if not result:
            return result.error or "Scene asset publication was rejected"
        self.path = snapshot.target_path
        self.saved_backend = snapshot.payload
        return ""

    def discard(self, *, document_id):
        if document_id != self.document_id:
            return False
        self.backend = self.saved_backend
        return True

    def open_document_resource_immediate(self, path):
        from infernux.core.asset_load_reporting import clear_asset_load_error, report_asset_load_error

        try:
            source, backend, file_state = _read_scene_asset(path)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            report_asset_load_error(path, str(error))
            return DocumentActionResult(DocumentActionStatus.FAILED, str(error))
        self.path = path
        self._set_source(source, backend, file_state)
        clear_asset_load_error(path)
        return DocumentActionResult(DocumentActionStatus.APPLIED, durable_file_state=file_state)

    def resource_moved(self, *, document_id, source_path, destination_path, guid):
        if document_id == self.document_id:
            self.path = destination_path

    def capture_document_restore_state(self, document_id):
        return self.path, self._source, self._source_hash, self.backend, self.saved_backend

    def restore_document_restore_state(self, state):
        self.path, self._source, self._source_hash, self.backend, self.saved_backend = state


def _draft(document):
    controller = document.controller
    if not isinstance(controller, AuthoringDocumentController):
        raise RuntimeError("Scene asset has no authoring document")
    model = controller.view
    if not isinstance(model, _SceneAssetDraft):
        raise RuntimeError("Scene asset has another document owner")
    return model


def _read_backend(document):
    scene = _loaded_scene(document.document_id)
    return _backend_name(scene.physics_backend) if scene is not None else _draft(document).backend


class _SetSceneBackend(UndoCommand):
    # AuthoringMutationService's document adapter owns the revision exactly once.
    marks_dirty = False

    def __init__(self, document, old, new):
        super().__init__(t("asset.scene_physics_backend"))
        self._locator = DocumentRegistry.instance().locate(document.document_id)
        self._old, self._new = old, new
        scene = _loaded_scene(document.document_id)
        self._scene_world_id = int(scene.world_id) if scene is not None else 0

    def _apply(self, value):
        document = DocumentRegistry.instance().resolve_locator(self._locator)
        if document is None:
            raise RuntimeError("The selected Scene document is no longer open")
        if not _can_edit(document.document_id):
            raise RuntimeError("Stop Play before changing a loaded Scene physics backend")
        scene = _loaded_scene(document.document_id)
        if scene is not None:
            from infernux.physics import PhysicsBackend
            scene._set_authoring_physics_backend(PhysicsBackend.CPU if value == "cpu" else PhysicsBackend.GPU)
        else:
            _draft(document).backend = value

    def execute(self):
        self._apply(self._new)

    def undo(self):
        self._apply(self._old)


def set_scene_backend(document_id, value):
    """One document-bound action, shared by the field and automation tests."""
    document = DocumentRegistry.instance().require(document_id)
    value = _backend_name(value)
    old = _read_backend(document)
    if old == value:
        return False
    if not _can_edit(document_id):
        return False
    return AuthoringMutationService.require().execute_command(
        document_id, lambda _before, _after: _SetSceneBackend(document, old, value), view_id="inspector",
    )


def inspect_scene_asset(path):
    if path.startswith("scene-document:"):
        document_id = path.removeprefix("scene-document:")
        return DocumentRegistry.instance().require(document_id).key, {}
    from infernux.core.assets import AssetManager
    database = AssetManager.require_asset_database()
    guid = str(database.get_guid_from_path(path) or "")
    if not guid:
        raise ValueError("Scene Inspector requires a registered Scene asset")
    return DocumentKey.asset(DocumentKind.SCENE, guid), {}


def load_scene_asset(path):
    """Open an authoring document on the first edit to an unloaded Scene."""
    key, _ = inspect_scene_asset(path)
    registry = DocumentRegistry.instance()
    document = registry.get_by_key(key)
    if document is None:
        source, backend, file_state = _read_scene_asset(path)
        model = _SceneAssetDraft(path, source, backend, file_state)
        controller = AuthoringDocumentController(model)
        document, _ = registry.open_or_create(
            key, os.path.splitext(os.path.basename(path))[0], resource_path=path,
            capabilities=DocumentCapability.SAVE | DocumentCapability.DISCARD,
            controller=controller, durable_file_state=file_state,
        )
        controller.bind_resource_document(document.document_id)
    return document.document_id, {}


def render_scene_asset(ctx, panel, state):
    from .inspector_utils import field_label, max_label_w, render_compact_section_header
    from infernux.core.assets import AssetManager

    registry = DocumentRegistry.instance()
    document = registry.get(state.document_id)
    path = document.resource_path if document else state.file_path
    title = document.title if document else os.path.splitext(os.path.basename(path))[0]
    ctx.label(f"{t('asset.display_scene')}: {title}")
    if path:
        ctx.label(t("asset.path_label").format(path=path))
    ctx.separator()
    if not render_compact_section_header(ctx, t("asset.scene_physics"), level="primary"):
        return
    if document is None:
        metadata = AssetManager.require_asset_database().get_meta_by_guid(state.settings.identity)
        if metadata is None or not metadata.has_key("scene_physics_backend"):
            ctx.label(t("asset.scene_unavailable"))
            return
        value = _backend_name(metadata.get_string("scene_physics_backend"))
        editable = True
    else:
        value = _read_backend(document)
        editable = _can_edit(document.document_id)
    label = t("asset.scene_physics_backend")
    field_label(ctx, label, max_label_w(ctx, [label]))
    ctx.begin_disabled(not editable)
    try:
        chosen = ctx.combo("##scene_physics_backend", 0 if value == "cpu" else 1, ["CPU", "GPU"])
        ctx.record_semantic_item("combo", label, editable, "asset.scene.physics_backend")
        if editable and chosen in (0, 1):
            desired = "cpu" if chosen == 0 else "gpu"
            if desired != value:
                if document is None:
                    try:
                        document_id, _ = load_scene_asset(path)
                    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                        from infernux.core.asset_load_reporting import report_asset_load_error
                        report_asset_load_error(path, str(error))
                        return
                    document = registry.require(document_id)
                    state.document_id = document_id
                    registry.attach_view(document_id, "inspector")
                set_scene_backend(document.document_id, desired)
    finally:
        ctx.end_disabled()
    ctx.text_wrapped(t("asset.scene_backend_scope"))
    if not editable:
        ctx.text_wrapped(t("asset.scene_backend_stop_play"))
    can_save = (document is not None and document.is_dirty and editable
                and not registry.is_save_pending(document.document_id))
    ctx.begin_disabled(not can_save)
    try:
        if ctx.button(t("asset.scene_save")) and can_save:
            registry.request_save(document.document_id)
        ctx.record_semantic_item("button", t("asset.scene_save"), can_save, "asset.scene.save")
    finally:
        ctx.end_disabled()
