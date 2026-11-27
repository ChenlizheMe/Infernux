"""
Scene file management for infernux.

Handles:
- Tracking the current scene file path (.scene)
- Saving / loading scene files (delegates to C++ Scene::SaveToFile / LoadFromFile)
- Python component serialization during save, recreation during load
- Remembering last opened scene per project (EditorSettings.json)
- Default scene fallback when a scene file is missing
- File-dialog for "Save As" when the scene has no file yet
- Enforcing that scenes must be saved under Assets/

The C++ layer already provides ``Scene.serialize / deserialize / save_to_file /
load_from_file`` and ``PendingPyComponent`` for Python component recreation.
This module orchestrates those primitives into a complete workflow.
"""

import os
from infernux.engine.path_utils import resolved_path
import json
from dataclasses import dataclass
from typing import Any, Optional, Callable

from infernux.debug import Debug
from infernux.engine.project_context import get_project_root


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCENE_EXTENSION = ".scene"
EDITOR_SETTINGS_FILE = "EditorSettings.json"
LAST_OPENED_SCENE_GUID_KEY = "lastOpenedSceneGuid"
DEFAULT_SCENE_NAME = "Untitled Scene"
DEFAULT_SCENE_FILE_BASE = "UntitledScene"
PREFAB_MODE_SCENE_NAME = "__PrefabMode__"
PREFAB_RESTORE_SCENE_NAME = "__PrefabRestore__"


class _SceneRestoreSnapshot:
    __slots__ = (
        "locator",
        "_document",
        "_native_snapshot",
        "resource_path",
        "title",
        "revision",
        "saved_revision",
    )

    def __init__(
        self,
        locator: Any,
        document: Any,
        resource_path: str,
        title: str,
        revision: int,
        saved_revision: int,
    ) -> None:
        self.locator = locator
        if isinstance(document, dict) or document is None:
            self._document = document
            self._native_snapshot = None
        else:
            self._document = None
            self._native_snapshot = document
        self.resource_path = resource_path
        self.title = title
        self.revision = revision
        self.saved_revision = saved_revision

    @property
    def document(self) -> Optional[dict]:
        if self._document is None and self._native_snapshot is not None:
            to_dict = getattr(self._native_snapshot, "_to_dict", None)
            if callable(to_dict):
                self._document = to_dict()
        return self._document

    def transaction_document(self) -> Any:
        return self._native_snapshot if self._native_snapshot is not None else self._document


@dataclass(slots=True)
class _LoadedSceneDocument:
    """Authoring identity for one native Scene resident in the Editor."""

    scene: Any
    asset_guid: str
    resource_path: str
    document_id: str


def _empty_scene_document(name: str) -> dict:
    return {
        "name": name,
        "isPlaying": False,
        "objects": [],
    }


def _get_scene_root_objects(scene):
    if scene is None:
        return []
    return scene.get_root_objects()


# ---------------------------------------------------------------------------
# Local editor navigation and camera state (Library/EditorSettings.json)
# ---------------------------------------------------------------------------

def _settings_path() -> Optional[str]:
    root = _effective_project_root()
    if not root:
        return None
    return os.path.join(root, "Library", EDITOR_SETTINGS_FILE)


def _effective_project_root() -> Optional[str]:
    """Best-effort project-root resolution for editor/runtime edge cases."""
    root = get_project_root()
    if root and os.path.isdir(root):
        return root

    try:
        from infernux.engine.ui.editor_services import EditorServices
        services = EditorServices.instance()
        if services and services.project_path and os.path.isdir(services.project_path):
            return resolved_path(services.project_path)
    except Exception as exc:
        Debug.log_suppressed("scene_manager._effective_project_root.editor_services", exc)

    cwd = os.getcwd()
    if os.path.isdir(os.path.join(cwd, "Assets")):
        return cwd
    return None


def _load_editor_settings() -> dict:
    path = _settings_path()
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError, ValueError):
        return {}


def _save_editor_settings(settings: dict):
    path = _settings_path()
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from infernux.core.document_store import write_document_text
    write_document_text(path, json.dumps(settings, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# SceneFileManager  — the main public API
# ---------------------------------------------------------------------------

from ._scene_prefab import ScenePrefabMixin
from ._scene_save import SceneSaveMixin


class SceneFileManager(ScenePrefabMixin, SceneSaveMixin):
    """Manages the mapping between the active C++ Scene and its file on disk.

    Typical usage (wired in ``release_engine``):

        sfm = SceneFileManager()
        # at startup:
        sfm.load_last_scene_or_default()
        # on Ctrl+S:
        sfm.save_current_scene()
        # on double-click a .scene in Project panel:
        sfm.open_scene(path)
    """

    _instance: Optional["SceneFileManager"] = None

    def __init__(self):
        SceneFileManager._instance = self
        self._current_scene_path: Optional[str] = None
        self._scene_document_id: str = ""
        self._previous_scene_document_id: str = ""
        self._on_scene_changed: Optional[Callable[[], None]] = None
        self._save_as_ticket_id: str = ""
        # Automation receives an editor modal it can address semantically;
        # desktop users receive the platform-native Save As dialog.
        self._save_as_popup_open: bool = False
        self._save_as_popup_requested: bool = False
        self._save_as_focus_name: bool = False
        self._save_as_agent_modal: bool = False
        self._save_as_native_dialog_pending: bool = False
        self._save_as_folder: str = "Assets"
        self._save_as_name: str = ""
        self._save_as_error: str = ""
        self._save_as_modal_service = None
        self._asset_database = None  # Set via set_asset_database()
        self._published_prefab_sources: dict[str, dict] = {}
        self._engine = None  # set via set_engine()

        # Deferred scene loading — actual load runs on the NEXT frame so
        # the scene view has one frame to stop rendering old 3D content,
        # preventing in-flight GPU resources from being destroyed mid-use.
        self._deferred_load_path: Optional[str] = None   # non-None → load pending
        # Additive scene opens use the same owner-safe transaction path as
        # regular scene replacement.  Never mutate the native SceneManager
        # from a drag/drop command while a frame is active.
        self._deferred_additive_guid: Optional[str] = None
        self._deferred_additive_record_history: bool = False
        self._deferred_unload_world_id: Optional[int] = None
        self._deferred_new_scene: bool = False            # True → new scene pending
        self._deferred_exit_prefab: bool = False           # True → exit prefab mode task pending
        self._post_prefab_exit_callback: Optional[Callable[[], None]] = None
        self._scene_transaction = None
        self._scene_transaction_path: Optional[str] = None
        self._additive_scene_transaction = None
        self._additive_scene_transaction_path: Optional[str] = None
        self._additive_scene_transaction_guid: Optional[str] = None
        self._last_scene_load = {"status": "idle", "path": "", "error": ""}
        self._last_loaded_file_state = None
        self._pending_external_reloads: dict[str, bool] = {}
        self._scene_restore_snapshots: dict[str, _SceneRestoreSnapshot] = {}
        self._pending_scene_before_context = None
        self._loaded_scene_documents: dict[int, _LoadedSceneDocument] = {}

        # True while _do_open_scene / _do_new_scene is running.
        # Prevents stacking deferred loads from rapid user clicks.
        self._load_in_progress: bool = False

        # Guard against repeated request_close() calls while the shared
        # document close transaction is active.
        self._close_in_progress: bool = False
        self._close_on_confirmed: Optional[Callable[[], None]] = None

        # Prefab Mode state
        self.is_prefab_mode = False
        self.prefab_mode_guid = ""
        self.prefab_mode_path = None
        self.prefab_envelope = {}
        self._prefab_variant_overrides = []
        self._prefab_mode_scene = None
        self._prefab_entry_document = None
        self._previous_scene_path = None
        self._previous_scene_document = None
        self._previous_scene = None
        self._replace_scene_document(
            kind="scene",
            resource_path="",
            title=DEFAULT_SCENE_NAME,
            dirty=False,
        )

    @classmethod
    def instance(cls) -> Optional["SceneFileManager"]:
        return cls._instance

    def set_asset_database(self, asset_db):
        """Set the AssetDatabase for GUID→path resolution during scene load."""
        if self._asset_database is not asset_db:
            self._published_prefab_sources.clear()
        self._asset_database = asset_db
        if self._current_scene_path and self._scene_document_id:
            from infernux.engine.interaction import (
                DocumentIdentityKind,
                DocumentRegistry,
            )

            key = self._document_key("scene", self._current_scene_path)
            if key.identity_kind is DocumentIdentityKind.ASSET_GUID:
                DocumentRegistry.instance().rekey(
                    self._scene_document_id,
                    key,
                    resource_path=self._current_scene_path,
                )

    def set_engine(self, engine):
        """Set the native Infernux reference (for close-request handling)."""
        self._engine = engine

    def _native_engine_for_close(self):
        """Return native engine for close confirmation, with service fallback."""
        if self._engine is not None:
            return self._engine
        try:
            from infernux.engine.ui.editor_services import EditorServices
            services = EditorServices.instance()
            native = services.native_engine if services else None
            if native is not None:
                self._engine = native
            return native
        except Exception as exc:
            Debug.log_suppressed("SceneFileManager._native_engine_for_close.editor_services", exc)
            return None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def current_scene_path(self) -> Optional[str]:
        return self._current_scene_path

    @property
    def document_id(self) -> str:
        return self._scene_document_id

    def owns_document(self, document_id: str) -> bool:
        """Return whether this manager owns a resident or suspended scene document."""
        identifier = str(document_id or "")
        return bool(
            identifier
            and (
                identifier in {self._scene_document_id, self._previous_scene_document_id}
                or any(
                    binding.document_id == identifier
                    for binding in self._loaded_scene_documents.values()
                )
            )
        )

    @staticmethod
    def _world_id(scene_or_world_id) -> int:
        if isinstance(scene_or_world_id, int) and not isinstance(scene_or_world_id, bool):
            return int(scene_or_world_id)
        return int(getattr(scene_or_world_id, "world_id", 0) or 0)

    def document_id_for_scene(self, scene_or_world_id) -> str:
        if self.is_prefab_mode and self._prefab_mode_scene is not None:
            if self._world_id(scene_or_world_id) == self._world_id(self._prefab_mode_scene):
                return self.document_id
        binding = self._loaded_scene_documents.get(self._world_id(scene_or_world_id))
        return binding.document_id if binding is not None else ""

    def scene_for_document(self, document_id: str):
        identifier = str(document_id or "")
        if self.is_prefab_mode and identifier == self.document_id:
            return self._prefab_mode_scene
        for binding in self._loaded_scene_documents.values():
            if binding.document_id == identifier:
                return binding.scene
        return None

    def _binding_for_document(self, document_id: str) -> Optional[_LoadedSceneDocument]:
        identifier = str(document_id or "")
        for binding in self._loaded_scene_documents.values():
            if binding.document_id == identifier:
                return binding
        return None

    def _scene_asset_from_path(self, resource_path: str) -> tuple[str, str]:
        """Resolve a user-facing Scene path into its registered asset identity."""
        path = resolved_path(resource_path) if resource_path else ""
        database = self._asset_database
        get_guid = getattr(database, "get_guid_from_path", None)
        get_path = getattr(database, "get_path_from_guid", None)
        if not path or not callable(get_guid) or not callable(get_path):
            return "", ""
        guid = str(get_guid(path) or "").strip().casefold()
        if not guid:
            return "", ""
        current_path = str(get_path(guid) or "").strip()
        if not current_path:
            return "", ""
        return guid, resolved_path(current_path)

    def _scene_path_for_guid(self, asset_guid: str) -> str:
        resolver = getattr(self._asset_database, "get_path_from_guid", None)
        if not callable(resolver):
            return ""
        identity = str(asset_guid or "").strip().casefold()
        path = str(resolver(identity) or "").strip() if identity else ""
        return resolved_path(path) if path else ""

    def _binding_for_scene_guid(self, asset_guid: str) -> Optional[_LoadedSceneDocument]:
        identity = str(asset_guid or "").strip().casefold()
        if not identity:
            return None
        return next(
            (
                binding
                for binding in self._loaded_scene_documents.values()
                if binding.asset_guid.casefold() == identity
            ),
            None,
        )

    def register_loaded_scene(
        self,
        scene,
        resource_path: str,
        *,
        dirty: bool = False,
    ) -> str:
        """Bind one additive native Scene to its own editor document."""
        world_id = self._world_id(scene)
        if world_id <= 0:
            raise ValueError("loaded Scene requires a stable World identity")
        path = resolved_path(resource_path) if resource_path else ""
        asset_guid, canonical_path = self._scene_asset_from_path(path)
        if asset_guid:
            path = canonical_path
        existing = self._loaded_scene_documents.get(world_id)
        if existing is not None:
            if asset_guid and existing.asset_guid and asset_guid != existing.asset_guid:
                raise RuntimeError("loaded Scene is already bound to another resource")
            return existing.document_id
        duplicate = self._binding_for_scene_guid(asset_guid)
        if duplicate is not None:
            raise RuntimeError("Scene asset is already resident in another World")

        from infernux.engine.interaction import DocumentCapability, DocumentRegistry

        title = (
            os.path.splitext(os.path.basename(path))[0]
            if path
            else str(getattr(scene, "name", DEFAULT_SCENE_NAME) or DEFAULT_SCENE_NAME)
        )
        document, _created = DocumentRegistry.instance().open_or_create(
            self._document_key("scene", path),
            title,
            resource_path=path,
            revision=1 if dirty else 0,
            saved_revision=0,
            capabilities=(
                DocumentCapability.SAVE
                | DocumentCapability.SAVE_AS
                | DocumentCapability.DISCARD
            ),
            controller=self,
        )
        self._loaded_scene_documents[world_id] = _LoadedSceneDocument(
            scene=scene,
            asset_guid=asset_guid,
            resource_path=path,
            document_id=document.document_id,
        )
        return document.document_id

    def restore_loaded_scene_bindings(self, bindings) -> None:
        """Replace transient Play bindings with the authored scene set.

        A runtime ``Single`` load can destroy additive native Scenes while the
        Editor documents intentionally stay alive.  Stop Mode recreates those
        Scenes, then publishes the complete Scene-to-document mapping here in
        one operation so no destroyed native pointer remains addressable.
        """
        from infernux.engine.interaction import DocumentRegistry

        restored: dict[int, _LoadedSceneDocument] = {}
        document_ids: set[str] = set()
        registry = DocumentRegistry.instance()
        for scene, resource_path, document_id in tuple(bindings):
            world_id = self._world_id(scene)
            identifier = str(document_id or "")
            if world_id <= 0:
                raise ValueError("restored Scene requires a stable World identity")
            if not identifier:
                raise ValueError("restored Scene requires an editor document identity")
            if world_id in restored:
                raise RuntimeError("two restored Scenes share one World identity")
            if identifier in document_ids:
                raise RuntimeError("two restored Scenes share one editor document")
            document = registry.require(identifier)
            from infernux.engine.interaction import DocumentIdentityKind
            asset_guid = (
                document.key.identity
                if document.key.identity_kind is DocumentIdentityKind.ASSET_GUID
                else ""
            )
            path = (
                self._scene_path_for_guid(asset_guid)
                if asset_guid
                else resolved_path(resource_path) if resource_path else ""
            )
            if asset_guid and not path:
                raise RuntimeError("restored Scene asset GUID is no longer registered")
            if asset_guid and any(
                binding.asset_guid == asset_guid for binding in restored.values()
            ):
                raise RuntimeError("two restored Scenes share one asset GUID")
            restored[world_id] = _LoadedSceneDocument(
                scene=scene,
                asset_guid=asset_guid,
                resource_path=path,
                document_id=identifier,
            )
            document_ids.add(identifier)
        self._loaded_scene_documents = restored

    def activate_loaded_scene(self, scene_or_world_id) -> bool:
        """Make one resident Scene and its authoring document active together."""
        world_id = self._world_id(scene_or_world_id)
        binding = self._loaded_scene_documents.get(world_id)
        if binding is None:
            return False
        from infernux.lib import SceneManager

        SceneManager.instance().set_active_scene(binding.scene)
        self._current_scene_path = binding.resource_path or None
        self._scene_document_id = binding.document_id
        try:
            from infernux.engine.interaction import FocusService

            focus = FocusService.instance()
            snapshot = focus.snapshot
            focus.activate_panel(
                snapshot.active_panel_id,
                view_id=snapshot.active_view_id,
                document_id=binding.document_id,
                child_context_id=snapshot.child_context_id,
                reason="scene_activated",
                record_history=False,
            )
        except (AttributeError, ImportError, RuntimeError):
            pass
        self._notify_scene_changed()
        return True

    def unregister_loaded_scene(self, scene_or_world_id) -> bool:
        world_id = self._world_id(scene_or_world_id)
        binding = self._loaded_scene_documents.get(world_id)
        if binding is None:
            return False
        from infernux.engine.interaction import DocumentRegistry

        registry = DocumentRegistry.instance()
        document = registry.get(binding.document_id)
        if document is not None:
            locator = registry.locate(binding.document_id)
            capture_snapshot = getattr(binding.scene, "_capture_play_mode_snapshot", None)
            snapshot_payload = (
                capture_snapshot() if callable(capture_snapshot) else binding.scene.serialize_document()
            )
            self._scene_restore_snapshots[locator.stable_id] = _SceneRestoreSnapshot(
                locator,
                snapshot_payload,
                (
                    ""
                    if locator.key_hint.identity_kind.value == "asset_guid"
                    else binding.resource_path
                ),
                document.title, document.revision, document.saved_revision,
            )
        del self._loaded_scene_documents[world_id]
        if document is not None and not document.view_ids:
            registry.unregister(
                binding.document_id,
                preserve_dormant=True,
            )
        return True

    def restore_loaded_scene_locator(self, locator):
        """Restore a history owner additively, without replacing the active Scene."""
        from infernux.engine.interaction import DocumentCapability, DocumentRegistry
        from infernux.lib import SceneManager
        from infernux.engine.scene_document_transaction import SceneDocumentTransaction

        registry = DocumentRegistry.instance()
        document = registry.resolve_locator(locator)
        if document is not None:
            existing = self.scene_for_document(document.document_id)
            if existing is not None:
                return existing
        snapshot = self._scene_restore_snapshots.get(locator.stable_id)
        if snapshot is None:
            raise RuntimeError(f"No editor history snapshot for closed Scene '{locator.title}'")
        if self.is_loading or self.is_prefab_mode or self._is_play_mode():
            raise RuntimeError("Scene history restoration requires idle Edit Mode")
        canonical = registry.canonical_locator(locator)
        resource_path = self._locator_resource_path(
            canonical,
            snapshot.resource_path,
        )
        manager = SceneManager.instance()
        scene = manager.create_scene(snapshot.title)
        try:
            transaction = SceneDocumentTransaction(
                scene, document=snapshot.transaction_document(), asset_database=self._asset_database,
                clear_registries=False, prefer_loaded_types=True,
            )
            transaction.run_to_completion(raise_on_failure=True)
            document, _ = registry.open_or_create(
                canonical.key_hint, snapshot.title, stable_id=locator.stable_id,
                resource_path=resource_path,
                revision=snapshot.revision, saved_revision=snapshot.saved_revision,
                capabilities=DocumentCapability.SAVE | DocumentCapability.SAVE_AS | DocumentCapability.DISCARD,
                controller=self,
            )
        except Exception:
            manager.unload_scene(scene)
            raise
        self._loaded_scene_documents[int(scene.world_id)] = _LoadedSceneDocument(
            scene,
            (
                document.key.identity
                if document.key.identity_kind.value == "asset_guid"
                else ""
            ),
            document.resource_path,
            document.document_id,
        )
        from infernux.renderstack.render_stack import RenderStack
        from infernux.gizmos.collector import notify_scene_changed
        from infernux.components.builtin.sprite_renderer import SpriteRenderer

        RenderStack.refresh_active_instance(scene)
        SpriteRenderer.init_all_in_scene(scene)
        notify_scene_changed()
        return scene

    def _loaded_scene_document_ids(self) -> tuple[str, ...]:
        """Return resident Scene documents in their native Scene order."""
        from infernux.lib import SceneManager

        native = SceneManager.instance()
        result: list[str] = []
        for index in range(int(native.scene_count)):
            scene = native.get_scene_at(index)
            document_id = self.document_id_for_scene(scene)
            if document_id and document_id not in result:
                result.append(document_id)
        if self._scene_document_id and self._scene_document_id not in result:
            result.append(self._scene_document_id)
        return tuple(result)

    def loaded_scene_document_ids(self) -> tuple[str, ...]:
        """Return every resident authored Scene document in display order."""
        return self._loaded_scene_document_ids()

    def _scene_asset_document_ids(self, path: str) -> tuple[str, ...]:
        """Include Project Inspector drafts before replacing their controller."""
        from infernux.engine.interaction import DocumentKind, DocumentRegistry

        guid, _ = self._scene_asset_from_path(path)
        return tuple(
            document.document_id
            for document in DocumentRegistry.instance().documents_for_resource(path, guid=guid)
            if document.key.kind is DocumentKind.SCENE
        )

    def _resolve_scene_asset_draft(self, path: str, on_complete: Callable[[], None]) -> bool:
        from infernux.engine.interaction import DocumentRegistry, DocumentState

        registry = DocumentRegistry.instance()
        document_ids = self._scene_asset_document_ids(path)
        if not any(
            (document := registry.get(document_id)) is not None
            and (document.is_dirty or document.state is DocumentState.CONFLICT)
            for document_id in document_ids
        ):
            return True
        from infernux.engine.ui.dirty_panel_confirmation import DirtyPanelConfirmationCoordinator

        DirtyPanelConfirmationCoordinator.instance().request_documents_replace(
            document_ids, on_complete=on_complete, on_cancel=self._cancel_scene_navigation,
        )
        return False

    def _unload_non_active_scenes(self) -> None:
        """Complete an Editor Single replacement after its document commit."""
        from infernux.lib import SceneManager

        native = SceneManager.instance()
        active = native.get_active_scene()
        active_world_id = self._world_id(active)
        for index in range(int(native.scene_count) - 1, -1, -1):
            scene = native.get_scene_at(index)
            if scene is None or self._world_id(scene) == active_world_id:
                continue
            self.unregister_loaded_scene(scene)
            native.unload_scene(scene)

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    @property
    def _dirty(self) -> bool:
        from infernux.engine.interaction import DocumentRegistry

        document = DocumentRegistry.instance().get(self._scene_document_id)
        return bool(document and document.is_dirty)

    @property
    def is_loading(self) -> bool:
        """True while a deferred scene load is pending."""
        return (
            self._scene_transaction is not None
            or self._additive_scene_transaction is not None
            or self._deferred_load_path is not None
            or self._deferred_additive_guid is not None
            or self._deferred_unload_world_id is not None
            or self._deferred_new_scene
            or self._deferred_exit_prefab
        )

    @property
    def last_scene_load(self) -> dict[str, str]:
        """The latest file-load request and its actual transaction outcome."""
        return dict(self._last_scene_load)

    def _set_scene_load_state(self, *, status, path="", error=""):
        if status in {"loaded", "loaded_additive"} and path:
            guid = self._asset_database.get_guid_from_path(path) if self._asset_database is not None else ""
            if guid:
                self._asset_database.clear_runtime_load_failure(guid)
            if not guid or not self._asset_database.get_import_error(guid):
                from infernux.core.asset_load_reporting import clear_asset_load_error

                clear_asset_load_error(path)
        self._last_scene_load = {"status": status, "path": path, "error": error}
        from infernux.host.queries import emit_signal
        emit_signal("scene.changed", self._last_scene_load)

    def _scene_load_failed(self, path: str, error: str) -> None:
        self._set_scene_load_state(status="failed", path=resolved_path(path), error=str(error))
        if path:
            from infernux.core.asset_load_reporting import report_asset_load_error

            resource_error = str(error)
            if self._asset_database is not None:
                guid = self._asset_database.get_guid_from_path(path)
                if guid:
                    current = self._asset_database.get_import_error(guid)
                    if current:
                        resource_error = current
                    else:
                        self._asset_database.report_runtime_load_failure(guid, resource_error)
            report_asset_load_error(path, resource_error)
        else:
            Debug.log_error(f"Scene load failed: {error}")

    def mark_dirty(self):
        """Record one real scene-content mutation."""
        if self._is_play_mode():
            return
        from infernux.engine.interaction import DocumentRegistry

        document = DocumentRegistry.instance().get(self._scene_document_id)
        if document is not None:
            DocumentRegistry.instance().mark_changed(document.document_id)

    def _document_key(self, kind: str, resource_path: str):
        from infernux.engine.interaction import DocumentKey, DocumentKind

        document_kind = DocumentKind(kind)
        path = resolved_path(resource_path) if resource_path else ""
        if path and self._asset_database is not None:
            try:
                guid = self._asset_database.get_guid_from_path(path) or ""
            except Exception:
                guid = ""
            if guid:
                return DocumentKey.asset(document_kind, guid)
        return DocumentKey.session(document_kind)

    def _locator_resource_path(self, locator, session_fallback: str = "") -> str:
        from infernux.engine.interaction import DocumentIdentityKind

        if locator.key_hint.identity_kind is DocumentIdentityKind.ASSET_GUID:
            resolver = getattr(self._asset_database, "get_path_from_guid", None)
            if not callable(resolver):
                return ""
            return str(resolver(locator.key_hint.identity) or "").strip()
        return str(locator.resource_path or session_fallback or "").strip()

    def _replace_scene_document(
        self,
        *,
        kind: str,
        resource_path: str,
        title: str,
        dirty: bool,
        preserve_previous: bool = False,
        key_override=None,
        stable_id: str = "",
        revision: Optional[int] = None,
        saved_revision: Optional[int] = None,
        loaded_file_state=None,
    ):
        from infernux.engine.interaction import (
            DocumentCapability,
            DocumentRegistry,
        )

        registry = DocumentRegistry.instance()
        previous_id = self._scene_document_id
        path = resolved_path(resource_path) if resource_path else ""
        capabilities = DocumentCapability.SAVE | DocumentCapability.DISCARD
        if kind == "scene":
            capabilities |= DocumentCapability.SAVE_AS
        document, created = registry.open_or_create(
            key_override or self._document_key(kind, path),
            title,
            stable_id=stable_id,
            resource_path=path,
            revision=(1 if dirty else 0) if revision is None else int(revision),
            saved_revision=(
                0 if saved_revision is None else int(saved_revision)
            ),
            capabilities=capabilities,
            controller=self,
        )
        self._scene_document_id = document.document_id
        if loaded_file_state is not None:
            registry.establish_loaded_baseline(
                document.document_id, durable_file_state=loaded_file_state,
            )
        elif not created:
            if revision is not None or saved_revision is not None:
                registry.restore_revision_state(
                    document.document_id,
                    revision=(document.revision if revision is None else int(revision)),
                    saved_revision=(
                        document.saved_revision
                        if saved_revision is None
                        else int(saved_revision)
                    ),
                )
            elif dirty and not document.is_dirty:
                registry.mark_changed(document.document_id)
            elif not dirty and document.is_dirty:
                registry.establish_loaded_baseline(document.document_id)
        if previous_id and previous_id != document.document_id and not preserve_previous:
            previous = registry.get(previous_id)
            if previous is not None:
                # Transfer the views before retiring the departure document.
                # Scene navigation archives its own snapshot before the native
                # swap; unlike panel-owned drafts, its stable identity must
                # remain available to history and subsequent opens. Destructive
                # replacement would orphan that snapshot on every transition.
                for view_id in tuple(previous.view_ids):
                    registry.attach_view(document.document_id, view_id)
                previous = registry.get(previous_id)
            if previous is not None and not previous.view_ids:
                # Scene history may reopen this document after several other
                # scene transitions. Retire it to dormant state so its
                # stable identity and controller snapshot remain addressable.
                registry.unregister(previous_id, preserve_dormant=True)
        if previous_id and previous_id != document.document_id:
            try:
                from infernux.engine.interaction import FocusService

                focus = FocusService.instance()
                snapshot = focus.snapshot
                if snapshot.active_document_id == previous_id:
                    focus.activate_panel(
                        snapshot.active_panel_id,
                        view_id=snapshot.active_view_id,
                        document_id=document.document_id,
                        child_context_id=snapshot.child_context_id,
                        reason="scene_document_replaced",
                        record_history=False,
                    )
            except (AttributeError, ImportError, RuntimeError):
                pass
        if kind == "scene":
            try:
                from infernux.lib import SceneManager

                scene = SceneManager.instance().get_active_scene()
            except (AttributeError, ImportError, RuntimeError):
                scene = None
            world_id = self._world_id(scene)
            if world_id > 0:
                self._loaded_scene_documents[world_id] = _LoadedSceneDocument(
                    scene=scene,
                    asset_guid=(
                        document.key.identity
                        if document.key.identity_kind.value == "asset_guid"
                        else ""
                    ),
                    resource_path=path,
                    document_id=document.document_id,
                )
        return document

    def resource_moved(
        self,
        *,
        document_id: str,
        source_path: str,
        destination_path: str,
        guid: str,
    ) -> None:
        del source_path
        destination = resolved_path(destination_path)
        for binding in self._loaded_scene_documents.values():
            if binding.document_id == document_id:
                if binding.asset_guid and binding.asset_guid != str(guid or "").strip():
                    raise RuntimeError("Scene move GUID does not match the resident Scene")
                binding.resource_path = destination
                break
        if document_id == self._scene_document_id:
            self._current_scene_path = destination
            self._remember_last_scene(self._current_scene_path)

    def save_session_state(self) -> dict:
        """Capture a recoverable editor-session draft for an unsaved scene."""
        if not self._dirty or self.is_prefab_mode or self._is_play_mode():
            return {"dirty": False}
        try:
            from infernux.lib import SceneManager

            scene = SceneManager.instance().get_active_scene()
            document = scene.serialize_document() if scene else None
        except Exception as exc:
            Debug.log_suppressed("SceneFileManager.save_session_state", exc)
            document = None
        asset_guid = ""
        try:
            from infernux.engine.interaction import (
                DocumentIdentityKind,
                DocumentRegistry,
            )

            editor_document = DocumentRegistry.instance().get(self._scene_document_id)
            if (
                editor_document is not None
                and editor_document.key.identity_kind
                is DocumentIdentityKind.ASSET_GUID
            ):
                asset_guid = editor_document.key.identity
        except (AttributeError, ImportError, RuntimeError):
            pass
        state = {"dirty": True, "asset_guid": asset_guid}
        if isinstance(document, dict):
            state["document"] = document
        return state

    def restore_session_state(self, data: dict) -> bool:
        """Restore the previous session's scene draft without writing an asset."""
        if not isinstance(data, dict) or not bool(data.get("dirty")):
            return False
        asset_guid = str(data.get("asset_guid") or "").strip().casefold()
        legacy_path = str(data.get("current_scene_path") or "").strip()
        if legacy_path and not asset_guid:
            return False
        path = ""
        if asset_guid:
            resolver = getattr(self._asset_database, "get_path_from_guid", None)
            if not callable(resolver):
                return False
            path = str(resolver(asset_guid) or "").strip()
            if not path or not os.path.isfile(path):
                return False
        document = data.get("document")
        if isinstance(document, dict):
            try:
                from infernux.lib import SceneManager
                from infernux.engine.scene_document_transaction import SceneDocumentTransaction

                scene = SceneManager.instance().get_active_scene()
                if scene is None:
                    return False
                transaction = SceneDocumentTransaction(
                    scene,
                    document=document,
                    asset_database=self._asset_database,
                    native_engine=self._native_engine_for_close(),
                    clear_registries=True,
                    before_commit=self._prepare_native_scene_swap,
                )
                if not transaction.run_to_completion(raise_on_failure=False):
                    Debug.log_warning(f"Scene session draft restore failed: {transaction.error}")
                    return False
            except Exception as exc:
                Debug.log_suppressed("SceneFileManager.restore_session_state", exc)
                return False

        self._current_scene_path = resolved_path(path) if path else None
        self._replace_scene_document(
            kind="scene",
            resource_path=self._current_scene_path or "",
            title=(
                os.path.splitext(os.path.basename(self._current_scene_path))[0]
                if self._current_scene_path
                else DEFAULT_SCENE_NAME
            ),
            dirty=True,
        )
        self._reset_undo_history()
        self._notify_scene_changed()
        return True

    def _notify_scene_changed(self):
        if self._on_scene_changed:
            self._on_scene_changed()
        from infernux.host.queries import emit_signal
        emit_signal("scene.changed")
        emit_signal("world.changed")

    def set_on_scene_changed(self, cb: Callable[[], None]):
        """Register callback invoked after a scene is opened/created."""
        self._on_scene_changed = cb

    def _capture_active_scene_snapshot(self) -> Optional[_SceneRestoreSnapshot]:
        if self.is_prefab_mode or self._is_play_mode():
            return None
        try:
            from infernux.engine.interaction import DocumentRegistry
            from infernux.lib import SceneManager

            registry = DocumentRegistry.instance()
            document = registry.get(self._scene_document_id)
            locator = registry.locate(self._scene_document_id)
            scene = SceneManager.instance().get_active_scene()
            capture_snapshot = getattr(scene, "_capture_play_mode_snapshot", None) if scene is not None else None
            payload = (
                capture_snapshot()
                if callable(capture_snapshot)
                else (scene.serialize_document() if scene is not None else None)
            )
            is_valid_payload = isinstance(payload, dict) or callable(
                getattr(payload, "_python_component_records", None)
            )
            if document is None or locator is None or not is_valid_payload:
                return None
            return _SceneRestoreSnapshot(
                locator=locator,
                document=payload,
                resource_path=(
                    ""
                    if locator.key_hint.identity_kind.value == "asset_guid"
                    else self._current_scene_path or ""
                ),
                title=document.title,
                revision=document.revision,
                saved_revision=document.saved_revision,
            )
        except Exception as exc:
            Debug.log_suppressed("SceneFileManager.capture_history_snapshot", exc)
            return None

    def _archive_active_scene(self) -> Optional[_SceneRestoreSnapshot]:
        snapshot = self._capture_active_scene_snapshot()
        if snapshot is not None:
            self._scene_restore_snapshots[snapshot.locator.stable_id] = snapshot
        return snapshot

    def _stage_scene_navigation(self) -> None:
        """Capture the departure Scene before a save/discard decision mutates it."""
        if self._pending_scene_before_context is not None:
            return
        self._archive_active_scene()
        try:
            from infernux.engine.interaction import EditorInteractionCore

            core = EditorInteractionCore.instance()
            self._pending_scene_before_context = (
                core.capture_context() if core is not None else None
            )
        except (AttributeError, ImportError, RuntimeError):
            self._pending_scene_before_context = None

    def _cancel_scene_navigation(self) -> None:
        self._pending_scene_before_context = None

    def _publish_scene_navigation(self, description: str) -> None:
        before = self._pending_scene_before_context
        self._pending_scene_before_context = None
        if before is None:
            return
        try:
            from infernux.engine.interaction import EditorInteractionCore
            from infernux.engine.undo import GlobalContextCommand, UndoManager

            manager = UndoManager.instance()
            core = EditorInteractionCore.instance()
            if manager is None or core is None or manager.is_executing:
                return
            after = core.capture_context()
            if before == after:
                return
            manager.record(
                GlobalContextCommand(before, after, description=description),
                before_context=before,
                after_context=after,
            )
        except Exception as exc:
            Debug.log_suppressed("SceneFileManager.publish_scene_navigation", exc)

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def _can_replace_scene(self) -> bool:
        """Editor replacement cannot overlap a Play or scene transaction.

        Play owns the authored documents until Stop has restored them. This
        also covers a queued Play request whose state is still Edit.
        """
        from infernux.engine.deferred_task import DeferredTaskRunner

        return (
            not self._is_play_mode()
            and not self.is_loading
            and not DeferredTaskRunner.instance().is_busy
        )

    def _is_play_mode(self) -> bool:
        """Return True if the engine is in Play or Pause mode."""
        from infernux.engine.play_mode import PlayModeManager, PlayModeState
        pm = PlayModeManager.instance()
        if pm and pm.state != PlayModeState.EDIT:
            return True
        return False

    # ------------------------------------------------------------------
    # Prefab instance refresh
    # ------------------------------------------------------------------

    def open_scene(self, path: str, *, discard_changes: bool = False) -> bool:
        """Load a .scene file, replacing the current scene.

        If the current scene is dirty, shows a save-confirmation popup first.
        ``discard_changes=True`` is the automation path: the popup cannot be
        answered by a client, so the current documents are replaced directly.
        The actual load is deferred to the next frame so the scene view can
        stop rendering old 3D content first.
        """
        if not self._can_replace_scene():
            return False
        if discard_changes:
            from infernux.engine.interaction import DocumentActionStatus, DocumentRegistry, DocumentState

            registry = DocumentRegistry.instance()
            for identifier in self._scene_asset_document_ids(path):
                document = registry.get(identifier)
                if document is not None and (document.is_dirty or document.state is DocumentState.CONFLICT):
                    result = registry.request_discard(identifier)
                    if result.status not in {DocumentActionStatus.APPLIED, DocumentActionStatus.NO_OP}:
                        return False
            self._stage_scene_navigation()
            if self._current_scene_path:
                self._save_camera_state(self._current_scene_path)
            self._begin_deferred_open(resolved_path(path))
            return True
        if self.is_prefab_mode:
            return self._request_prefab_exit(
                on_complete=lambda: self._continue_open_scene(path),
            )

        return self._continue_open_scene(path)

    def open_scene_additive(self, path: str, *, record_history: bool = True) -> bool:
        """Open an authored Scene beside the current editor Scenes.

        This is the editor equivalent of Unity's ``Open Scene Additive``.  The
        loaded Scene gets its own document owner and can later be activated or
        unloaded from its Hierarchy header; the active Scene and its objects
        remain untouched.
        """
        asset_guid, path = self._scene_asset_from_path(path)
        if self.is_loading or self.is_prefab_mode or self._is_play_mode():
            return False
        if (
            not asset_guid
            or not path
            or not os.path.isfile(path)
            or not self._is_under_assets(path)
        ):
            return False
        return self.open_scene_additive_guid(
            asset_guid,
            record_history=record_history,
        )

    def open_scene_additive_guid(
        self, asset_guid: str, *, record_history: bool = True
    ) -> bool:
        """Queue an additive Scene load by registered asset identity."""
        identity = str(asset_guid or "").strip().casefold()
        path = self._scene_path_for_guid(identity)
        if self.is_loading or self.is_prefab_mode or self._is_play_mode():
            return False
        if not identity or not path or not os.path.isfile(path) or not self._is_under_assets(path):
            return False
        resident = self._binding_for_scene_guid(identity)
        if resident is not None:
            return self.activate_loaded_scene(resident.scene)

        if not self._resolve_scene_asset_draft(
            path, lambda: self._begin_deferred_additive(identity, path, record_history=record_history)
        ):
            return False

        return self._begin_deferred_additive(identity, path, record_history=record_history)

    def _begin_deferred_additive(self, identity: str, path: str, *, record_history: bool) -> bool:
        if not self._can_replace_scene() or self.is_prefab_mode:
            return False

        # The command is dispatched from the native frame.  Queue the actual
        # Scene creation/read for poll_deferred_load(), which is the owner
        # safe point used by normal scene loads.
        if record_history:
            self._stage_scene_navigation()
        self._deferred_additive_record_history = bool(record_history)
        self._deferred_additive_guid = identity
        self._set_scene_load_state(status="pending_additive", path=path, error="")
        return True

    def load_scene_additive_immediate(
        self, path: str, *, record_history: bool = True
    ) -> bool:
        """Load one authored Scene additively at the owner safe point.

        Host commands are drained before the native frame begins, so they can
        complete the transaction synchronously and return the committed World
        to their caller.  Hierarchy and Project-window commands continue to
        use :meth:`open_scene_additive`, which advances the same transaction
        over subsequent editor ticks.  Both routes publish through
        ``_finish_open_scene_additive`` and therefore share document ownership,
        undo history, selection, and dirty-state semantics.
        """
        asset_guid, path = self._scene_asset_from_path(path)
        if self.is_loading or self.is_prefab_mode or self._is_play_mode():
            return False
        if (
            not asset_guid
            or not path
            or not os.path.isfile(path)
            or not self._is_under_assets(path)
        ):
            return False

        return self.load_scene_additive_guid_immediate(
            asset_guid,
            record_history=record_history,
        )

    def load_scene_additive_guid_immediate(
        self, asset_guid: str, *, record_history: bool = True
    ) -> bool:
        """Load one registered Scene asset immediately at an owner safe point."""
        identity = str(asset_guid or "").strip().casefold()
        path = self._scene_path_for_guid(identity)
        if self.is_loading or self.is_prefab_mode or self._is_play_mode():
            return False
        if not identity or not path or not os.path.isfile(path) or not self._is_under_assets(path):
            return False

        from infernux.lib import SceneManager

        native = SceneManager.instance()
        resident = self._binding_for_scene_guid(identity)
        if resident is not None:
            return self.activate_loaded_scene(resident.scene)

        if not self._resolve_scene_asset_draft(
            path, lambda: self._begin_deferred_additive(identity, path, record_history=record_history)
        ):
            return False

        if record_history:
            self._stage_scene_navigation()
        self._deferred_additive_record_history = bool(record_history)
        scene = native.create_scene(os.path.splitext(os.path.basename(path))[0])
        try:
            from infernux.engine.scene_document_transaction import (
                SceneDocumentTransaction,
            )

            transaction = SceneDocumentTransaction(
                scene,
                path=path,
                asset_database=self._asset_database,
                native_engine=self._native_engine_for_close(),
                clear_registries=False,
                prepare_content=lambda: self._prepare_open_scene_content(scene, path),
            )
            if not transaction.run_to_completion(raise_on_failure=False):
                native.unload_scene(scene)
                self._scene_load_failed(path, transaction.error)
                self._deferred_additive_record_history = False
                self._cancel_scene_navigation()
                return False
            return self._finish_open_scene_additive(
                scene,
                path,
                asset_guid=identity,
                file_state=transaction.file_state,
                document_reconciliation_count=transaction.document_reconciliation_count,
                content_prepared=True,
                content_reconciliation_count=transaction.content_reconciliation_count,
            )
        except Exception as exc:
            native.unload_scene(scene)
            self._scene_load_failed(path, str(exc))
            self._deferred_additive_record_history = False
            self._cancel_scene_navigation()
            return False

    def request_unload_scene_path(self, path: str) -> bool:
        """Queue unload for the resident Scene identified by its source path."""
        identity, _current_path = self._scene_asset_from_path(path)
        return self.request_unload_scene_guid(identity)

    def request_unload_scene_guid(self, asset_guid: str) -> bool:
        """Queue unload for a resident Scene by registered asset identity."""
        binding = self._binding_for_scene_guid(asset_guid)
        return bool(binding is not None and self.request_unload_scene(binding.scene))

    def request_unload_scene(self, scene_or_world_id) -> bool:
        """Queue an authored Scene unload for the post-frame owner safe point.

        Unloading is never performed from a hierarchy callback while a native
        frame is active.  Dirty or conflicted documents are rejected here so
        the editor cannot silently throw away authored changes; the user must
        save or explicitly discard them first.
        """
        if self._is_play_mode() or self.is_prefab_mode or self.is_loading:
            return False
        world_id = self._world_id(scene_or_world_id)
        binding = self._loaded_scene_documents.get(world_id)
        if binding is None or len(self._loaded_scene_documents) <= 1:
            return False
        from infernux.engine.interaction import DocumentRegistry, DocumentState

        document = DocumentRegistry.instance().get(binding.document_id)
        if document is not None and (document.is_dirty or document.state is DocumentState.CONFLICT):
            Debug.log_warning(
                f"Cannot unload modified Scene '{document.title}'; save or discard it first."
            )
            return False
        from .interaction.previews import close_editor_previews

        close_editor_previews()
        self._deferred_unload_world_id = world_id
        self._set_scene_load_state(status="pending_unload", path=binding.resource_path, error="")
        return True

    def reload_current_scene(self, *, discard_changes: bool = False) -> bool:
        """Schedule a reload of the active scene from its durable file.

        Automation cannot answer a desktop confirmation popup reliably.  This
        explicit API therefore requires ``discard_changes=True`` whenever the
        in-memory document is dirty or externally conflicted.  The actual
        scene replacement remains deferred through the normal GPU-safe path.
        """
        if (
            self.is_loading
            or self.is_prefab_mode
            or self._is_play_mode()
            or not self._current_scene_path
        ):
            return False
        from infernux.engine.interaction import DocumentRegistry, DocumentState

        document = DocumentRegistry.instance().get(self._scene_document_id)
        conflicted = bool(
            document is not None and document.state is DocumentState.CONFLICT
        )
        if (self._dirty or conflicted) and not bool(discard_changes):
            return False
        path = resolved_path(self._current_scene_path)
        if not os.path.isfile(path):
            return False
        self._stage_scene_navigation()
        self._save_camera_state(path)
        self._begin_deferred_open(path)
        return True

    def _continue_open_scene(self, path: str) -> bool:
        """Resolve the active Scene document before scheduling a replacement."""
        if self.is_prefab_mode or not self._can_replace_scene():
            return False
        self._stage_scene_navigation()

        # Save current camera state before switching
        if self._current_scene_path:
            self._save_camera_state(self._current_scene_path)
        from infernux.engine.interaction import DocumentRegistry, DocumentState

        registry = DocumentRegistry.instance()
        document_ids = tuple(dict.fromkeys(
            (*self._loaded_scene_document_ids(), *self._scene_asset_document_ids(path))
        ))
        if any(
            (document := registry.get(document_id)) is not None
            and (document.is_dirty or document.state is DocumentState.CONFLICT)
            for document_id in document_ids
        ):
            from infernux.engine.ui.dirty_panel_confirmation import (
                DirtyPanelConfirmationCoordinator,
            )

            DirtyPanelConfirmationCoordinator.instance().request_documents_replace(
                document_ids,
                on_complete=lambda: self._begin_deferred_open(path),
                on_cancel=self._cancel_scene_navigation,
            )
            return False
        self._begin_deferred_open(path)
        return True

    def new_scene(self):
        """Replace the current scene with a fresh default scene (no file).

        If the current scene is dirty, shows a save-confirmation popup first.
        The actual creation is deferred to the next frame.
        """
        if not self._can_replace_scene():
            return
        if self.is_prefab_mode:
            self._request_prefab_exit(on_complete=self._continue_new_scene)
            return

        self._continue_new_scene()

    def _continue_new_scene(self) -> None:
        """Resolve the active Scene document before creating a replacement."""
        if self.is_prefab_mode or not self._can_replace_scene():
            return
        self._stage_scene_navigation()

        # Persist camera state before switching away
        if self._current_scene_path:
            self._save_camera_state(self._current_scene_path)
        from infernux.engine.interaction import DocumentRegistry, DocumentState

        registry = DocumentRegistry.instance()
        document_ids = self._loaded_scene_document_ids()
        if any(
            (document := registry.get(document_id)) is not None
            and (document.is_dirty or document.state is DocumentState.CONFLICT)
            for document_id in document_ids
        ):
            from infernux.engine.ui.dirty_panel_confirmation import (
                DirtyPanelConfirmationCoordinator,
            )

            DirtyPanelConfirmationCoordinator.instance().request_documents_replace(
                document_ids,
                on_complete=self._begin_deferred_new,
                on_cancel=self._cancel_scene_navigation,
            )
            return
        self._begin_deferred_new()

    def request_close(self, *, on_confirmed: Optional[Callable[[], None]] = None):
        """Called when the window close button is pressed.

        If the scene is dirty, shows a save-confirmation popup.
        Otherwise, confirms the close immediately.

        During play mode the close is confirmed without a save dialog
        because the live scene is a temporary simulation snapshot — saving
        it would persist play-mode state, not the user's edit-mode work.
        ``engine.exit()`` will restore and clean up play-mode state before
        the C++ teardown begins.
        """
        # Guard: the menu bar polls is_close_requested() every frame.
        # Without this, a dirty scene would re-open the save dialog
        # each frame, preventing the user from clicking any button.
        if self._close_in_progress:
            return
        self._close_in_progress = True
        self._close_on_confirmed = on_confirmed

        from infernux.engine.ui.dirty_panel_confirmation import (
            DirtyPanelConfirmationCoordinator,
        )

        if not DirtyPanelConfirmationCoordinator.instance().request_exit(
            self._continue_close_after_dirty_panels,
            self._cancel_close_after_dirty_panels,
        ):
            self._cancel_close_after_dirty_panels()

    def _cancel_close_after_dirty_panels(self) -> None:
        native = self._native_engine_for_close()
        if native:
            native.cancel_close()
        self._close_in_progress = False
        self._close_on_confirmed = None

    def _continue_close_after_dirty_panels(self) -> None:
        """Continue the existing scene close transaction after panel decisions."""
        if self._is_play_mode():
            self._confirm_close()
            return

        # The global close transaction has already visited the active Prefab
        # and its suspended Scene as separate documents. Closing the process
        # needs no scene swap and must not perform another implicit save.
        if self.is_prefab_mode:
            self._confirm_close()
            return

        # Always persist camera state before closing
        if self._current_scene_path:
            self._save_camera_state(self._current_scene_path)

        self._confirm_close()

    def _confirm_close(self) -> None:
        native = self._native_engine_for_close()
        if native:
            callback, self._close_on_confirmed = self._close_on_confirmed, None
            if callback is not None:
                callback()
            native.confirm_close()

    def load_last_scene_or_default(self):
        """Load the GUID-addressed last scene, or create a default.

        Uses immediate (non-deferred) loading since no rendering occurs yet.
        """
        settings = _load_editor_settings()
        scene_guid = str(settings.get(LAST_OPENED_SCENE_GUID_KEY) or "").strip()
        last_scene = ""
        if scene_guid and self._asset_database is not None:
            last_scene = str(self._asset_database.get_path_from_guid(scene_guid) or "")
        if last_scene and os.path.isfile(last_scene):
            if self._do_open_scene(last_scene, record_navigation=False):
                self._remember_last_scene(last_scene)
            return

        # A new checkout has no local navigation state. Its authored build
        # scene order supplies the deterministic initial scene.
        root = _effective_project_root()
        if root and os.path.isfile(os.path.join(root, "ProjectSettings", "BuildSettings.json")):
            from .build_settings import load_build_settings_for_build

            guids = load_build_settings_for_build(root)["scene_guids"]
            if guids:
                path = self._scene_path_for_guid(guids[0])
                if not path:
                    self._scene_load_failed("", "The project's initial scene asset is missing")
                elif self._do_open_scene(path, record_navigation=False):
                    self._remember_last_scene(path)
                return

        # Fallback to default (immediate — no rendering loop yet)
        self._do_new_scene()

    # ------------------------------------------------------------------
    # Deferred scene loading (called at the frame owner safe point)
    # ------------------------------------------------------------------

    def _begin_deferred_open(self, path: str):
        """Schedule a scene open for the next frame."""
        if not self._can_replace_scene():
            self._cancel_scene_navigation()
            return
        from .interaction.previews import close_editor_previews

        close_editor_previews()
        self._set_scene_load_state(status="pending", path=resolved_path(path), error="")
        self._deferred_load_path = path
        self._deferred_new_scene = False

    def _begin_deferred_new(self):
        """Schedule a new-scene creation for the next frame."""
        if not self._can_replace_scene():
            self._cancel_scene_navigation()
            return
        from .interaction.previews import close_editor_previews

        close_editor_previews()
        self._set_scene_load_state(status="idle", path="", error="")
        self._deferred_load_path = None
        self._deferred_new_scene = True

    def complete_pending_startup_load(self) -> bool:
        """Synchronously finish a deferred scene open queued during startup."""
        if self._deferred_load_path is None and self._scene_transaction is None:
            return False
        if self._scene_transaction is None and self._deferred_load_path is not None:
            path = self._deferred_load_path
            self._deferred_load_path = None
            return self._do_open_scene(path, record_navigation=False)
        transaction = self._scene_transaction
        path = self._scene_transaction_path
        self._scene_transaction = None
        self._scene_transaction_path = None
        self._load_in_progress = False
        transaction.run_to_completion(raise_on_failure=False)
        if transaction.succeeded:
            return self._finish_open_scene(
                path,
                record_navigation=False,
                file_state=transaction.file_state,
                document_reconciliation_count=transaction.document_reconciliation_count,
                content_prepared=True,
                content_reconciliation_count=transaction.content_reconciliation_count,
            )
        self._scene_load_failed(path or "", transaction.error)
        self._cancel_scene_navigation()
        return False

    def poll_deferred_load(self):
        """Execute a pending deferred scene load/new/prefab-exit.

        Called by the engine's post-draw maintenance, including frames with
        no presentation. The one-frame delay
        between _begin_deferred_open/new and this method gives the
        current frame's GPU submission a chance to complete before
        _prepare_native_scene_swap() calls WaitForGpuIdle(), which
        performs a full vkDeviceWaitIdle + FlushDeletionQueue.

        The old scene's texture naturally remains in the render target
        until the new scene's first Execute() overwrites it, so no
        placeholder or extra-frame delay is needed.
        """
        if self._deferred_unload_world_id is not None:
            if self._scene_transaction is not None or self._additive_scene_transaction is not None:
                return
            world_id = self._deferred_unload_world_id
            self._deferred_unload_world_id = None
            binding = self._loaded_scene_documents.get(world_id)
            if binding is None or len(self._loaded_scene_documents) <= 1:
                return
            from infernux.lib import SceneManager
            native = SceneManager.instance()
            target = binding.scene
            if native.get_active_scene() is target:
                replacement = next(
                    (entry.scene for key, entry in self._loaded_scene_documents.items() if key != world_id),
                    None,
                )
                if replacement is not None:
                    self.activate_loaded_scene(replacement)
            else:
                # The native active Scene and the editor document can briefly
                # diverge while a Scene Header activation and an Undo unload
                # are both queued in the same frame.  Rebind the views to the
                # authoritative native active Scene before retiring the target
                # document.  Otherwise the final scene-changed notification
                # can ask Scene/Game/UI views to bind a document that has just
                # become dormant ("unknown editor document").
                active = native.get_active_scene()
                active_binding = self._loaded_scene_documents.get(
                    self._world_id(active)
                )
                if (
                    active_binding is not None
                    and self._scene_document_id != active_binding.document_id
                ):
                    self.activate_loaded_scene(active)
            self.unregister_loaded_scene(target)
            native.unload_scene(target)
            try:
                from infernux.renderstack.render_stack import RenderStack
                RenderStack.refresh_active_instance(native.get_active_scene())
                from infernux.gizmos.collector import notify_scene_changed
                notify_scene_changed()
            except Exception as exc:
                Debug.log_internal(f"Scene unload editor refresh: {exc}")
            self._set_scene_load_state(status="unloaded", path=binding.resource_path, error="")
            self._notify_scene_changed()
            return

        if self._scene_transaction is not None:
            transaction = self._scene_transaction
            from infernux.lib import _pump_inline_jobs

            _pump_inline_jobs(64)
            if not transaction.poll():
                if self._engine is not None:
                    request_frame = getattr(self._engine, "request_full_speed_frame", None)
                    if callable(request_frame):
                        request_frame()
                return
            path = self._scene_transaction_path
            self._scene_transaction = None
            self._scene_transaction_path = None
            self._load_in_progress = False
            if transaction.succeeded:
                self._finish_open_scene(
                    path,
                    file_state=transaction.file_state,
                    document_reconciliation_count=transaction.document_reconciliation_count,
                    content_prepared=True,
                    content_reconciliation_count=transaction.content_reconciliation_count,
                )
            else:
                self._scene_load_failed(path, transaction.error)
                self._cancel_scene_navigation()
            return

        if self._additive_scene_transaction is not None:
            transaction = self._additive_scene_transaction
            from infernux.lib import _pump_inline_jobs

            _pump_inline_jobs(64)
            if not transaction.poll():
                if self._engine is not None:
                    request_frame = getattr(self._engine, "request_full_speed_frame", None)
                    if callable(request_frame):
                        request_frame()
                return
            path = self._additive_scene_transaction_path
            asset_guid = self._additive_scene_transaction_guid
            scene = getattr(transaction, "_scene", None)
            self._additive_scene_transaction = None
            self._additive_scene_transaction_path = None
            self._additive_scene_transaction_guid = None
            self._load_in_progress = False
            if transaction.succeeded and scene is not None:
                self._finish_open_scene_additive(
                    scene,
                    path,
                    asset_guid=asset_guid,
                    file_state=transaction.file_state,
                    document_reconciliation_count=transaction.document_reconciliation_count,
                    content_prepared=True,
                    content_reconciliation_count=transaction.content_reconciliation_count,
                )
            else:
                if scene is not None:
                    try:
                        from infernux.lib import SceneManager
                        SceneManager.instance().unload_scene(scene)
                    except Exception as exc:
                        Debug.log_error(f"Additive scene cleanup failed: {exc}")
                self._scene_load_failed(path or "", transaction.error)
                self._deferred_additive_record_history = False
                self._cancel_scene_navigation()
            return

        if self._load_in_progress:
            return
        if self._deferred_load_path is not None:
            path = self._deferred_load_path
            self._deferred_load_path = None
            self._load_in_progress = True
            try:
                transaction = self._create_open_scene_transaction(path)
                if transaction is None:
                    self._load_in_progress = False
                    self._cancel_scene_navigation()
                    return
                transaction.start()
                self._scene_transaction = transaction
                self._scene_transaction_path = resolved_path(path)
            except Exception as exc:
                self._scene_load_failed(path, str(exc))
                self._load_in_progress = False
                self._cancel_scene_navigation()
        elif self._deferred_additive_guid is not None:
            asset_guid = self._deferred_additive_guid
            self._deferred_additive_guid = None
            path = self._scene_path_for_guid(asset_guid)
            self._load_in_progress = True
            scene = None
            try:
                from infernux.lib import SceneManager
                from infernux.engine.scene_document_transaction import (
                    SceneDocumentTransaction,
                )

                native = SceneManager.instance()
                if not path or not os.path.isfile(path) or not self._is_under_assets(path):
                    raise RuntimeError("Scene asset GUID is no longer registered")
                # A second request may have loaded the same asset before this
                # owner-safe point (for example, automation double-clicking).
                resident = self._binding_for_scene_guid(asset_guid)
                if resident is not None:
                    self._load_in_progress = False
                    self._deferred_additive_record_history = False
                    self._cancel_scene_navigation()
                    self.activate_loaded_scene(resident.scene)
                    return
                scene = native.create_scene(os.path.splitext(os.path.basename(path))[0])
                transaction = SceneDocumentTransaction(
                    scene,
                    path=path,
                    asset_database=self._asset_database,
                    native_engine=self._native_engine_for_close(),
                    clear_registries=False,
                    prepare_content=lambda: self._prepare_open_scene_content(scene, path),
                )
                transaction.start()
                self._additive_scene_transaction = transaction
                self._additive_scene_transaction_path = resolved_path(path)
                self._additive_scene_transaction_guid = asset_guid
            except Exception as exc:
                if scene is not None:
                    try:
                        native.unload_scene(scene)
                    except RuntimeError as cleanup_error:
                        Debug.log_suppressed("SceneManager.unload_failed_additive", cleanup_error)
                self._scene_load_failed(path, str(exc))
                self._load_in_progress = False
                self._deferred_additive_record_history = False
                self._cancel_scene_navigation()
        elif self._deferred_new_scene:
            self._deferred_new_scene = False
            self._load_in_progress = True
            try:
                self._do_new_scene()
            except Exception as exc:
                Debug.log_error(f"New scene failed: {exc}")
                self._cancel_scene_navigation()
            finally:
                self._load_in_progress = False

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def get_display_name(self) -> str:
        """Return a short display string for the current scene (for title bars)."""
        if self._current_scene_path:
            name = os.path.splitext(os.path.basename(self._current_scene_path))[0]
        else:
            name = DEFAULT_SCENE_NAME
        if self._dirty:
            name += " *"
        return name

    # ------------------------------------------------------------------
    # Internal — actual scene operations (no dirty check)
    # ------------------------------------------------------------------

    def _prepare_native_scene_swap(self):
        """Clear native editor state and drain GPU work before scene replacement."""
        if not self._engine:
            return

        # Clear editor-only native state first so the replacement frame cannot
        # reference stale scene objects through outline/gizmo paths.
        try:
            self._engine.clear_selection_outline()
        except Exception as exc:
            Debug.log_warning(f"Failed to clear selection outline: {exc}")

        try:
            self._engine.clear_component_gizmos()
        except Exception as exc:
            Debug.log_warning(f"Failed to clear component gizmos: {exc}")

        try:
            self._engine.clear_component_gizmo_icons()
        except Exception as exc:
            Debug.log_warning(f"Failed to clear gizmo icons: {exc}")

        try:
            self._engine.wait_for_gpu_idle()
        except Exception as exc:
            Debug.log_warning(f"Failed to drain GPU before scene switch: {exc}")

    def _create_open_scene_transaction(self, path: str):
        """Build a path-backed transaction without mutating the live scene."""
        if not path or not os.path.isfile(path):
            self._scene_load_failed(path, f"Scene file not found: {path}")
            return None

        if not self._is_under_assets(path):
            self._scene_load_failed(path, "Scene file must be under the project's Assets/ directory.")
            return None

        self._set_scene_load_state(status="loading", path=resolved_path(path), error="")

        from infernux.lib import SceneManager
        sm = SceneManager.instance()
        scene = sm.get_active_scene()

        if not scene:
            scene = sm.create_scene(DEFAULT_SCENE_NAME)

        def before_commit():
            if sm.get_active_scene() is not scene:
                raise RuntimeError("active scene changed while scene document was loading")
            prepare_runtime_replace = getattr(
                sm, "prepare_active_scene_replacement", None
            )
            if callable(prepare_runtime_replace):
                prepare_runtime_replace()
            self._prepare_native_scene_swap()
            from infernux.renderstack.render_stack import RenderStack
            RenderStack.clear_active_instance(scene)

        from infernux.engine.scene_document_transaction import SceneDocumentTransaction
        return SceneDocumentTransaction(
            scene,
            path=path,
            asset_database=self._asset_database,
            native_engine=self._native_engine_for_close(),
            clear_registries=True,
            before_commit=before_commit,
            prepare_content=lambda: self._prepare_open_scene_content(scene, path),
        )

    def _finish_open_scene_additive(
        self,
        scene,
        path: str,
        *,
        asset_guid: str,
        file_state=None,
        document_reconciliation_count: int = 0,
        content_prepared: bool = False,
        content_reconciliation_count: int = 0,
    ) -> None:
        """Publish one additive Scene after its owner-safe transaction commits."""
        try:
            canonical_path = self._scene_path_for_guid(asset_guid)
            if not canonical_path:
                raise RuntimeError("Scene asset GUID is no longer registered")
            if not content_prepared:
                content_reconciliation_count = int(self._prepare_open_scene_content(scene, canonical_path))
            self.register_loaded_scene(scene, canonical_path)
            self.activate_loaded_scene(scene)
            self._last_loaded_file_state = file_state
            if content_reconciliation_count or document_reconciliation_count:
                from infernux.engine.model_instance_sync import _mark_scene_dirty

                _mark_scene_dirty(scene)
            from infernux.gizmos.collector import notify_scene_changed
            notify_scene_changed()
            self._set_scene_load_state(status="loaded_additive", path=resolved_path(path), error="")
            record_history = self._deferred_additive_record_history
            self._deferred_additive_record_history = False
            before = self._pending_scene_before_context
            self._pending_scene_before_context = None
            if record_history and before is not None:
                try:
                    from infernux.engine.undo import (
                        AdditiveSceneResidencyCommand,
                        UndoManager,
                    )

                    manager = UndoManager.instance()
                    if manager is not None and not manager.is_executing:
                        manager.record(
                            AdditiveSceneResidencyCommand(
                                self,
                                asset_guid,
                                f"Open Scene {os.path.splitext(os.path.basename(path))[0]} Additively",
                            ),
                            before_context=before,
                            # Residency history deliberately keeps the prior Scene
                            # as its replay barrier.  Redo queues the additive load;
                            # the completed load then activates the new Scene.  A
                            # locator for the not-yet-resident Scene would make the
                            # generic context restorer take its Single-scene path
                            # before that owner-safe load can finish.
                            after_context=before,
                        )
                except Exception as exc:
                    Debug.log_error(f"Failed to publish additive Scene history: {exc}")
            return True
        except Exception as exc:
            self._scene_load_failed(path, str(exc))
            self._cancel_scene_navigation()
            return False

    def _prepare_open_scene_content(self, scene, path: str, *, runtime_load: bool = False) -> bool:
        """Prepare project consumers while the scene transaction retains its authored world."""
        from infernux.lib import SceneManager
        from infernux.renderstack.render_stack import RenderStack
        from infernux.components.builtin.sprite_renderer import SpriteRenderer
        from infernux.engine.model_instance_sync import synchronize_scene_model_instances

        native = SceneManager.instance()
        previous_active = native.get_active_scene()
        activate_candidate = previous_active is not scene
        if activate_candidate:
            native.set_active_scene(scene)
        try:
            RenderStack.refresh_active_instance(scene)
            SpriteRenderer.init_all_in_scene(scene)
            if path:
                self._restore_camera_state(path)
            self.sync_all_prefab_instances(scene)
            reconciled = synchronize_scene_model_instances(scene, mark_dirty=False)
            if not runtime_load and self._engine is not None and self._engine.has_renderer:
                self._engine._prepare_scene_render_assets()
                from infernux.components.particle_system import ParticleSystem
                from infernux.engine.runtime_screen_ui import _prepare_authoring_screen_materials

                ParticleSystem._prepare_scene_graphics(scene, self._engine)
                _prepare_authoring_screen_materials(scene, self._engine)
            return bool(reconciled)
        finally:
            if activate_candidate and previous_active is not None:
                native.set_active_scene(previous_active)

    def _finish_open_scene(
        self,
        path: str,
        *,
        scene=None,
        runtime_load: bool = False,
        record_navigation: bool = True,
        preserve_document: bool = False,
        file_state=None,
        document_reconciliation_count: int = 0,
        content_prepared: bool = False,
        content_reconciliation_count: int = 0,
    ) -> bool:
        """Publish bookkeeping after a successful Scene transaction.

        Runtime scene transitions update the live path for diagnostics and
        subsequent loads, but must not replace the Editor's persisted scene or
        clear its pre-play undo history.
        """
        try:
            from infernux.lib import SceneManager

            active_scene = SceneManager.instance().get_active_scene()
            if scene is None:
                scene = active_scene
            is_active = scene is active_scene
            if not is_active and not preserve_document:
                raise ValueError("non-active scene publication must preserve its document")
            if not content_prepared:
                content_reconciliation_count = int(self._prepare_open_scene_content(scene, path, runtime_load=runtime_load))
            if is_active:
                self._current_scene_path = resolved_path(path)
                self._last_loaded_file_state = file_state
            if not runtime_load and not preserve_document:
                self._replace_scene_document(
                    kind="scene",
                    resource_path=self._current_scene_path,
                    title=os.path.splitext(os.path.basename(self._current_scene_path))[0],
                    dirty=False,
                    loaded_file_state=file_state,
                )
                self._unload_non_active_scenes()

            if is_active and not runtime_load:
                self._remember_last_scene(self._current_scene_path)
            if not runtime_load and (content_reconciliation_count or document_reconciliation_count):
                from infernux.engine.model_instance_sync import _mark_scene_dirty

                _mark_scene_dirty(scene)

            self._set_scene_load_state(status="loaded", path=resolved_path(path), error="")

            from infernux.gizmos.collector import notify_scene_changed

            notify_scene_changed()
            if is_active and self._on_scene_changed:
                self._on_scene_changed()
            if is_active and not runtime_load and record_navigation:
                self._publish_scene_navigation(
                    f"Open Scene {os.path.splitext(os.path.basename(path))[0]}"
                )
            return True
        except Exception as exc:
            self._scene_load_failed(path, str(exc))
            self._cancel_scene_navigation()
            return False

    def _do_open_scene(
        self,
        path: str,
        *,
        record_navigation: bool = True,
        preserve_document: bool = False,
    ) -> bool:
        """Synchronously run the same transaction used by deferred loading."""
        transaction = self._create_open_scene_transaction(path)
        if transaction is None:
            return False
        transaction.run_to_completion(raise_on_failure=False)
        if not transaction.succeeded:
            self._scene_load_failed(path, transaction.error)
            return False
        return self._finish_open_scene(
            path,
            record_navigation=record_navigation,
            preserve_document=preserve_document,
            file_state=transaction.file_state,
            document_reconciliation_count=transaction.document_reconciliation_count,
            content_prepared=True,
            content_reconciliation_count=transaction.content_reconciliation_count,
        )

    def reload_from_resource(self, *, document_id: str, resource_path: str):
        """Reload one resident scene from its current durable disk contents.

        Conflict resolution already happened in DocumentRegistry.  This
        controller always creates a fresh path-backed transaction, so reload
        cannot accidentally restore the session snapshot or the previous
        in-memory scene.  The existing document identity is retained and its
        controller binding is refreshed after the transaction publishes.
        """
        binding = self._binding_for_document(document_id)
        if binding is None:
            return False
        target = resolved_path(resource_path or binding.resource_path or "")
        if not target or not os.path.isfile(target):
            return False
        if self.is_prefab_mode or self._is_play_mode() or self.is_loading:
            return False
        from infernux.engine.interaction import (
            DocumentIdentityKind,
            DocumentRegistry,
        )

        registry = DocumentRegistry.instance()
        document = registry.get(document_id)
        if (
            document is None
            or document.key.identity_kind is not DocumentIdentityKind.ASSET_GUID
        ):
            return False
        target_guid, current_path = self._scene_asset_from_path(target)
        if target_guid != document.key.identity or not current_path:
            return False
        if not self._is_under_assets(current_path):
            self._scene_load_failed(current_path, "Scene file must be under the project's Assets/ directory.")
            return False

        scene = binding.scene

        def before_commit():
            if self._binding_for_document(document_id) is not binding:
                raise RuntimeError("scene document ownership changed while reloading")
            self._prepare_native_scene_swap()

        # A durable reload replaces only this World. Opening a different scene
        # through the active-scene route would mutate navigation and residency.
        from infernux.engine.scene_document_transaction import SceneDocumentTransaction

        self._set_scene_load_state(status="loading", path=current_path, error="")
        transaction = SceneDocumentTransaction(
            scene,
            path=current_path,
            asset_database=self._asset_database,
            native_engine=self._native_engine_for_close(),
            clear_registries=True,
            before_commit=before_commit,
            prepare_content=lambda: self._prepare_open_scene_content(scene, current_path),
        )
        if not transaction.run_to_completion(raise_on_failure=False):
            self._scene_load_failed(current_path, transaction.error)
            return False
        from infernux.engine.interaction import DocumentActionResult, DocumentActionStatus

        binding.resource_path = current_path
        binding.asset_guid = target_guid
        registry.update_metadata(
            document.document_id,
            resource_path=current_path,
            controller=self,
        )
        if not self._finish_open_scene(
            current_path,
            scene=scene,
            record_navigation=False,
            preserve_document=True,
            file_state=transaction.file_state,
            document_reconciliation_count=transaction.document_reconciliation_count,
            content_prepared=True,
            content_reconciliation_count=transaction.content_reconciliation_count,
        ):
            return DocumentActionResult(DocumentActionStatus.FAILED, message=self._last_scene_load["error"])
        return DocumentActionResult(
            DocumentActionStatus.APPLIED,
            durable_file_state=transaction.file_state,
        )

    def request_external_reload(self, *, document_id: str, resource_path: str, automatic: bool = False):
        """Reload a resident authored world when it is safe to replace."""
        from infernux.engine.interaction import (
            DocumentActionResult,
            DocumentActionStatus,
        )

        identifier = str(document_id or "")
        if not self.owns_document(identifier):
            return DocumentActionResult(
                DocumentActionStatus.REJECTED,
                "the scene document is no longer owned by the active scene manager",
            )
        if self._is_play_mode() or self.is_loading or self.is_prefab_mode:
            self._defer_external_reload(identifier, automatic=automatic)
            if not automatic:
                self._advance_pending_external_reload()
            return DocumentActionResult(DocumentActionStatus.PENDING)

        result = self.reload_from_resource(
            document_id=identifier,
            resource_path=resource_path,
        )
        if not result:
            return DocumentActionResult(
                DocumentActionStatus.FAILED,
                self._last_scene_load["error"]
                or "the current scene could not be replaced from disk",
            )
        return (result if isinstance(result, DocumentActionResult) else
                DocumentActionResult(DocumentActionStatus.APPLIED))

    def _defer_external_reload(self, document_id: str, *, automatic: bool = True) -> None:
        pending = self._pending_external_reloads
        pending[document_id] = automatic and pending.get(document_id, True)

    def _advance_pending_external_reload(self) -> int:
        pending = self._pending_external_reloads
        if not pending:
            return 0

        from infernux.engine.deferred_task import DeferredTaskRunner

        runner = DeferredTaskRunner.instance()
        explicit = next((document_id for document_id, automatic in pending.items() if not automatic), None)
        if self._is_play_mode():
            if explicit is None or runner.is_busy:
                return 0
            from infernux.engine.play_mode import PlayModeManager

            play_mode = PlayModeManager.instance()
            if play_mode is None or not play_mode.exit_play_mode():
                return 0
            return 0
        if runner.is_busy or self.is_loading:
            return 0
        if self.is_prefab_mode:
            if explicit is not None and not self._deferred_exit_prefab:
                self._request_prefab_exit()
            return 0

        document_id = explicit or next(iter(pending))
        from infernux.engine.interaction import DocumentIdentityKind, DocumentRegistry, DocumentState

        registry = DocumentRegistry.instance()
        if registry.active_save_ticket(document_id) is not None:
            return 0
        automatic = pending.pop(document_id)
        document = registry.get(document_id)
        if automatic and (document is None or document.is_dirty or document.state is not DocumentState.CONFLICT):
            return 1
        target = (
            self._scene_path_for_guid(document.key.identity)
            if document is not None
            and document.key.identity_kind is DocumentIdentityKind.ASSET_GUID
            else ""
        )
        message = ""
        file_state = None
        try:
            result = self.reload_from_resource(
                document_id=document_id,
                resource_path=target,
            )
            success = bool(result)
            from infernux.engine.interaction import DocumentActionResult
            if isinstance(result, DocumentActionResult):
                success = result.accepted
                file_state = result.durable_file_state
            if not success:
                message = (self._last_scene_load["error"]
                           or "the current scene could not be replaced from disk")
        except Exception as exc:
            success = False
            message = str(exc)

        registry.complete_external_reload(
            document_id,
            success=success,
            message=message,
            durable_file_state=file_state,
        )
        return 1

    def poll_pending_writes(self) -> int:
        """Advance controller-owned persistence and durable reload work."""
        return self._advance_pending_external_reload()

    def restore_document_locator(self, locator) -> bool:
        """Restore a Scene required by the global history replay barrier."""
        from infernux.engine.interaction import DocumentKind, DocumentRegistry

        if locator is None or locator.key_hint.kind is not DocumentKind.SCENE:
            return False
        registry = DocumentRegistry.instance()
        active = registry.get(self._scene_document_id)
        if active is not None and active.stable_id == locator.stable_id:
            return True
        if self.is_loading or self.is_prefab_mode or self._is_play_mode():
            return False

        snapshot = self._scene_restore_snapshots.get(locator.stable_id)
        # A history entry may contain the pre-Save-As session key.  Resolve
        # the current registry address first so restoring the scene reuses the
        # original stable identity instead of creating a duplicate document.
        history_locator = snapshot.locator if snapshot is not None else locator
        canonical_locator = registry.canonical_locator(history_locator)
        path = self._locator_resource_path(
            canonical_locator,
            snapshot.resource_path if snapshot is not None else "",
        )
        if snapshot is None and (not path or not os.path.isfile(path)):
            return False

        self._archive_active_scene()
        from infernux.lib import SceneManager

        scene = SceneManager.instance().get_active_scene()
        if scene is None:
            scene = SceneManager.instance().create_scene(locator.title or DEFAULT_SCENE_NAME)

        def before_commit():
            self._prepare_native_scene_swap()
            from infernux.renderstack.render_stack import RenderStack

            RenderStack.clear_active_instance(scene)

        from infernux.engine.scene_document_transaction import SceneDocumentTransaction

        transaction = SceneDocumentTransaction(
            scene,
            document=snapshot.transaction_document() if snapshot is not None else None,
            path=None if snapshot is not None else path,
            asset_database=self._asset_database,
            native_engine=self._native_engine_for_close(),
            clear_registries=True,
            before_commit=before_commit,
        )
        if not transaction.run_to_completion(raise_on_failure=False):
            Debug.log_error(
                f"Scene history restore failed for '{path or locator.title}': "
                f"{transaction.error}"
            )
            return False

        self._current_scene_path = resolved_path(path) if path else None
        dirty = bool(snapshot and snapshot.revision != snapshot.saved_revision)
        document = self._replace_scene_document(
            kind="scene",
            resource_path=self._current_scene_path or "",
            title=(canonical_locator.title or (snapshot.title if snapshot is not None else ""))
            or DEFAULT_SCENE_NAME,
            dirty=dirty,
            key_override=canonical_locator.key_hint,
            stable_id=locator.stable_id,
            revision=snapshot.revision if snapshot is not None else 0,
            saved_revision=snapshot.saved_revision if snapshot is not None else 0,
        )
        if document.stable_id != locator.stable_id:
            Debug.log_error(
                "Scene history restore resolved a different stable document identity: "
                f"requested={locator.stable_id} actual={document.stable_id} "
                f"requested_key={locator.key_hint!r} canonical_key={canonical_locator.key_hint!r} "
                f"document_key={document.key!r} path={path!r}"
            )
            return False

        from infernux.renderstack.render_stack import RenderStack

        RenderStack.refresh_active_instance(scene)
        try:
            from infernux.components.builtin.sprite_renderer import SpriteRenderer

            SpriteRenderer.init_all_in_scene(scene)
        except Exception as exc:
            Debug.log_internal(f"SpriteRenderer init after history restore: {exc}")
        if self._current_scene_path:
            self._restore_camera_state(self._current_scene_path)
        self.sync_all_prefab_instances(scene)
        from infernux.gizmos.collector import notify_scene_changed

        notify_scene_changed()
        self._notify_scene_changed()
        return True


    def _do_new_scene(self):
        """Create a blank scene with default Camera and Light (no dirty guard)."""
        from infernux.lib import SceneManager
        sm = SceneManager.instance()

        scene = sm.get_active_scene()
        if not scene:
            scene = sm.create_scene(DEFAULT_SCENE_NAME)

        def before_commit():
            self._prepare_native_scene_swap()
            from infernux.renderstack.render_stack import RenderStack
            RenderStack.clear_active_instance(scene)

        from infernux.engine.scene_document_transaction import SceneDocumentTransaction
        transaction = SceneDocumentTransaction(
            scene,
            document=_empty_scene_document(DEFAULT_SCENE_NAME),
            asset_database=self._asset_database,
            native_engine=self._native_engine_for_close(),
            clear_registries=True,
            before_commit=before_commit,
        )
        if not transaction.run_to_completion(raise_on_failure=False):
            Debug.log_error(f"New scene transaction failed: {transaction.error}")
            return False

        try:
            self._populate_default_objects(scene)
        except Exception as exc:
            Debug.log_error(f"Error populating default objects: {exc}")

        self._current_scene_path = None
        self._replace_scene_document(
            kind="scene",
            resource_path="",
            title=DEFAULT_SCENE_NAME,
            dirty=True,
        )
        self._unload_non_active_scenes()

        # Invalidate gizmos icon cache (scene objects are new)
        from infernux.gizmos.collector import notify_scene_changed
        notify_scene_changed()

        self._notify_scene_changed()
        self._publish_scene_navigation("New Scene")

        try:
            from infernux.components.builtin.sprite_renderer import SpriteRenderer
            SpriteRenderer.init_all_in_scene(scene)
        except Exception as exc:
            Debug.log_internal(f"SpriteRenderer init after new scene: {exc}")
        return True

    @staticmethod
    def _populate_default_objects(scene) -> None:
        """Add a default Main Camera and Directional Light to *scene*.

        Called when creating a brand-new scene so the user doesn't start
        with a completely empty viewport.  Mirrors the Unity convention of
        providing a usable camera and a sun-like directional light by default.
        """
        from infernux.lib import LightType, LightShadows
        from infernux.math import Vector3

        # ---- Main Camera ----
        cam_obj = scene.create_game_object("Main Camera")
        cam_obj.tag = "MainCamera"
        cam_obj.add_component("Camera")
        cam_obj.transform.position = Vector3(0.0, 1.0, -10.0)

        # ---- Directional Light ----
        light_obj = scene.create_game_object("Directional Light")
        light_obj.transform.euler_angles = Vector3(50.0, -30.0, 0.0)
        light = light_obj.add_component("Light")
        if light is not None:
            light.light_type = LightType.Directional
            light.color = Vector3(1.0, 0.95, 0.9)
            light.intensity = 1.0
            light.shadows = LightShadows.Soft
  

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _reset_undo_history(self):
        """Reset undo/redo history after a non-historical scene replacement."""
        from infernux.engine.undo import UndoManager
        mgr = UndoManager.instance()
        if not mgr:
            return
        mgr.clear()


    def _save_camera_state(self, scene_path: str):
        """Save current editor camera state for the given scene path."""
        if not self._engine or not scene_path:
            return
        cam = self._engine.editor_camera
        if not cam:
            return
        pos = cam.position
        rot = cam.rotation
        fp = cam.focus_point
        fd = cam.focus_distance
        state = {
            "position": [pos.x, pos.y, pos.z],
            "focusPoint": [fp.x, fp.y, fp.z],
            "focusDistance": fd,
            "yaw": rot[0],
            "pitch": rot[1],
        }
        get_guid = getattr(self._asset_database, "get_guid_from_path", None)
        guid = (
            str(get_guid(scene_path) or "").strip() if callable(get_guid) else ""
        )
        if not guid:
            return
        settings = _load_editor_settings()
        if not isinstance(settings.get("sceneCameraStates"), dict):
            settings["sceneCameraStates"] = {}
        settings["sceneCameraStates"][guid] = state
        _save_editor_settings(settings)

    def _restore_camera_state(self, scene_path: str):
        """Restore editor camera state for the given scene path."""
        if not self._engine or not scene_path:
            return
        cam = self._engine.editor_camera
        if not cam:
            return
        get_guid = getattr(self._asset_database, "get_guid_from_path", None)
        guid = (
            str(get_guid(scene_path) or "").strip() if callable(get_guid) else ""
        )
        if not guid:
            return
        settings = _load_editor_settings()
        states = settings.get("sceneCameraStates", {})
        state = states.get(guid)
        if not state:
            return
        p = state["position"]
        f = state["focusPoint"]
        cam.restore_state(
            p[0], p[1], p[2],
            f[0], f[1], f[2],
            state["focusDistance"],
            state["yaw"],
            state["pitch"],
        )

