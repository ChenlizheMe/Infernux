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
from infernux.engine.path_utils import resolved_path, same_path
import json
from contextlib import contextmanager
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
        self._save_as_form = None
        self._save_as_modal_service = None
        self._asset_database = None  # Set via set_asset_database()
        self._published_prefab_sources: dict[str, dict] = {}
        self._engine = None  # set via set_engine()
        from infernux.engine.scene_program_preparation import SceneProgramPreparation
        self._scene_program_preparation = SceneProgramPreparation()
        self._scene_shader_hints = None
        self._scene_shader_hint_poll_at = 0.0

        # Deferred scene loading — actual load runs on the NEXT frame so
        # the scene view has one frame to stop rendering old 3D content,
        # preventing in-flight GPU resources from being destroyed mid-use.
        self._deferred_load_path: Optional[str] = None   # non-None → load pending
        self._deferred_load_reuse_resident = False
        self._next_scene_open: tuple[str, bool] | None = None
        # Additive scene opens use the same owner-safe transaction path as
        # regular scene replacement.  Never mutate the native SceneManager
        # from a drag/drop command while a frame is active.
        self._deferred_additive_guid: Optional[str] = None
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
        self._loaded_scene_documents: dict[int, _LoadedSceneDocument] = {}

        # Notifications can call editor commands before a load finishes publishing.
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
            if self._scene_shader_hints is not None:
                self._scene_shader_hints.close()
                self._scene_shader_hints = None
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
        if engine is None:
            self._scene_program_preparation.cancel_all()
            if self._scene_shader_hints is not None:
                self._scene_shader_hints.close()
                self._scene_shader_hints = None
        self._engine = engine

    def _shader_hint_service(self):
        if self._scene_shader_hints is None:
            if self._engine is None or not self._engine.has_renderer or self._asset_database is None:
                return None
            root = _effective_project_root()
            if not root:
                return None
            from infernux.engine.scene_shader_preload import SceneShaderPreloadHints

            self._scene_shader_hints = SceneShaderPreloadHints(root, self._engine, self._asset_database)
        return self._scene_shader_hints

    def _poll_shader_hints(self):
        hints = self._shader_hint_service()
        if hints is None:
            return
        hints.poll()
        import time

        now = time.monotonic()
        if now < self._scene_shader_hint_poll_at or self.is_loading:
            return
        self._scene_shader_hint_poll_at = now + 1.0
        from infernux.engine.interaction import DocumentRegistry, DocumentState
        from infernux.lib import SceneManager

        documents = DocumentRegistry.instance()
        bindings = tuple(self._loaded_scene_documents.values())
        if not bindings or any(not binding.resource_path for binding in bindings):
            return
        records = [documents.get(binding.document_id) for binding in bindings]
        if any(record is None or record.is_dirty or record.state is DocumentState.CONFLICT for record in records):
            return
        native = SceneManager.instance()
        scene = native.get_active_scene()
        if scene is None:
            return
        sample = self._engine._acquire_game_screen(int(native._authoring_runtime_world_id))
        if (sample is None or sample.active_scene_id != scene.world_id
                or sample.active_scene_revision != scene.temporal_discontinuity_revision):
            return
        revision = tuple((record.document_id, record.revision, record.saved_revision) for record in records)
        hints.record(self._current_scene_path, (binding.resource_path for binding in bindings),
                     sample.fullscreen_shader_guids, revision,
                     lambda: self._shader_hint_pipeline_sources(scene))

    @staticmethod
    def _shader_hint_pipeline_sources(scene):
        import inspect
        from infernux.renderstack.render_stack import RenderStack
        from infernux.renderstack.render_pipeline import RenderPipeline
        from infernux.engine.resources_manager import ResourcesManager

        stack = RenderStack.instance(scene)
        if stack is not None and stack._pipeline is not None:
            pipeline_type = type(stack._pipeline)
        else:
            from infernux.renderstack.default_forward_pipeline import DefaultForwardPipeline

            pipeline_type = DefaultForwardPipeline
        paths = {inspect.getsourcefile(cls) for cls in pipeline_type.__mro__ if issubclass(cls, RenderPipeline)}
        paths.discard(None)
        resources = ResourcesManager.instance()
        handler = resources._event_handler if resources is not None else None
        if handler is not None and handler._dependency_graph is not None:
            paths.update(handler._dependency_graph.dependency_paths(paths))
        return paths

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
        if self.is_loading:
            return False
        previous_id = self._scene_document_id
        if not self._activate_loaded_scene(scene_or_world_id):
            return False
        if previous_id != self._scene_document_id:
            self._retire_scene_history(self._scene_history_owners((previous_id,)))
        return True

    def _activate_loaded_scene(self, scene_or_world_id) -> bool:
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

    @contextmanager
    def _scene_load_scope(self):
        self._load_in_progress = True
        try:
            yield
        finally:
            self._load_in_progress = False

    def unregister_loaded_scene(self, scene_or_world_id) -> bool:
        owners = self._scene_history_owners((self.document_id_for_scene(scene_or_world_id),))
        if not self._unregister_loaded_scene(scene_or_world_id):
            return False
        self._retire_scene_history(owners)
        return True

    def _unregister_loaded_scene(self, scene_or_world_id) -> bool:
        world_id = self._world_id(scene_or_world_id)
        binding = self._loaded_scene_documents.get(world_id)
        if binding is None:
            return False
        from infernux.engine.interaction import DocumentRegistry

        registry = DocumentRegistry.instance()
        document = registry.get(binding.document_id)
        del self._loaded_scene_documents[world_id]
        if document is not None and not document.view_ids:
            registry.unregister(
                binding.document_id,
                preserve_dormant=True,
            )
        return True

    def _loaded_scene_document_ids(self) -> tuple[str, ...]:
        """Return resident Scene documents in their native Scene order."""
        from infernux.lib import SceneManager

        native = SceneManager.instance()
        result = {}
        for index in range(int(native.scene_count)):
            scene = native.get_scene_at(index)
            document_id = self.document_id_for_scene(scene)
            if document_id:
                result[document_id] = None
        if self._scene_document_id:
            result[self._scene_document_id] = None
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
            document_ids, on_complete=on_complete,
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
            self._unregister_loaded_scene(scene)
            native.unload_scene(scene)

    @staticmethod
    def _scene_history_owners(document_ids):
        from infernux.engine.interaction import DocumentRegistry

        registry = DocumentRegistry.instance()
        return tuple(
            document.stable_id for identifier in document_ids
            if (document := registry.get(identifier)) is not None
        )

    @staticmethod
    def _retire_scene_history(owners):
        from infernux.engine.undo import UndoManager

        undo = UndoManager.instance()
        if undo is not None and owners:
            undo.retire_scene_history(owners)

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
            self._load_in_progress
            or self._scene_transaction is not None
            or self._additive_scene_transaction is not None
            or self._deferred_load_path is not None
            or self._next_scene_open is not None
            or self._deferred_additive_guid is not None
            or self._deferred_unload_world_id is not None
            or self._deferred_new_scene
            or self._deferred_exit_prefab
        )

    @property
    def editor_load_stage(self):
        """Current file-open stage for the editor viewports and status bar."""
        load = self._last_scene_load
        if load["status"] not in ("pending", "pending_additive", "loading"):
            return None
        transaction = self._scene_transaction or self._additive_scene_transaction
        state = transaction.status if transaction is not None else "reading"
        if state in ("created", "reading"):
            stage, key = 0, "read"
        elif state in ("document_ready", "mesh_preflighting", "resource_preflighting"):
            stage, key = 1, "resources"
        elif state in ("resources_ready", "preflighting", "ready_to_commit"):
            stage, key = 2, "objects"
        else:
            stage, key = 3, "activate"
        from infernux.engine.i18n import t
        name = os.path.splitext(os.path.basename(load["path"]))[0]
        return t(f"scene_load.{key}").format(name=name), stage / 4.0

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
        self._scene_program_preparation.retain(binding.scene for binding in self._loaded_scene_documents.values())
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

    def open_document_locator(self, locator):
        from infernux.engine.interaction import DocumentOpenResult, DocumentOpenStatus, DocumentRegistry

        document = DocumentRegistry.instance().resolve_locator(locator)
        if document is not None:
            scene = self.scene_for_document(document.document_id)
            if scene is not None:
                return document.document_id == self._scene_document_id or self.activate_loaded_scene(scene)
        if locator.resource_path and self.open_scene(locator.resource_path):
            return DocumentOpenResult(DocumentOpenStatus.PENDING)
        return False

    def _replace_scene_document(
        self,
        *,
        kind: str,
        resource_path: str,
        title: str,
        dirty: bool,
        preserve_previous: bool = False,
        key_override=None,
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
            resource_path=path,
            revision=int(dirty),
            saved_revision=0,
            capabilities=capabilities,
            controller=self,
        )
        self._scene_document_id = document.document_id
        if loaded_file_state is not None:
            registry.establish_loaded_baseline(
                document.document_id, durable_file_state=loaded_file_state,
            )
        elif not created:
            if dirty and not document.is_dirty:
                registry.mark_changed(document.document_id)
            elif not dirty and document.is_dirty:
                registry.establish_loaded_baseline(document.document_id)
        if previous_id and previous_id != document.document_id and not preserve_previous:
            previous = registry.get(previous_id)
            if previous is not None:
                # Transfer the views before retiring the departure document.
                for view_id in tuple(previous.view_ids):
                    registry.attach_view(document.document_id, view_id)
                previous = registry.get(previous_id)
            if previous is not None and not previous.view_ids:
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

        departed = self._scene_history_owners((self._scene_document_id,))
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
        self._retire_scene_history(departed)
        self._notify_scene_changed()
        return True

    def _notify_scene_changed(self):
        self._scene_program_preparation.retain(binding.scene for binding in self._loaded_scene_documents.values())
        if self._on_scene_changed:
            self._on_scene_changed()
        from infernux.host.queries import emit_signal
        emit_signal("scene.changed")
        emit_signal("world.changed")

    def set_on_scene_changed(self, cb: Callable[[], None]):
        """Register callback invoked after a scene is opened/created."""
        self._on_scene_changed = cb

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
        A clean scene already loaded additively keeps its published World;
        the other scenes are unloaded. Use ``reload_current_scene`` to reread it.
        ``discard_changes=True`` is the automation path: the popup cannot be
        answered by a client, so the current documents are replaced directly.
        The actual load is deferred to the next frame so the scene view can
        stop rendering old 3D content first.
        """
        opening = self._scene_transaction_path or self._deferred_load_path
        if not self._load_in_progress and (opening or self._next_scene_open is not None):
            target = resolved_path(path)
            if not os.path.isfile(target) or not self._is_under_assets(target):
                return False
            self._next_scene_open = (
                None if same_path(target, opening) else (target, discard_changes)
            )
            return True
        if not self._can_replace_scene():
            return False
        if (not discard_changes and not self.is_prefab_mode and len(self._loaded_scene_documents) == 1
                and same_path(self._current_scene_path, path)):
            return True
        if discard_changes:
            from infernux.engine.interaction import DocumentActionStatus, DocumentRegistry, DocumentState

            registry = DocumentRegistry.instance()
            for identifier in self._scene_asset_document_ids(path):
                document = registry.get(identifier)
                if document is not None and (document.is_dirty or document.state is DocumentState.CONFLICT):
                    result = registry.request_discard(identifier)
                    if result.status not in {DocumentActionStatus.APPLIED, DocumentActionStatus.NO_OP}:
                        return False
            if self._current_scene_path:
                self._save_camera_state(self._current_scene_path)
            self._begin_deferred_open(resolved_path(path))
            return True
        if self.is_prefab_mode:
            return self._request_prefab_exit(
                on_complete=lambda: self._continue_open_scene(path),
            )

        return self._continue_open_scene(path)

    def open_scene_additive(self, path: str) -> bool:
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
        return self.open_scene_additive_guid(asset_guid)

    def open_scene_additive_guid(
        self, asset_guid: str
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
            path, lambda: self._begin_deferred_additive(identity, path)
        ):
            return False

        return self._begin_deferred_additive(identity, path)

    def _begin_deferred_additive(self, identity: str, path: str) -> bool:
        if not self._can_replace_scene() or self.is_prefab_mode:
            return False

        # The command is dispatched from the native frame.  Queue the actual
        # Scene creation/read for poll_deferred_load(), which is the owner
        # safe point used by normal scene loads.
        self._deferred_additive_guid = identity
        hints = self._shader_hint_service()
        if hints is not None:
            hints.begin(path, (*[binding.resource_path for binding in self._loaded_scene_documents.values()], path))
        self._set_scene_load_state(status="pending_additive", path=path, error="")
        return True

    def load_scene_additive_immediate(
        self, path: str
    ) -> bool:
        """Load one authored Scene additively at the owner safe point.

        Host commands are drained before the native frame begins, so they can
        complete the transaction synchronously and return the committed World
        to their caller.  Hierarchy and Project-window commands continue to
        use :meth:`open_scene_additive`, which advances the same transaction
        over subsequent editor ticks.  Both routes publish through
        ``_finish_open_scene_additive`` and therefore share document ownership,
        selection and dirty-state semantics.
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

        return self.load_scene_additive_guid_immediate(asset_guid)

    def load_scene_additive_guid_immediate(
        self, asset_guid: str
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
            path, lambda: self._begin_deferred_additive(identity, path)
        ):
            return False

        with self._scene_load_scope():
            return self._load_additive_scene(native, identity, path)

    def _load_additive_scene(self, native, identity, path):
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
            prepared = transaction.run_to_completion(raise_on_failure=False)
        except Exception as exc:
            native.unload_scene(scene)
            self._scene_load_failed(path, str(exc))
            return False
        if not prepared:
            native.unload_scene(scene)
            self._scene_load_failed(path, transaction.error)
            return False

        # Publication owns rollback from here, even when failure reporting raises.
        return self._finish_open_scene_additive(
            scene,
            path,
            asset_guid=identity,
            file_state=transaction.file_state,
            document_reconciliation_count=transaction.document_reconciliation_count,
            content_prepared=True,
            content_reconciliation_count=transaction.content_reconciliation_count,
        )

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
        self._save_camera_state(path)
        self._begin_deferred_open(path)
        return True

    def _continue_open_scene(self, path: str) -> bool:
        """Resolve the active Scene document before scheduling a replacement."""
        if self.is_prefab_mode or not self._can_replace_scene():
            return False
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
                on_complete=lambda: self._begin_normal_scene_open(path),
            )
            return False
        self._begin_normal_scene_open(path)
        return True

    def _begin_normal_scene_open(self, path: str) -> None:
        self._begin_deferred_open(path)
        if self._deferred_load_path is not None:
            self._deferred_load_reuse_resident = True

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
        import sys
        caller = sys._getframe(1).f_code
        Debug.log_internal(f"Editor close requested by {caller.co_filename}:{caller.co_qualname} "
                           f"(scene load {self._last_scene_load['status']})")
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
            if self._do_open_scene(last_scene):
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
                elif self._do_open_scene(path):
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
            return
        from .interaction.previews import close_editor_previews

        close_editor_previews()
        self._deferred_load_path = path
        self._deferred_load_reuse_resident = False
        self._deferred_new_scene = False
        self._set_scene_load_state(status="pending", path=resolved_path(path), error="")

    def _begin_deferred_new(self):
        """Schedule a new-scene creation for the next frame."""
        if not self._can_replace_scene():
            return
        from .interaction.previews import close_editor_previews

        close_editor_previews()
        self._deferred_load_path = None
        self._deferred_new_scene = True
        self._set_scene_load_state(status="idle", path="", error="")

    def complete_pending_startup_load(self) -> bool:
        """Synchronously finish a deferred scene open queued during startup."""
        if self._load_in_progress or (self._deferred_load_path is None and self._scene_transaction is None):
            return False
        if self._scene_transaction is None:
            path = self._deferred_load_path
            self._deferred_load_path = None
            return self._do_open_scene(path)
        with self._scene_load_scope():
            transaction, self._scene_transaction = self._scene_transaction, None
            path, self._scene_transaction_path = self._scene_transaction_path, None
            return self._complete_open_transaction(transaction, path)

    def poll_deferred_load(self):
        """Execute a pending deferred scene load/new/prefab-exit.

        Called at the post-draw owner safe point, including frames without
        presentation. Submitted views retain their resources until their GPU
        receipts complete.
        """
        self._scene_program_preparation.poll()
        self._poll_shader_hints()
        if self._load_in_progress or not self.is_loading:
            return
        if self._next_scene_open is not None and self._advance_latest_open():
            return
        with self._scene_load_scope():
            self._advance_deferred_load()

    def _advance_latest_open(self) -> bool:
        transaction = self._scene_transaction
        interrupted = self._scene_transaction_path or self._deferred_load_path
        if transaction is not None:
            # Once the native swap has started, finish publishing that World
            # before applying the next request and its document decisions.
            if transaction._native_committed or transaction.is_complete:
                return False
            with self._scene_load_scope():
                if not transaction.cancel():
                    return False
            self._scene_transaction = None
            self._scene_transaction_path = None
        self._deferred_load_path = None
        target, discard = self._next_scene_open
        self._next_scene_open = None
        if interrupted and same_path(self._current_scene_path, target):
            self._set_scene_load_state(status="cancelled", path=resolved_path(interrupted))
            return True
        self.open_scene(target, discard_changes=discard)
        return True

    def _advance_deferred_load(self):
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
                    self._activate_loaded_scene(replacement)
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
                    self._activate_loaded_scene(active)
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

            _pump_inline_jobs(256)
            if not transaction.poll():
                if self._engine is not None:
                    request_frame = getattr(self._engine, "request_full_speed_frame", None)
                    if callable(request_frame):
                        request_frame()
                return
            path = self._scene_transaction_path
            self._scene_transaction = None
            self._scene_transaction_path = None
            if transaction.succeeded:
                self._finish_open_scene(
                    path,
                    scene=transaction._scene,
                    file_state=transaction.file_state,
                    document_reconciliation_count=transaction.document_reconciliation_count,
                    content_prepared=True,
                    content_reconciliation_count=transaction.content_reconciliation_count,
                )
            else:
                self._scene_load_failed(path, transaction.error)
            return

        if self._additive_scene_transaction is not None:
            transaction = self._additive_scene_transaction
            from infernux.lib import _pump_inline_jobs

            _pump_inline_jobs(256)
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
            return

        if self._deferred_load_path is not None:
            path = self._deferred_load_path
            self._deferred_load_path = None
            reuse_resident = self._deferred_load_reuse_resident
            self._deferred_load_reuse_resident = False
            try:
                if reuse_resident and self._open_resident_scene_single(path):
                    return
                transaction = self._create_open_scene_transaction(path)
                self._set_scene_load_state(status="loading", path=resolved_path(path))
                transaction.start()
                self._scene_transaction = transaction
                self._scene_transaction_path = resolved_path(path)
            except Exception as exc:
                self._scene_load_failed(path, str(exc))
        elif self._deferred_additive_guid is not None:
            asset_guid = self._deferred_additive_guid
            self._deferred_additive_guid = None
            path = self._scene_path_for_guid(asset_guid)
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
                    self._activate_loaded_scene(resident.scene)
                    return
                scene = native.create_scene(os.path.splitext(os.path.basename(path))[0])
                transaction = SceneDocumentTransaction(
                    scene,
                    path=path,
                    asset_database=self._asset_database,
                    native_engine=self._native_engine_for_close(),
                    clear_registries=False,
                    interactive=True,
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
        elif self._deferred_new_scene:
            self._deferred_new_scene = False
            try:
                self._do_new_scene()
            except Exception as exc:
                Debug.log_error(f"New scene failed: {exc}")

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

    def _open_resident_scene_single(self, path: str) -> bool:
        """Reuse a published clean World while retaining normal Single ownership.

        Run at the deferred owner safe point, after document decisions. Explicit
        discard/reload requests never enter this path: they require disk data.
        """
        from infernux.engine.interaction import DocumentRegistry, DocumentState
        from infernux.lib import SceneManager

        identity, canonical_path = self._scene_asset_from_path(path)
        binding = self._binding_for_scene_guid(identity)
        if binding is None:
            return False
        registry = DocumentRegistry.instance()
        document = registry.get(binding.document_id)
        if document is None or document.is_dirty or document.state is DocumentState.CONFLICT:
            return False
        native = SceneManager.instance()
        scene = binding.scene
        if native.get_scene_by_world_id(self._world_id(scene)) is not scene:
            return False
        departed = self._scene_history_owners(tuple(
            identifier for identifier in self._loaded_scene_document_ids()
            if identifier != binding.document_id
        ))
        self._prepare_native_scene_swap()
        native.set_active_scene(scene)
        self._current_scene_path = canonical_path
        self._last_loaded_file_state = document.durable_file_state
        self._replace_scene_document(
            kind="scene", resource_path=canonical_path, title=document.title, dirty=False,
        )
        self._unload_non_active_scenes()
        self._restore_camera_state(canonical_path)
        self._remember_last_scene(canonical_path)
        self._set_scene_load_state(status="loaded", path=canonical_path, error="")
        self._retire_scene_history(departed)
        from infernux.gizmos.collector import notify_scene_changed

        notify_scene_changed()
        self._notify_scene_changed()
        return True

    def _prepare_native_scene_swap(self):
        """Release the active world's view bindings before replacing its objects."""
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

        if self._engine.has_renderer:
            self._engine._retire_active_scene_views()

    def _create_open_scene_transaction(
        self, path: str, *, publish_disk_scripts=True, interactive: bool = True
    ):
        """Build a transaction shared by editor opens and runtime preloads."""
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Scene file not found: {path}")

        if not self._is_under_assets(path):
            raise ValueError("Scene file must be under the project's Assets/ directory.")

        if interactive:
            hints = self._shader_hint_service()
            if hints is not None:
                hints.begin(path, (path,))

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
            interactive=interactive,
            before_commit=before_commit,
            publish_disk_scripts=publish_disk_scripts,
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
    ) -> bool:
        """Publish one additive Scene after its owner-safe transaction commits."""
        from infernux.lib import SceneManager
        from infernux.engine.interaction import DocumentRegistry

        native = SceneManager.instance()
        registry = DocumentRegistry.instance()
        previous_active = native.get_active_scene()
        previous_path = self._current_scene_path
        previous_document_id = self._scene_document_id
        previous_file_state = self._last_loaded_file_state
        previous_document = registry.get(previous_document_id)
        previous_views = tuple(previous_document.view_ids) if previous_document is not None else ()
        existing_documents = {
            document.document_id: document.controller
            for document in registry.documents_for_resource(path, guid=asset_guid)
        }
        try:
            canonical_path = self._scene_path_for_guid(asset_guid)
            if not canonical_path:
                raise RuntimeError("Scene asset GUID is no longer registered")
            if not content_prepared:
                content_reconciliation_count = int(self._prepare_open_scene_content(scene, canonical_path))
            self.register_loaded_scene(scene, canonical_path)
            self._activate_loaded_scene(scene)
            self._last_loaded_file_state = file_state
            if content_reconciliation_count or document_reconciliation_count:
                from infernux.engine.model_instance_sync import _mark_scene_dirty

                _mark_scene_dirty(scene)
            from infernux.gizmos.collector import notify_scene_changed
            notify_scene_changed()
            self._set_scene_load_state(status="loaded_additive", path=resolved_path(path), error="")
            if previous_document_id != self._scene_document_id:
                self._retire_scene_history(self._scene_history_owners((previous_document_id,)))
            return True
        except Exception as exc:
            # The native transaction is already finalized. A publication
            # failure must retire its candidate, rather than leave an
            # unowned World beside the original authoring Scene.
            cleanup_errors = []
            try:
                if previous_active is not None and previous_active is not scene:
                    if not self._activate_loaded_scene(previous_active):
                        native.set_active_scene(previous_active)
            except Exception as cleanup_error:
                cleanup_errors.append(f"restore active Scene: {cleanup_error}")
            self._current_scene_path = previous_path
            self._scene_document_id = previous_document_id
            self._last_loaded_file_state = previous_file_state
            binding = self._loaded_scene_documents.pop(self._world_id(scene), None)
            try:
                for view_id in previous_views:
                    registry.attach_view(previous_document_id, view_id)
                if binding is not None:
                    if binding.document_id in existing_documents:
                        registry.update_metadata(
                            binding.document_id, controller=existing_documents[binding.document_id],
                        )
                    elif binding.document_id != previous_document_id:
                        registry.unregister(binding.document_id, preserve_dormant=True)
            except Exception as cleanup_error:
                cleanup_errors.append(f"retire candidate document: {cleanup_error}")
            try:
                native.unload_scene(scene)
            except Exception as cleanup_error:
                cleanup_errors.append(f"retire candidate Scene: {cleanup_error}")
            if cleanup_errors:
                Debug.log_error("Additive Scene publication cleanup failed: " + "; ".join(cleanup_errors))
            self._scene_load_failed(path, str(exc))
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
            if not runtime_load and self._engine is not None:
                from infernux.lib import PhysicsBackend
                if scene.physics_backend == PhysicsBackend.GPU and not scene.is_preview:
                    self._scene_program_preparation.request(scene)
            if not runtime_load and self._engine is not None and self._engine.has_renderer:
                self._engine._prepare_scene_render_assets(wait_for_mesh_uploads=False)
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
            departed = ()
            if not runtime_load:
                owners = ((self.document_id_for_scene(scene),) if preserve_document
                          else self._loaded_scene_document_ids())
                departed = self._scene_history_owners(owners)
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
            self._retire_scene_history(departed)

            from infernux.gizmos.collector import notify_scene_changed

            notify_scene_changed()
            if is_active and self._on_scene_changed:
                self._on_scene_changed()
            return True
        except Exception as exc:
            self._scene_load_failed(path, str(exc))
            return False

    def _do_open_scene(
        self,
        path: str,
        *,
        preserve_document: bool = False,
    ) -> bool:
        """Synchronously run the same transaction used by deferred loading."""
        if self.is_loading:
            return False
        with self._scene_load_scope():
            try:
                transaction = self._create_open_scene_transaction(path)
            except (OSError, ValueError) as exc:
                self._scene_load_failed(path, str(exc))
                return False
            self._set_scene_load_state(status="loading", path=resolved_path(path))
            return self._complete_open_transaction(
                transaction, path, preserve_document=preserve_document
            )

    def _complete_open_transaction(
        self, transaction, path, *, preserve_document: bool = False,
    ) -> bool:
        hints = self._scene_shader_hints
        transaction.run_to_completion(raise_on_failure=False, on_tick=hints.poll if hints else None)
        if not transaction.succeeded:
            self._scene_load_failed(path, transaction.error)
            return False
        return self._finish_open_scene(
            path,
            scene=transaction._scene,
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
            preserve_document=True,
            file_state=transaction.file_state,
            content_prepared=True,
        ):
            return DocumentActionResult(DocumentActionStatus.FAILED, message=self._last_scene_load["error"])
        return DocumentActionResult(
            DocumentActionStatus.APPLIED,
            durable_file_state=transaction.file_state,
            content_reconciled=bool(
                transaction.document_reconciliation_count or transaction.content_reconciliation_count
            ),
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
        content_reconciled = False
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
                content_reconciled = result.content_reconciled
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
            content_reconciled=content_reconciled,
        )
        return 1

    def poll_pending_writes(self) -> int:
        """Advance controller-owned persistence and durable reload work."""
        return self._advance_pending_external_reload()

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

        departed = self._scene_history_owners(self._loaded_scene_document_ids())
        self._current_scene_path = None
        self._replace_scene_document(
            kind="scene",
            resource_path="",
            title=DEFAULT_SCENE_NAME,
            dirty=True,
        )
        self._unload_non_active_scenes()
        self._retire_scene_history(departed)

        # Invalidate gizmos icon cache (scene objects are new)
        from infernux.gizmos.collector import notify_scene_changed
        notify_scene_changed()

        self._notify_scene_changed()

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

