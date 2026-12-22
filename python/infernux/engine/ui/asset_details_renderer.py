"""
Unified Asset Inspector — data-driven inspector for all asset types.

One loader, one state machine, one renderer entry point.  Categories register
via ``AssetCategoryDef``, each specifying how to load data, which editable
fields to expose, and optional custom sections (preview, shader editing, etc.).

Read-only assets (texture, audio, shader) share an Apply / Revert bar.
Read-write assets (material) use automatic debounced save.

Public API::

    render_asset_inspector(ctx, panel, file_path, category)
    invalidate()
"""

from __future__ import annotations

import copy
import json
import os
import uuid
import zlib
from dataclasses import dataclass, field
from enum import Enum
from itertools import islice
from typing import Any, Callable, Dict, List, Optional, Tuple

from infernux.lib import InxGUIContext
from infernux.engine.i18n import t
from infernux.core.asset_types import (
    AudioCompressionFormat,
    FilterMode,
    SpriteFrame,
    TextureCompression,
    TextureCompressionQuality,
    TextureFormat,
    TextureType,
    TextureImportSettings,
    WrapMode,
    ShaderAssetInfo,
    FontAssetInfo,
    read_meta_file,
    read_published_asset_metadata,
    read_texture_import_settings,
    read_audio_import_settings,
    read_mesh_import_settings,
    mesh_import_settings_schema,
    MESH_EXTENSIONS,
)
from .inspector_utils import max_label_w, field_label, render_apply_revert
from .theme import Theme, ImGuiCol
from .asset_execution_layer import AssetAccessMode, get_asset_execution_layer
from .asset_resource_preview import render_resource_preview_rect
from .dpi import editor_dpi_scale
from .asset_load_errors import AssetLoadErrors, report_asset_load_error
from .imgui_keys import KEY_LEFT_CTRL, KEY_RIGHT_CTRL
from infernux.engine.texture_task_bridge import texture_stamp, query_or_schedule_texture
from infernux.engine.path_utils import relative_path, resolved_path, same_path
from infernux.debug import Debug
from infernux.core.file_read_cache import FileReadCache


_U64 = 0xFFFFFFFFFFFFFFFF
_shader_source_cache = FileReadCache(16)


# ═══════════════════════════════════════════════════════════════════════════
# Field descriptor
# ═══════════════════════════════════════════════════════════════════════════


class WidgetType(Enum):
    """Widget type for an editable import-settings field."""
    CHECKBOX = "checkbox"
    COMBO = "combo"
    FLOAT = "float"
    INT = "int"


@dataclass
class FieldDef:
    """Describes one editable field on an import-settings object.

    * *key* — attribute name on the settings dataclass.
    * *label* — display text in the Inspector.
    * *field_type* — which ImGui widget to render.
    * *combo_entries* — ``[(display_label, value), ...]`` for COMBO fields.
    * *float_speed* — drag speed for FLOAT fields (default 0.001).
    * *float_range* — ``(min, max)`` clamp for FLOAT fields (default None = unclamped).
    """
    key: str
    label: str
    field_type: WidgetType
    combo_entries: List[Tuple[str, Any]] = field(default_factory=list)
    float_speed: float = 0.001
    float_range: Optional[Tuple[float, float]] = None
    page: str = ""


# ═══════════════════════════════════════════════════════════════════════════
# Category definition
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class AssetCategoryDef:
    """Registration for one asset category.

    * *load_fn* returns ``(settings_obj, extra_dict)`` or ``None`` on failure.
      For read-only assets the settings object must implement ``.copy()``
      and ``__eq__`` for dirty tracking.
    * *refresh_fn* is called every frame when the asset is already loaded
      (e.g. material re-serializes native data).
    * *custom_header_fn(ctx, panel, state)* renders after the standard header
      (e.g. texture preview).
    * *custom_body_fn(ctx, panel, state)* replaces the auto-generated
      import-settings field list (e.g. material properties, shader path editing).
    """
    display_name: str
    access_mode: AssetAccessMode
    load_fn: Callable[[str], Optional[Tuple[Any, dict]]]
    refresh_fn: Optional[Callable] = None
    editable_fields: List[FieldDef] = field(default_factory=list)
    extra_meta_keys: List[str] = field(default_factory=list)
    custom_header_fn: Optional[Callable] = None
    custom_body_fn: Optional[Callable] = None
    autosave_debounce: float = 0.35
    show_header: bool = True


# ═══════════════════════════════════════════════════════════════════════════
# Virtual assets (model ::submat / ::subanim) — map to real disk path for .meta
# ═══════════════════════════════════════════════════════════════════════════


def _meta_host_path_for_virtual_asset(file_path: str) -> str:
    if not file_path:
        return file_path
    for tok in ("::submat:", "::subanim:", "::subbone:", "::submesh:", "::subtex:"):
        pos = file_path.find(tok)
        if pos != -1:
            base = file_path[:pos]
            from infernux.core.animation_clip3d import resolve_model_disk_path_from_virtual_base
            resolved = resolve_model_disk_path_from_virtual_base(base)
            if resolved:
                return resolved
            return base
    return file_path


# ═══════════════════════════════════════════════════════════════════════════
# Unified state
# ═══════════════════════════════════════════════════════════════════════════


class _ImportSettingsController:
    """Own one GUID/path-stable import-settings draft document."""

    def __init__(self, category: str, file_path: str, settings: Any) -> None:
        self.category = str(category)
        self.file_path = str(file_path)
        self.settings = copy.deepcopy(settings)
        self.disk_settings = copy.deepcopy(settings)
        self.exec_layer = None
        self.document_id = ""
        self.state: Optional[_State] = None
        self._pending_model_save = None

    def bind(self, *, file_path: str, exec_layer: Any, state: "_State") -> None:
        self.file_path = str(file_path)
        self.exec_layer = exec_layer
        self.state = state
        if self.exec_layer is not None:
            self.exec_layer.refresh_binding(self.category, self.file_path)

    def refresh_clean_source(self, settings: Any) -> None:
        """Accept an external reload only while no local draft is pending."""
        from infernux.engine.interaction import DocumentRegistry

        document = DocumentRegistry.instance().get(self.document_id)
        if document is not None and document.is_dirty:
            return
        if settings == self.settings and settings == self.disk_settings:
            return
        self.settings = copy.deepcopy(settings)
        self.disk_settings = copy.deepcopy(settings)

    def restore_draft(self, settings: Any) -> None:
        """Restore only the draft model; the document service owns revisions."""
        self.settings = copy.deepcopy(settings)
        if self.state is not None and self.state.import_controller is self:
            self.state.settings = self.settings
            self.state.disk_settings = self.disk_settings

    def apply_mutation(
        self,
        mutator: Callable[[Any], None],
        *,
        view_id: str,
        edit_key: str,
        description: str,
        selection_after: Optional[Callable[[Any, Any, Any], Any]] = None,
    ) -> bool:
        """Commit one import draft mutation through its document authority."""
        from infernux.engine.interaction import AuthoringMutationService
        from infernux.engine.undo import ImportSettingsDraftCommand

        old_settings = copy.deepcopy(self.settings)
        new_settings = copy.deepcopy(self.settings)
        mutator(new_settings)
        if new_settings == old_settings:
            return False
        before_selection = None
        after_selection = None
        if selection_after is not None:
            if not callable(selection_after):
                raise TypeError("import-settings selection projection must be callable")
            from infernux.engine.interaction import SelectionService

            before_selection = SelectionService.instance().snapshot
            after_selection = selection_after(
                old_settings,
                new_settings,
                before_selection,
            )
        return AuthoringMutationService.require().execute_command(
            self.document_id,
            lambda _before_revision, _after_revision: ImportSettingsDraftCommand(
                self,
                old_settings,
                new_settings,
                edit_key=edit_key,
                description=description,
            ),
            view_id=view_id,
            before_selection=before_selection,
            after_selection=after_selection,
        )

    @staticmethod
    def _content_document(settings: Any) -> dict:
        serializer = getattr(settings, "to_dict", None)
        if callable(serializer):
            document = serializer()
        elif isinstance(settings, dict):
            document = settings
        else:
            raise TypeError("import settings must expose to_dict()")
        if not isinstance(document, dict):
            raise TypeError("import settings serialization must return an object")
        return copy.deepcopy(document)

    def save(self, *, ticket, save_as: bool = False):
        del save_as
        if self.exec_layer is None:
            return False
        from infernux.engine.interaction import (
            DocumentRegistry,
            document_content_token,
        )

        registry = DocumentRegistry.instance()
        content = self._content_document(self.settings)
        token = document_content_token(content)
        registry.capture_save_revision(ticket.ticket_id, content_token=token)
        if self.category in {"mesh", "texture", "audio"}:
            from infernux.core.assets import AssetManager
            from infernux.engine.interaction import DocumentActionResult, DocumentActionStatus

            snapshot = copy.deepcopy(self.settings)
            if self.category == "mesh" or "::subtex:" in self.file_path:
                database = AssetManager.begin_model_reimport(self.file_path, snapshot)
            else:
                database = AssetManager.begin_import_settings_apply(self.category, self.file_path, snapshot)
            self._pending_model_save = (database, ticket.ticket_id, snapshot, token)
            return DocumentActionResult(DocumentActionStatus.PENDING)

        if not self.exec_layer.apply_import_settings(self.settings):
            return False
        self.disk_settings = copy.deepcopy(self.settings)
        if self.state is not None and self.state.import_controller is self:
            self.state.disk_settings = self.disk_settings
        registry.complete_save(
            ticket.ticket_id,
            success=True,
            content_token=token,
        )
        return True

    def poll_pending_writes(self) -> int:
        """Use the document save pump, including after the Inspector switches away."""
        if self._pending_model_save is None:
            return 0
        from infernux.core.assets import AssetManager
        from infernux.engine.interaction import DocumentRegistry

        database, ticket_id, snapshot, token = self._pending_model_save
        ticket = DocumentRegistry.instance().get_save_ticket(ticket_id)
        if ticket is None or not ticket.is_pending:
            self.cancel_pending_writes()
            return 1
        try:
            result = AssetManager.poll_model_reimport(database)
            if result is None:
                return 0
            success, message = bool(result), result.error
        except Exception as exc:
            success, message = False, str(exc)
        self._pending_model_save = None
        if success:
            self.disk_settings = copy.deepcopy(snapshot)
            if self.state is not None and self.state.import_controller is self:
                self.state.disk_settings = self.disk_settings
        completed = DocumentRegistry.instance().complete_save(
            ticket_id, success=success, message=message, content_token=token if success else None,
            committed_file_state=ticket.expected_file_state,
        )
        from infernux.engine.interaction import SaveTicketStatus

        _ImportSettingsBatch.model_save_completed(
            self.document_id,
            completed.status is SaveTicketStatus.SUCCEEDED,
            completed.message,
        )
        if not success:
            Debug.log_error(f"Asset Apply failed for '{self.file_path}': {message}")
        return 1

    def cancel_pending_writes(self) -> None:
        if self._pending_model_save is not None:
            database = self._pending_model_save[0]
            cancelled = database.discard_model_reimport()
            self._pending_model_save = None
            message = "asset Apply was cancelled" if cancelled else "asset Apply is completing its accepted write"
            _ImportSettingsBatch.model_save_completed(self.document_id, False, message)

    def discard(self, *, document_id: str):

        if str(document_id) != self.document_id:
            return False
        self.settings = copy.deepcopy(self.disk_settings)
        if self.state is not None and self.state.import_controller is self:
            self.state.settings = self.settings
            self.state.disk_settings = self.disk_settings
        return True

    def reload_from_resource(self, *, document_id: str, resource_path: str):
        if str(document_id) != self.document_id:
            return False
        readers = {
            "texture": read_texture_import_settings,
            "audio": read_audio_import_settings,
            "mesh": read_mesh_import_settings,
        }
        settings = readers[self.category](resource_path)
        self.cancel_pending_writes()
        self.file_path = str(resource_path)
        self.settings = settings
        self.disk_settings = copy.deepcopy(settings)
        if self.state is not None and self.state.import_controller is self:
            self.state.settings = self.settings
            self.state.disk_settings = self.disk_settings
        return True

    def resource_moved(
        self,
        *,
        document_id: str,
        source_path: str,
        destination_path: str,
        guid: str,
    ) -> None:
        del source_path, guid
        if str(document_id) != self.document_id:
            return
        self.file_path = str(destination_path)
        if self.exec_layer is not None:
            self.exec_layer.refresh_binding(self.category, self.file_path)


class _ImportSettingsBatch:
    """One shared authoring surface for several import-settings documents."""

    _active_apply = None

    def __init__(self, states: Tuple["_State", ...]) -> None:
        if len(states) < 2:
            raise ValueError("import-settings batch requires at least two assets")
        controllers = tuple(state.import_controller for state in states)
        if any(controller is None for controller in controllers):
            raise RuntimeError("import-settings batch requires document-backed assets")
        self.states = states
        self.controllers = controllers

    def values(self, key: str) -> Tuple[Any, ...]:
        return tuple(getattr(controller.settings, key) for controller in self.controllers)

    def is_mixed(self, key: str) -> bool:
        values = self.values(key)
        return any(value != values[0] for value in values[1:])

    def apply_mutation(
        self,
        key: str,
        mutator: Callable[[Any], None],
        description: str,
    ) -> bool:
        from infernux.engine.interaction import AuthoringMutationService
        from infernux.engine.undo import ImportSettingsDraftCommand

        if self.is_applying():
            return False
        entries = []
        for controller in self.controllers:
            old_settings = copy.deepcopy(controller.settings)
            new_settings = copy.deepcopy(controller.settings)
            mutator(new_settings)
            if new_settings == old_settings:
                continue
            entries.append((
                controller.document_id,
                lambda _before_revision, _after_revision,
                       controller=controller, old_settings=old_settings,
                       new_settings=new_settings: ImportSettingsDraftCommand(
                    controller,
                    old_settings,
                    new_settings,
                    edit_key=key,
                    description=description,
                ),
            ))
        return AuthoringMutationService.require().execute_command_batch(
            tuple(entries),
            view_id="inspector",
            description=description,
        ) if entries else False

    def dirty_document_ids(self) -> Tuple[str, ...]:
        from infernux.engine.interaction import DocumentRegistry

        registry = DocumentRegistry.instance()
        return tuple(
            controller.document_id
            for controller in self.controllers
            if registry.require(controller.document_id).is_dirty
        )

    def is_applying(self) -> bool:
        active = type(self)._active_apply
        return bool(active and any(controller.document_id == entry[0]
                                   for controller in self.controllers for entry in active[0]))

    @classmethod
    def model_save_completed(cls, document_id: str, success: bool, message: str = "") -> None:
        """Start the next model only after the previous owner commit completed."""
        active = cls._active_apply
        if active is None or active[0][active[1]][0] != document_id:
            return
        if not success:
            cls._active_apply = None
            Debug.log_error(f"Selected model Apply stopped at '{active[0][active[1]][2]}': {message}")
            return
        active[1] += 1
        if active[1] == len(active[0]):
            cls._active_apply = None
            return
        cls._start_next_model()

    @classmethod
    def _start_next_model(cls) -> bool:
        from infernux.engine.interaction import DocumentCapability, DocumentRegistry, DocumentState

        active = cls._active_apply
        if active is None:
            return False
        document_id, revision, path = active[0][active[1]]
        registry = DocumentRegistry.instance()
        document = registry.get(document_id)
        if (document is None or document.revision != revision or not document.is_dirty
                or not document.capabilities & DocumentCapability.SAVE
                or document.state is DocumentState.CONFLICT
                or registry.active_save_ticket(document_id) is not None):
            cls._active_apply = None
            Debug.log_error(f"Selected model Apply stopped at '{path}': its draft changed before publication")
            return False
        result = registry.request_save(document_id)
        if not result.accepted or registry.active_save_ticket(document_id) is None:
            cls._active_apply = None
            Debug.log_error(f"Selected model Apply stopped at '{path}': {result.message or 'save did not start'}")
            return False
        return True

    def request_apply(self) -> bool:
        """Apply every dirty draft after validating the whole selected set."""
        from infernux.engine.interaction import (
            DocumentCapability,
            DocumentRegistry,
            DocumentState,
        )

        registry = DocumentRegistry.instance()
        document_ids = self.dirty_document_ids()
        if not document_ids:
            return False
        documents = tuple(registry.require(document_id) for document_id in document_ids)
        if any(not document.capabilities & DocumentCapability.SAVE for document in documents):
            raise RuntimeError("selected import settings include a document that cannot be applied")
        if any(document.state is DocumentState.CONFLICT for document in documents):
            raise RuntimeError("selected import settings changed outside the Editor")
        if type(self)._active_apply is not None:
            return False
        if any(registry.active_save_ticket(document.document_id) is not None for document in documents):
            return False
        type(self)._active_apply = [
            tuple((document.document_id, document.revision, document.resource_path) for document in documents),
            0,
        ]
        if not type(self)._start_next_model():
            raise RuntimeError("the first selected model could not start Apply")
        return True

    def request_revert(self) -> bool:
        from infernux.engine.interaction import (
            DocumentCapability,
            DocumentRegistry,
        )

        registry = DocumentRegistry.instance()
        document_ids = self.dirty_document_ids()
        if not document_ids:
            return False
        documents = tuple(registry.require(document_id) for document_id in document_ids)
        if any(not document.capabilities & DocumentCapability.DISCARD for document in documents):
            raise RuntimeError("selected import settings include a document that cannot be reverted")
        if self.is_applying() or any(registry.active_save_ticket(document.document_id) is not None for document in documents):
            raise RuntimeError("selected import settings cannot be reverted while Apply is running")
        if any(document.controller is None for document in documents):
            raise RuntimeError("selected import settings include a document without an authoring controller")
        results = tuple(registry.request_discard(document_id) for document_id in document_ids)
        if any(not result.accepted for result in results):
            raise RuntimeError("one or more selected import settings could not be reverted")
        return True


class _State:
    """Per-asset inspector state (only one asset is inspected at a time)."""

    def __init__(self):
        self.import_controller = None
        self.resource_controller = None
        self.reset()

    def reset(self, *, keep_view: bool = False):
        from infernux.engine.interaction.resource_documents import EditableResourceDocumentController

        # Controllers outlive this reusable Inspector view. A later linked
        # resource reload must not bind its old document back into a new view.
        for controller in (self.import_controller, self.resource_controller):
            if (
                isinstance(controller, (_ImportSettingsController, EditableResourceDocumentController))
                and controller.state is self
            ):
                controller.state = None
        self.file_path: str = self.file_path if keep_view else ""
        self.category: str = self.category if keep_view else ""
        self.meta: Optional[dict] = None
        self.settings: Any = None
        self.failed_path = ""
        self.disk_settings: Any = None   # snapshot for dirty check (read-only)
        self.document_id: str = ""
        self.import_controller: Optional[_ImportSettingsController] = None
        self.resource_controller = None
        self.exec_layer = None
        self.extra: dict = {}
        self.model_tabs_initialized = self.model_tabs_initialized if keep_view else False

    def load(self, file_path: str, category: str,
             cat_def: AssetCategoryDef) -> bool:
        errors = AssetLoadErrors.instance()
        failed = errors.error(file_path) if errors is not None else ""
        if failed and self.failed_path == file_path:
            return False
        # Already loaded — just refresh.
        if (not failed and self.file_path == file_path
                and self.category == category
                and self.settings is not None):
            if cat_def.refresh_fn:
                cat_def.refresh_fn(self)
            return True
        # Fresh load. Return live preview ownership before replacing state.
        if (self.resource_controller is not None and self.resource_controller.autosave_on_close
                and not (errors is not None and errors.error(self.file_path))):
            self.resource_controller.flush_autosave(force=True)
        if self.file_path and self.category in {"texture", "material"}:
            from .asset_resource_preview import (
                invalidate_live_material_preview,
                invalidate_live_texture_preview,
            )
            if self.category == "texture":
                invalidate_live_texture_preview(self.file_path)
            else:
                from infernux.core.assets import AssetManager

                if not AssetManager.has_pending_local_revision(self.file_path):
                    invalidate_live_material_preview(self.file_path)
        self.reset(keep_view=self.category == category and same_path(self.file_path, file_path))
        if failed:
            self.failed_path = file_path
            return False
        self.file_path = file_path
        self.category = category
        try:
            meta_path = (file_path if any(token in file_path for token in ("::subtex:", "::subanim:"))
                         else _meta_host_path_for_virtual_asset(file_path))
            self.meta = ({} if category == "scene"
                         else read_published_asset_metadata(meta_path))
            result = cat_def.load_fn(file_path)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            report_asset_load_error(file_path, str(exc))
            return False
        if result is None:
            if category == "material":
                report_asset_load_error(file_path, "The material document could not be loaded")
            return False
        settings, extra = result
        if settings is None:
            return False
        self.settings = settings
        self.extra = extra
        if (cat_def.access_mode == AssetAccessMode.READ_ONLY_RESOURCE
                and hasattr(settings, "copy")):
            self.disk_settings = settings.copy()
        return True

    def is_dirty(self) -> bool:
        if self.document_id:
            from infernux.engine.interaction import DocumentRegistry

            document = DocumentRegistry.instance().get(self.document_id)
            if document is not None:
                return document.is_dirty
        if self.disk_settings is None:
            return False
        return self.settings != self.disk_settings


_state = _State()
_batch_import_states: Dict[object, _State] = {}


def _configure_mesh_import_batch(
    primary: _State,
    selected_paths: Tuple[str, ...],
    cat_def: AssetCategoryDef,
) -> Optional[_ImportSettingsBatch]:
    """Bind selected model sources to their durable draft documents."""
    global _batch_import_states

    def file_identity(path):
        # Match samefile's link identity once per row instead of comparing
        # every pair with repeated filesystem queries on every GUI frame.
        try:
            info = os.stat(path)
            return info.st_dev, info.st_ino
        except OSError:
            from infernux.engine.path_utils import path_key

            return path_key(path)

    primary_identity = file_identity(primary.file_path)
    ordered = []
    seen = set()
    for path in selected_paths:
        value = str(path or "").strip()
        if not value or any(token in value for token in ("::submesh:", "::submat:", "::subanim:", "::subtex:")):
            continue
        if os.path.splitext(value)[1].lower() not in MESH_EXTENSIONS | {".inxmesh"}:
            continue
        identity = primary_identity if value == primary.file_path else file_identity(value)
        if identity not in seen:
            seen.add(identity)
            ordered.append((value, identity))
    if primary_identity not in seen:
        ordered.insert(0, (primary.file_path, primary_identity))
    if len(ordered) < 2:
        for state in _batch_import_states.values():
            if state.import_controller is not None and state.import_controller.state is state:
                state.import_controller.state = None
        _batch_import_states = {}
        return None

    states = [primary]
    next_states: Dict[object, _State] = {}
    for path, identity in ordered:
        if identity == primary_identity:
            continue
        state = _batch_import_states.get(identity) or _State()
        if not state.load(path, "mesh", cat_def):
            continue
        state.exec_layer = get_asset_execution_layer(
            state.exec_layer,
            "mesh",
            path,
            cat_def.access_mode,
            autosave_debounce_sec=cat_def.autosave_debounce,
        )
        _bind_import_settings_document(state, cat_def, attach_view=False)
        next_states[identity] = state
        states.append(state)

    for key, state in _batch_import_states.items():
        if (key not in next_states
                and not same_path(state.file_path, primary.file_path)
                and state.import_controller is not None
                and state.import_controller.state is state):
            state.import_controller.state = None
    _batch_import_states = next_states
    return _ImportSettingsBatch(tuple(states)) if len(states) > 1 else None


def _bind_import_settings_document(
    state: _State,
    cat_def: AssetCategoryDef,
    *,
    attach_view: bool = True,
) -> None:
    """Project one editable source asset into DocumentRegistry."""
    from infernux.engine.interaction import (
        DocumentCapability,
        DocumentKey,
        DocumentKind,
        DocumentRegistry,
    )

    registry = DocumentRegistry.instance()
    if (
        cat_def.access_mode is not AssetAccessMode.READ_ONLY_RESOURCE
        or not cat_def.editable_fields
        or state.settings is None
    ):
        if attach_view:
            registry.detach_view("inspector")
        state.document_id = ""
        state.import_controller = None
        return

    guid = str((state.meta or {}).get("guid", "") or "").strip()
    if not guid:
        state.document_id = ""
        state.import_controller = None
        return
    key = DocumentKey.asset(DocumentKind.IMPORT_SETTINGS, guid)
    title = f"{os.path.basename(state.file_path)} Import Settings"
    existing = registry.get_by_key(key)
    if existing is not None:
        controller = existing.controller
        if not isinstance(controller, _ImportSettingsController):
            raise RuntimeError("import-settings document has an incompatible controller")
        controller.refresh_clean_source(state.settings)
        registry.update_metadata(
            existing.document_id,
            title=title,
            resource_path=state.file_path,
            capabilities=DocumentCapability.SAVE | DocumentCapability.DISCARD,
            controller=controller,
        )
        document = existing
    else:
        controller = _ImportSettingsController(
            state.category,
            state.file_path,
            state.settings,
        )
        document = registry.create(
            DocumentKind.IMPORT_SETTINGS,
            title,
            key=key,
            resource_path=state.file_path,
            capabilities=DocumentCapability.SAVE | DocumentCapability.DISCARD,
            controller=controller,
        )
        controller.document_id = document.document_id

    controller.bind(file_path=state.file_path, exec_layer=state.exec_layer, state=state)
    state.document_id = document.document_id
    state.import_controller = controller
    state.settings = controller.settings
    state.disk_settings = controller.disk_settings
    if attach_view:
        registry.attach_view(document.document_id, "inspector")


def _bind_editable_resource_document(
    state: _State,
    cat_def: AssetCategoryDef,
) -> None:
    """Bind supported directly editable assets to one stable document."""
    from infernux.engine.interaction import (
        AuthoringDocumentController,
        DocumentKey,
        DocumentKind,
        DocumentRegistry,
        ensure_editable_resource_document,
    )

    kind_by_category = {
        "material": DocumentKind.MATERIAL,
        "data_asset": DocumentKind.DATA_ASSET,
        "physic_material": DocumentKind.PHYSIC_MATERIAL,
        "render_texture": DocumentKind.RENDER_TEXTURE,
        "render_effect": DocumentKind.RENDER_EFFECT,
        "animclip": DocumentKind.ANIMATION_CLIP,
        "animclip3d": DocumentKind.ANIMATION_CLIP,
    }
    document_kind = kind_by_category.get(state.category)
    if (
        cat_def.access_mode is AssetAccessMode.READ_WRITE_RESOURCE
        and document_kind is None
    ):
        raise RuntimeError(
            f"read-write asset category '{state.category}' has no document contract"
        )
    if (
        cat_def.access_mode is not AssetAccessMode.READ_WRITE_RESOURCE
        or state.settings is None
        or (
            state.category == "animclip3d"
            and bool(state.extra.get("embedded_model_take"))
        )
        or not callable(getattr(state.settings, "serialize_document", None))
        or not callable(getattr(state.settings, "deserialize_document", None))
    ):
        return

    registry = DocumentRegistry.instance()
    guid = str((state.meta or {}).get("guid", "") or "")
    existing = registry.get_by_key(DocumentKey.asset(document_kind, guid)) if guid else None
    if state.category == "animclip" and existing is not None and isinstance(existing.controller, AuthoringDocumentController):
        state.document_id = existing.document_id
        state.resource_controller = existing.controller
        state.settings = existing.controller.resource
        registry.attach_view(existing.document_id, "inspector")
        return

    resource = state.settings
    controller_state = state
    on_restored = None
    if state.category == "material":
        resource = state.extra.get("native_mat")
        controller_state = None
        from .inspector_material import notify_material_document_restored

        on_restored = notify_material_document_restored

    controller = ensure_editable_resource_document(
        category=state.category,
        document_kind=document_kind,
        file_path=state.file_path,
        resource=resource,
        guid=guid,
        title=os.path.basename(state.file_path),
        view_id="inspector",
        exec_layer=state.exec_layer,
        state=controller_state,
        autosave_debounce_sec=cat_def.autosave_debounce,
        on_restored=on_restored,
    )
    state.document_id = controller.document_id
    state.resource_controller = controller
    if state.category != "material":
        state.settings = controller.resource


def _apply_editable_resource_document(
    state: _State,
    document: dict,
    *,
    edit_key: str,
    description: str,
) -> bool:
    controller = state.resource_controller
    if controller is None or not state.document_id:
        raise RuntimeError(
            f"{state.category} edit requires an editable resource document"
        )
    return bool(
        controller.apply_document(
            document,
            view_id="inspector",
            edit_key=edit_key,
            description=description,
        )
    )


def _bind_asset_document(state: _State, cat_def: AssetCategoryDef) -> None:
    if state.category == "scene":
        from infernux.engine.interaction import DocumentRegistry
        registry = DocumentRegistry.instance()
        document = registry.get_by_key(state.settings)
        state.document_id = document.document_id if document else ""
        if document:
            registry.attach_view(document.document_id, "inspector")
        else:
            registry.detach_view("inspector")
        return
    _bind_import_settings_document(state, cat_def)
    if not state.document_id:
        _bind_editable_resource_document(state, cat_def)


# ═══════════════════════════════════════════════════════════════════════════
# Category registry
# ═══════════════════════════════════════════════════════════════════════════

_categories: Dict[str, AssetCategoryDef] = {}
_category_owners: Dict[str, str] = {}
_initialized = False


def register_asset_category(
    category_id: str,
    category_def: AssetCategoryDef,
    *,
    owner: str = "",
) -> None:
    """Register or replace an Inspector asset category with plugin owner tracking."""
    _ensure_categories()
    key = str(category_id or "").strip()
    if not key:
        raise ValueError("asset category id must not be empty")
    owner_id = str(owner or "").strip()
    if not owner_id:
        try:
            from infernux.engine.reload.contributions import current_owner

            owner_id = str(current_owner.get() or "").strip()
        except ImportError:
            owner_id = ""
    _categories[key] = category_def
    if owner_id:
        _category_owners[key] = owner_id
    else:
        _category_owners.pop(key, None)


def unregister_asset_category_owner(owner_id: str) -> int:
    """Remove custom asset categories contributed by *owner_id*."""
    target = str(owner_id or "").strip()
    if not target:
        return 0
    removed = 0
    for key, registered_owner in list(_category_owners.items()):
        if registered_owner == target:
            _category_owners.pop(key, None)
            if _categories.pop(key, None) is not None:
                removed += 1
    return removed


def _ensure_categories():
    global _initialized
    if _initialized:
        return
    _initialized = True

    # ── Texture ────────────────────────────────────────────────────────
    _categories["texture"] = AssetCategoryDef(
        display_name="asset.display_texture",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_texture,
        editable_fields=[
            FieldDef("texture_type", "asset.texture_type", WidgetType.COMBO,
                     [("asset.tex_default", TextureType.DEFAULT),
                      ("asset.tex_normalmap", TextureType.NORMAL_MAP),
                      ("asset.tex_ui", TextureType.UI),
                      ("asset.tex_sprite", TextureType.SPRITE),
                      ("asset.tex_data", TextureType.DATA)]),
            FieldDef("srgb", "asset.srgb", WidgetType.CHECKBOX),
            FieldDef("filter_mode", "asset.filter_mode", WidgetType.COMBO,
                     [("asset.filter_point", FilterMode.POINT),
                      ("asset.filter_bilinear", FilterMode.BILINEAR),
                      ("asset.filter_trilinear", FilterMode.TRILINEAR)]),
            FieldDef("wrap_mode", "asset.wrap_mode", WidgetType.COMBO,
                     [("asset.wrap_repeat", WrapMode.REPEAT),
                      ("asset.wrap_clamp", WrapMode.CLAMP),
                      ("asset.wrap_mirror", WrapMode.MIRROR)]),
            FieldDef("generate_mipmaps", "asset.generate_mipmaps", WidgetType.CHECKBOX),
            FieldDef("aniso_level", "asset.aniso_level", WidgetType.COMBO,
                     [("asset.aniso_device_max", -1), ("asset.aniso_off", 0)]
                     + [(str(level), level) for level in (2, 4, 8, 16)]),
            FieldDef("format", "asset.texture_format", WidgetType.COMBO,
                     [("asset.format_auto", TextureFormat.AUTO),
                      ("RGBA8 (32-bit)", TextureFormat.RGBA8),
                      ("RGBA4444 (16-bit)", TextureFormat.RGBA4444),
                      ("RGBA16 UNorm (64-bit)", TextureFormat.RGBA16_UNORM),
                      ("RGBA16 Float (64-bit)", TextureFormat.RGBA16_FLOAT),
                      ("RGBA32 Float (128-bit)", TextureFormat.RGBA32_FLOAT)]),
            FieldDef("compression", "asset.texture_compression", WidgetType.COMBO,
                     [("asset.compression_auto", TextureCompression.AUTO),
                      ("asset.compression_none", TextureCompression.NONE),
                      ("BC1", TextureCompression.BC1),
                      ("BC3", TextureCompression.BC3),
                      ("BC4", TextureCompression.BC4),
                      ("BC5", TextureCompression.BC5)]),
            FieldDef("compression_quality", "asset.texture_compression_quality", WidgetType.COMBO,
                     [("asset.quality_fast", TextureCompressionQuality.FAST),
                      ("asset.quality_normal", TextureCompressionQuality.NORMAL),
                      ("asset.quality_high", TextureCompressionQuality.HIGH)]),
            FieldDef("max_size", "asset.max_size", WidgetType.COMBO,
                     [(str(s), s) for s in
                      (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)] + [("asset.size_unlimited", 0)]),
        ],
        custom_header_fn=_render_texture_preview,
        custom_body_fn=_render_sprite_body,
    )

    # ── Audio ──────────────────────────────────────────────────────────
    _categories["audio"] = AssetCategoryDef(
        display_name="asset.display_audio",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_audio,
        editable_fields=[
            FieldDef("force_mono", "asset.force_mono", WidgetType.CHECKBOX),
            FieldDef("load_type", "asset.audio_load_type", WidgetType.COMBO,
                     [("asset.audio_decompress_on_load", "decompress_on_load"),
                      ("asset.audio_streaming", "streaming")]),
            FieldDef("load_in_background", "asset.audio_load_in_background", WidgetType.CHECKBOX),
            FieldDef(
                "compression_format", "asset.audio_compression_format", WidgetType.COMBO,
                [("asset.audio_compression_pcm", AudioCompressionFormat.PCM),
                 ("asset.audio_compression_vorbis", AudioCompressionFormat.VORBIS),
                 ("asset.audio_compression_adpcm", AudioCompressionFormat.ADPCM)],
            ),
            FieldDef(
                "quality", "asset.audio_quality", WidgetType.FLOAT,
                float_speed=0.01, float_range=(0.0, 1.0),
            ),
        ],
        extra_meta_keys=["file_size", "extension"],
        custom_header_fn=_render_audio_header,
    )

    # ── Shader ─────────────────────────────────────────────────────────
    _categories["shader"] = AssetCategoryDef(
        display_name="asset.display_shader",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_shader,
        custom_body_fn=_render_shader_body,
    )

    _categories["font"] = AssetCategoryDef(
        display_name="asset.display_font",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_font,
        custom_body_fn=_render_font_body,
        extra_meta_keys=["file_size", "extension"],
    )

    # ── Mesh ─────────────────────────────────────────────────────────────────
    _categories["mesh"] = AssetCategoryDef(
        display_name="asset.display_mesh",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_mesh,
        editable_fields=[
            FieldDef(spec["name"], spec["label"],
                     {"float": WidgetType.FLOAT, "int": WidgetType.INT,
                      "bool": WidgetType.CHECKBOX, "enum": WidgetType.COMBO}[spec["type"]],
                     combo_entries=[(choice["label"], choice["value"]) for choice in spec.get("choices", [])],
                     page=spec["page"],
                     float_speed=spec.get("step", 0.001),
                     float_range=tuple(spec["display_range"]) if "display_range" in spec else None)
            for spec in mesh_import_settings_schema()["fields"]
            if spec["type"] not in {"material_remaps", "animation_clips", "animation_clip_extras",
                                    "rig_root_node", "rig_definition_guid", "rig_definition_id", "exposed_bones",
                                    "humanoid_bone_overrides"}
        ],
        custom_header_fn=_render_mesh_header,
        custom_body_fn=_render_model_import_pages,
        extra_meta_keys=[
            "mesh_count",
            "vertex_count",
            "index_count",
            "source_unit_scale",
            "effective_scale",
            "material_slot_count",
            "bone_count",
            "bone_names_csv",
            "skeleton_node_names",
            "published_humanoid_rig",
            "animation_count",
            "animation_names_csv",
        ],
        show_header=False,
    )

    from .scene_asset_inspector import inspect_scene_asset, render_scene_asset
    _categories["scene"] = AssetCategoryDef(
        display_name="asset.display_scene",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=inspect_scene_asset,
        custom_body_fn=render_scene_asset,
        show_header=False,
    )

    # ── Material ───────────────────────────────────────────────────────
    _categories["material"] = AssetCategoryDef(
        display_name="asset.display_material",
        access_mode=AssetAccessMode.READ_WRITE_RESOURCE,
        load_fn=_load_material,
        refresh_fn=_refresh_material,
        custom_body_fn=_render_material_body,
        autosave_debounce=0.35,
    )

    _categories["data_asset"] = AssetCategoryDef(
        display_name="asset.display_data_asset",
        access_mode=AssetAccessMode.READ_WRITE_RESOURCE,
        load_fn=_load_data_asset,
        custom_body_fn=_render_data_asset_body,
        autosave_debounce=0.35,
    )

    _categories["render_effect"] = AssetCategoryDef(
        display_name="asset.display_render_effect",
        access_mode=AssetAccessMode.READ_WRITE_RESOURCE,
        load_fn=_load_render_effect,
        custom_body_fn=_render_render_effect_body,
        autosave_debounce=0.5,
    )

    _categories["physic_material"] = AssetCategoryDef(
        display_name="asset.display_physic_material",
        access_mode=AssetAccessMode.READ_WRITE_RESOURCE,
        load_fn=_load_physic_material,
        custom_body_fn=_render_physic_material_body,
        autosave_debounce=0.2,
    )

    from .render_texture_inspector import load_document, render_body, render_preview
    _categories["render_texture"] = AssetCategoryDef(
        display_name="asset.display_render_texture",
        access_mode=AssetAccessMode.READ_WRITE_RESOURCE,
        load_fn=load_document,
        custom_header_fn=render_preview,
        custom_body_fn=render_body,
        autosave_debounce=0.35,
    )

    # ── Prefab ─────────────────────────────────────────────────────────
    _categories["prefab"] = AssetCategoryDef(
        display_name="asset.display_prefab",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_prefab,
        custom_header_fn=_render_prefab_preview,
        custom_body_fn=_render_prefab_body,
        autosave_debounce=0.5,
    )

    # ── Animation Clip ─────────────────────────────────────────────────
    _categories["animclip"] = AssetCategoryDef(
        display_name="asset.display_animclip",
        access_mode=AssetAccessMode.READ_WRITE_RESOURCE,
        load_fn=_load_animclip,
        custom_body_fn=_render_animclip_body,
        autosave_debounce=0.5,
    )

    # ── 3D Animation Clip ──────────────────────────────────────────────
    _categories["animclip3d"] = AssetCategoryDef(
        display_name="asset.display_animclip3d",
        access_mode=AssetAccessMode.READ_WRITE_RESOURCE,
        load_fn=_load_animclip3d,
        custom_body_fn=_render_animclip3d_body,
        autosave_debounce=0.5,
    )

    # ── Animation State Machine ────────────────────────────────────────
    _categories["animfsm"] = AssetCategoryDef(
        display_name="asset.display_animfsm",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_animfsm,
        custom_body_fn=_render_animfsm_body,
        autosave_debounce=0.5,
    )

    _categories["animtimeline"] = AssetCategoryDef(
        display_name="asset.display_animtimeline",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_animtimeline,
        custom_body_fn=_render_animtimeline_body,
    )

    # ── Timeline State Machine (.timelinefsm) ──────────────────────────
    _categories["timelinefsm"] = AssetCategoryDef(
        display_name="asset.display_timelinefsm",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_animfsm,
        custom_body_fn=_render_animfsm_body,
    )

    _categories["particle_graph"] = AssetCategoryDef(
        display_name="asset.display_particlegraph",
        access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
        load_fn=_load_particlegraph,
        custom_body_fn=_render_particlegraph_body,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Per-category loaders
# ═══════════════════════════════════════════════════════════════════════════


def _load_texture(path: str):
    return read_texture_import_settings(path), {"preview_height": 200.0}


def _load_audio(path: str):
    from infernux.lib import _Infernux

    settings = read_audio_import_settings(path)
    return settings, _Infernux._inspect_audio_file(path)


def _load_identity_asset(path: str):
    return {"path": path}, {}


def _load_animtimeline(path: str):
    from infernux.core.animation_timeline import AnimationTimeline
    timeline = AnimationTimeline.load(path)
    return (timeline, {}) if timeline is not None else None


def _open_animation_editor(ctx, state, document_kind):
    if ctx.button(t("asset.open_editor")):
        from infernux.engine.interaction import DocumentOpenStatus, EditorInteractionCore
        opened = EditorInteractionCore.instance().document_open.open_resource(document_kind, state.file_path)
        if opened.status is DocumentOpenStatus.FAILED:
            raise RuntimeError(opened.message)


def _render_animtimeline_body(ctx, panel, state):
    from infernux.engine.interaction import DocumentKind
    timeline = state.settings
    for key, value in (("animtimeline_editor.name", timeline.name),
                       ("asset.timeline_duration", f"{timeline.duration:.2f} s"),
                       ("asset.timeline_tracks", "1 · Transform"),
                       ("asset.timeline_keys", str(len(timeline.keyframes)))):
        field_label(ctx, t(key))
        ctx.readonly_field(f"##timeline_{key}", value)
    _open_animation_editor(ctx, state, DocumentKind.TIMELINE)


def _load_shader(path: str):
    from infernux.core.assets import AssetManager

    guid = AssetManager._get_guid_from_path(path) or ""
    return ShaderAssetInfo.from_path(path, guid=guid), {}


def _load_font(path: str):
    from infernux.core.assets import AssetManager

    guid = AssetManager._get_guid_from_path(path) or ""
    return FontAssetInfo.from_path(path, guid=guid), {}


def _load_mesh(path: str):
    return read_mesh_import_settings(path), {}


def _load_material(path: str):
    from infernux.core.material import Material
    mat = Material.load(path)
    if mat is None:
        return None
    native = mat.native
    cached = native.serialize_document()
    old_prop_names = set(cached.get("properties", {}).keys())
    _sync_material_shader_metadata(cached)
    new_prop_names = set(cached.get("properties", {}).keys())
    if new_prop_names != old_prop_names:
        # Vertex/fragment shader sync added new properties — push them to the
        # native C++ material so the UBO picks up the correct default values.
        native.deserialize_document(cached)
    return mat, {
        "native_mat": native,
        "cached_data": cached,
        "cached_json": json.dumps(cached),
        "shader_cache": {".vert": None, ".frag": None},
        "shader_sync_key": "",
        "_applied_version": native.get_version(),
    }


def _load_data_asset(path: str):
    from infernux.core.data_asset import DataAsset

    return DataAsset.load(path), {}


def _render_data_asset_value(
    ctx: InxGUIContext,
    owner,
    field_name: str,
    metadata,
    current_value,
    label_width: float,
    widget_path: str,
):
    """Render one serialized value and return ``(value, changed)``."""
    from infernux.components.fields import FieldType, get_raw_field_value, get_serialized_fields
    from ._inspector_list_field import (
        _render_list_field,
        _render_serializable_asset_reference,
    )
    from .inspector_utils import (
        has_field_changed,
        pretty_field_name,
        render_compact_section_header,
        render_serialized_field,
    )

    field_type = metadata.field_type
    label = metadata.display_name_key
    label = t(label) if label else pretty_field_name(field_name)

    if metadata.readonly:
        from .field_draw import draw_field
        draw_field(ctx, metadata, current_value, label_width=label_width,
                   widget_id=f"##{widget_path}", display_name=label, on_change=lambda value: None, show_metadata=False)
        return current_value, False

    if field_type == FieldType.LIST:
        selected = current_value

        def _changed(_owner, _name, _old, new_value):
            nonlocal selected
            selected = copy.deepcopy(new_value)

        _render_list_field(
            ctx,
            owner,
            widget_path,
            metadata,
            current_value,
            label_width,
            display_name=label,
            on_change=_changed,
        )
        return selected, selected != current_value

    if field_type in {
        FieldType.MATERIAL,
        FieldType.TEXTURE,
        FieldType.SHADER,
        FieldType.ASSET,
    }:
        selected = _render_serializable_asset_reference(
            ctx,
            widget_path,
            field_name,
            metadata,
            current_value,
            label_width,
        )
        return selected, has_field_changed(field_type, current_value, selected)

    if field_type == FieldType.SERIALIZABLE_OBJECT:
        value_type = (
            type(current_value)
            if current_value is not None
            else metadata.serializable_class
        )
        if value_type is None:
            field_label(ctx, label, label_width)
            ctx.label(t("inspector.unknown_type"))
            return current_value, False
        header = f"{label} ({value_type.__name__})"
        if not render_compact_section_header(ctx, header, level="secondary"):
            return current_value, False
        if current_value is None:
            if ctx.button(
                f"{t('asset.data_asset_create_value')}##{widget_path}_create"
            ):
                return value_type(), True
            return current_value, False

        nested = copy.deepcopy(current_value)
        nested_fields = get_serialized_fields(value_type)
        nested_width = max_label_w(
            ctx,
            [
                t(meta.display_name_key)
                if meta.display_name_key
                else pretty_field_name(name)
                for name, meta in nested_fields.items()
                if not meta.hidden
            ],
        ) if nested_fields else 0.0
        changed = False
        for nested_name, nested_meta in nested_fields.items():
            if nested_meta.hidden:
                continue
            visible_when = nested_meta.visible_when
            if callable(visible_when) and not bool(visible_when(nested)):
                continue
            nested_value = get_raw_field_value(nested, nested_name)
            edited, field_changed = _render_data_asset_value(
                ctx,
                nested,
                nested_name,
                nested_meta,
                nested_value,
                nested_width,
                f"{widget_path}_{nested_name}",
            )
            if field_changed and not nested_meta.readonly:
                setattr(nested, nested_name, edited)
                changed = True
        return nested if changed else current_value, changed

    edited = render_serialized_field(
        ctx,
        f"##{widget_path}",
        label,
        metadata,
        current_value,
        label_width,
    )
    return edited, has_field_changed(field_type, current_value, edited)


def _render_data_asset_body(ctx: InxGUIContext, panel, state: _State):
    del panel
    from infernux.components.fields import get_raw_field_value, get_serialized_fields
    from infernux.core.data_asset import DataAsset
    from .inspector_utils import pretty_field_name, render_info_text, render_section_kicker

    asset = state.settings
    if not isinstance(asset, DataAsset):
        ctx.label(t("asset.invalid_data_asset"))
        return
    fields = get_serialized_fields(type(asset))
    visible_fields = [
        (name, metadata)
        for name, metadata in fields.items()
        if not metadata.hidden
        and (
            not callable(metadata.visible_when)
            or bool(metadata.visible_when(asset))
        )
    ]
    label_width = max_label_w(
        ctx,
        [
            t(metadata.display_name_key)
            if metadata.display_name_key
            else pretty_field_name(name)
            for name, metadata in visible_fields
        ],
    ) if visible_fields else 0.0

    for field_name, metadata in visible_fields:
        if metadata.space > 0.0:
            ctx.dummy(0.0, float(metadata.space) * editor_dpi_scale(ctx))
        if metadata.header:
            render_section_kicker(ctx, t(metadata.header))
        current_value = get_raw_field_value(asset, field_name)
        edited, changed = _render_data_asset_value(
            ctx,
            asset,
            field_name,
            metadata,
            current_value,
            label_width,
            f"data_asset_{field_name}",
        )
        if changed and not metadata.readonly:
            draft = asset.instantiate()
            setattr(draft, field_name, edited)
            _apply_editable_resource_document(
                state,
                draft.serialize_document(),
                edit_key=f"data_asset.{field_name}",
                description=f"Set {field_name}",
            )
        if metadata.info_text:
            render_info_text(
                ctx,
                t(metadata.info_text)
                if "." in metadata.info_text
                else metadata.info_text,
            )


def _load_render_effect(path: str):
    from infernux.core.assets import AssetManager
    from infernux.renderstack.render_effect import (
        EditableRenderEffectGroup,
        RenderEffect,
    )

    if path.lower().endswith(".effect"):
        database = AssetManager.require_asset_database()
        guid = str(database.get_guid_from_path(path) or "")
        effect = (
            AssetManager.load_by_guid(guid, asset_type=RenderEffect)
            if guid else None
        )
        return (effect, {"document_kind": "effect"}) if effect is not None else None

    from pathlib import Path
    from infernux.renderstack.render_effect_asset import (
        RenderEffectGroupAsset,
        parse_render_effect_document,
    )

    document = parse_render_effect_document(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, RenderEffectGroupAsset):
        return None
    guid = AssetManager._get_guid_from_path(path) or ""
    return EditableRenderEffectGroup(
        document,
        file_path=path,
        guid=guid,
    ), {"document_kind": "group"}


def _load_physic_material(path: str):
    from infernux.core.physic_material import PhysicMaterial
    material = PhysicMaterial.load(path)
    return (material, {}) if material is not None else None


def _apply_physic_material_edit(state: _State, field_name: str, value) -> bool:
    material = state.settings
    old_document = material.serialize_document()
    if old_document[field_name] == value:
        return False
    new_document = dict(old_document)
    new_document[field_name] = value
    controller = getattr(state, "resource_controller", None)
    document_id = str(getattr(state, "document_id", "") or "")
    if controller is None or not document_id:
        return False
    return controller.apply_document(
        new_document,
        view_id="inspector",
        edit_key=field_name,
        description=f"Set PhysicMaterial {field_name}",
    )


def _render_physic_material_body(ctx: InxGUIContext, panel, state: _State):
    del panel
    from .inspector_utils import render_compact_section_header

    material = state.settings
    if material is None:
        return
    if not render_compact_section_header(ctx, t("asset.physic_material_properties"), level="secondary"):
        return

    labels = [
        t("asset.friction"), t("asset.bounciness"),
        t("asset.friction_combine"), t("asset.bounce_combine"),
    ]
    label_width = max_label_w(ctx, labels)
    field_label(ctx, labels[0], label_width)
    friction = ctx.drag_float("##physic_friction", float(material.friction), 0.01, 0.0, 1.0)
    if friction != material.friction:
        _apply_physic_material_edit(state, "friction", friction)

    field_label(ctx, labels[1], label_width)
    bounciness = ctx.drag_float("##physic_bounciness", float(material.bounciness), 0.01, 0.0, 1.0)
    if bounciness != material.bounciness:
        _apply_physic_material_edit(state, "bounciness", bounciness)

    combine_labels = [
        t("asset.combine_average"), t("asset.combine_minimum"),
        t("asset.combine_multiply"), t("asset.combine_maximum"),
    ]
    field_label(ctx, labels[2], label_width)
    friction_combine = ctx.combo("##physic_friction_combine", int(material.friction_combine), combine_labels)
    if friction_combine != material.friction_combine:
        _apply_physic_material_edit(state, "friction_combine", friction_combine)

    field_label(ctx, labels[3], label_width)
    bounce_combine = ctx.combo("##physic_bounce_combine", int(material.bounce_combine), combine_labels)
    if bounce_combine != material.bounce_combine:
        _apply_physic_material_edit(state, "bounce_combine", bounce_combine)


def _load_prefab(path: str):
    """Load a .prefab file into its data-only inspector representation.

    The previous implementation instantiated a hidden preview scene and then
    routed the prefab through the full object inspector. That path re-used
    editor-only object rendering on non-active temporary scene objects and
    allocated a new native scene for each selection, which is not safe with
    the current SceneManager API surface.
    """
    from infernux.engine.prefab_manager import _read_resolved_prefab_document
    from infernux.engine.prefab_variant import variant_property_modifications

    dependencies = {}
    data = _read_resolved_prefab_document(path, dependencies=dependencies)
    root_json = data["root_object"]
    root_copy = copy.deepcopy(root_json)
    return root_copy, {
        "prefab_path": path,
        "prefab_envelope": data,
        "prefab_dependencies": tuple(dependencies),
        "variant_modifications": variant_property_modifications(data) if "variant" in data else (),
        "root_name": root_copy.get("name", "GameObject"),
        "node_count": _count_prefab_nodes(root_copy),
        "component_count": _count_prefab_components(root_copy),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Prefab body — exact same components rendering as hierarchy instances
# ═══════════════════════════════════════════════════════════════════════════

def _render_prefab_body(ctx: InxGUIContext, panel, state: _State):
    """Render a safe prefab summary plus Prefab Mode entry point.

    Inline full-object rendering is intentionally disabled here for stability.
    Prefab editing remains available through Prefab Mode.
    """
    from .inspector_utils import render_info_text, render_compact_section_header

    prefab_root = state.settings
    if not isinstance(prefab_root, dict):
        ctx.label(t("asset.invalid_prefab"))
        return

    def _open_prefab_mode():
        from infernux.engine.interaction import EditorInteractionCore

        interaction = EditorInteractionCore.instance()
        if interaction is not None:
            interaction.prefabs.open(path=state.extra["prefab_path"])

    ctx.dummy(0, 4)
    ctx.push_style_color(ImGuiCol.Button, *Theme.PREFAB_BTN_NORMAL)
    ctx.push_style_color(ImGuiCol.ButtonHovered, *Theme.PREFAB_BTN_HOVERED)
    ctx.push_style_color(ImGuiCol.ButtonActive, *Theme.PREFAB_BTN_ACTIVE)
    try:
        ctx.button(t("asset.open_prefab_mode"), _open_prefab_mode, -1, 32)
    finally:
        ctx.pop_style_color(3)

    ctx.dummy(0, 8)
    render_info_text(ctx, t("asset.prefab_safe_mode"))
    ctx.separator()
    ctx.dummy(0, 4)

    labels = [
        t("asset.prefab_root"),
        t("asset.prefab_nodes"),
        t("asset.prefab_components_count"),
        t("asset.prefab_scripts_count"),
        t("asset.prefab_path"),
    ]
    lw = max_label_w(ctx, labels)

    root_name = state.extra.get("root_name", prefab_root.get("name", "GameObject"))
    component_count = state.extra.get("component_count", 0)
    script_count = _count_prefab_script_components(prefab_root)
    node_count = state.extra.get("node_count", 1)

    field_label(ctx, t("asset.prefab_root"), lw)
    ctx.label(str(root_name))
    field_label(ctx, t("asset.prefab_nodes"), lw)
    ctx.label(str(node_count))
    field_label(ctx, t("asset.prefab_components_count"), lw)
    ctx.label(str(component_count))
    field_label(ctx, t("asset.prefab_scripts_count"), lw)
    ctx.label(str(script_count))
    field_label(ctx, t("asset.prefab_path"), lw)
    ctx.label(state.extra.get("prefab_path", state.file_path))

    _render_variant_overrides(ctx, state)

    ctx.dummy(0, 6)
    ctx.separator()

    if render_compact_section_header(ctx, t("asset.prefab_root_object"), level="secondary"):
        _render_prefab_root_summary(ctx, prefab_root)

    if render_compact_section_header(ctx, t("asset.prefab_raw_json_preview"), default_open=False, level="secondary"):
        preview = json.dumps(prefab_root, indent=2, ensure_ascii=False)
        if len(preview) > 8000:
            preview = preview[:8000] + "\n..."
        ctx.label(preview)


def _render_variant_overrides(ctx, state):
    document = state.extra["prefab_envelope"]
    if "variant" not in document:
        return
    from infernux.engine.interaction import EditorInteractionCore
    from infernux.engine.scene_manager import SceneFileManager
    from .inspector_utils import render_compact_section_header

    core = EditorInteractionCore.instance()
    files = SceneFileManager.instance()
    asset_guid = str((state.meta or {}).get("guid", "") or "").strip()
    editing_draft = bool(
        files
        and files.is_prefab_mode
        and asset_guid
        and asset_guid.casefold() == str(files.prefab_mode_guid or "").casefold()
    )
    rows = state.extra["variant_modifications"]
    if editing_draft:
        from infernux.engine.interaction import DocumentRegistry
        from infernux.engine.prefab_variant import variant_property_modifications

        owner = DocumentRegistry.instance().require(files.document_id)
        key = (owner.document_id, owner.revision, owner.saved_revision)
        cached = state.extra.get("variant_draft")
        if cached is None or cached[0] != key:
            draft, _, _, _ = files.capture_prefab_mode_document()
            cached = (key, draft, variant_property_modifications(draft))
            state.extra["variant_draft"] = cached
        _, document, rows = cached
    database = core.project_assets.asset_database
    base_path = database.get_path_from_guid(document["variant"]["guid"])
    ctx.separator()
    if not render_compact_section_header(ctx, t("asset.prefab_variant_overrides"), level="secondary"):
        return
    ctx.label(f"{t('asset.prefab_variant_base')}: {os.path.basename(base_path)}")
    ctx.button(t("asset.prefab_variant_locate_base"), lambda: core.prefabs.locate(path=base_path))
    ctx.record_semantic_item("button", t("asset.prefab_variant_locate_base"), True, "asset.prefab.variant.base")
    if not rows:
        ctx.label(t("asset.prefab_variant_no_overrides"))
        return
    for item in rows:
        path = tuple(item["path"])
        identity = f"{item['object']}.{item['component']}." + ".".join(path)
        ctx.label(f"{item['object_name']} · {'.'.join(path)}")
        ctx.label(f"{t('asset.prefab_variant_base_value')}: {str(item['source_value'])[:160]}")
        ctx.label(f"{t('asset.prefab_variant_own_value')}: {str(item['value'])[:160]}")
        # Capture the displayed revision. The command rejects a stale view
        # instead of reverting an override the user has not seen.
        asset_path = state.file_path
        def revert(item=item, path=path, asset_path=asset_path, document=document, editing_draft=editing_draft):
            from infernux import editor
            if editing_draft:
                editor.defer(lambda: core.prefabs.revert_mode_property(
                    item["object"], item["component"], path, expected_document=document))
            else:
                editor.defer(lambda: core.prefabs.revert_asset_property(
                    asset_path, item["object"], item["component"], path, expected_document=document))
        label = t("asset.prefab_variant_revert")
        ctx.button(f"{label}##variant.{identity}", revert)
        ctx.record_semantic_item("button", label, True, f"asset.prefab.variant.revert.{identity}")


def _count_prefab_nodes(node: dict) -> int:
    total = 1
    for child in node.get("children", []):
        if isinstance(child, dict):
            total += _count_prefab_nodes(child)
    return total


def _count_prefab_components(node: dict) -> int:
    total = len(node.get("components", []))
    for child in node.get("children", []):
        if isinstance(child, dict):
            total += _count_prefab_components(child)
    return total


def _count_prefab_script_components(node: dict) -> int:
    total = sum(
        1 for component in node.get("components", [])
        if isinstance(component, dict) and str(component.get("type_id", "")).startswith("python:")
    )
    for child in node.get("children", []):
        if isinstance(child, dict):
            total += _count_prefab_script_components(child)
    return total


def _render_prefab_root_summary(ctx: InxGUIContext, root: dict):
    transform = root.get("transform", {}) if isinstance(root.get("transform"), dict) else {}
    position = transform.get("position", [0.0, 0.0, 0.0])
    rotation = transform.get("rotation", [0.0, 0.0, 0.0])
    scale = transform.get("scale", [1.0, 1.0, 1.0])
    ctx.label(f"{t('asset.prefab_name')}: {root.get('name', 'GameObject')}")
    ctx.label(f"{t('asset.prefab_active')}: {bool(root.get('active', True))}")
    ctx.label(f"{t('asset.prefab_tag')}: {root.get('tag', 'Untagged')}")
    ctx.label(f"{t('asset.prefab_layer')}: {root.get('layer', 0)}")
    ctx.label(f"{t('asset.prefab_position')}: {position}")
    ctx.label(f"{t('asset.prefab_rotation')}: {rotation}")
    ctx.label(f"{t('asset.prefab_scale')}: {scale}")
    components = root.get("components", [])
    script_count = sum(
        1 for component in components
        if isinstance(component, dict) and str(component.get("type_id", "")).startswith("python:")
    )
    ctx.label(f"{t('asset.prefab_native_components')}: {len(components) - script_count}")
    ctx.label(f"{t('asset.prefab_script_components')}: {script_count}")
    ctx.label(f"{t('asset.prefab_children_count')}: {len(root.get('children', []))}")


# ═══════════════════════════════════════════════════════════════════════════
# Animation Clip loader & body
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Animation State Machine inspector
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Material inspector
# ═══════════════════════════════════════════════════════════════════════════

def _refresh_material(state: _State):
    native = state.extra.get("native_mat")
    if not native:
        return
    current_version = native.get_version()
    # Fast-path: when the only mutations since the last refresh came from
    # the Python-side property editor (sliders, combos, etc.), cached_data
    # is already in sync with the native material.  Skip the expensive
    # native document -> merge -> preview-cache encoding round-trip (~1-7 ms).
    applied_version = state.extra.get("_applied_version", -2)
    if current_version == applied_version:
        return
    state.extra["_applied_version"] = current_version
    document = native.serialize_document()
    _sync_material_shader_metadata(document)
    state.extra["cached_data"] = document
    state.extra["cached_json"] = json.dumps(document)


def _sync_material_shader_metadata(mat_data: dict):
    shaders = mat_data.get("shaders") if isinstance(mat_data.get("shaders"), dict) else {}
    from . import inspector_shader_utils as shader_utils

    vert_shader_id = shaders.get("vertex", "")
    frag_shader_id = shaders.get("fragment", "")
    if vert_shader_id or frag_shader_id:
        shader_utils.sync_all_shader_properties(mat_data, vert_shader_id, frag_shader_id, remove_unknown=True)


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════


def render_asset_inspector(ctx: InxGUIContext, panel,
                           file_path: str, category: str,
                           selected_paths: Tuple[str, ...] = ()):
    """Single entry point for all asset inspectors."""
    if "::subtex:" in file_path:
        category = "texture"
    if "::submesh:" in file_path:
        _render_model_mesh_resource(ctx, panel, file_path)
        return
    _ensure_categories()
    cat_def = _categories.get(category)
    if cat_def is None:
        display_name = str(category or "asset").replace("_", " ").strip().title()
        if not display_name:
            display_name = os.path.splitext(os.path.basename(file_path))[1].lstrip(".").upper() or "Asset"
        cat_def = AssetCategoryDef(
            display_name=display_name,
            access_mode=AssetAccessMode.READ_ONLY_RESOURCE,
            load_fn=_load_identity_asset,
        )
        _categories[category] = cat_def

    if not _state.load(file_path, category, cat_def):
        ctx.label(t("asset.failed_load").format(name=t(cat_def.display_name)))
        ctx.label(file_path)
        errors = AssetLoadErrors.instance()
        if errors is not None:
            errors.render_recovery(ctx, file_path)
        return

    _state.exec_layer = get_asset_execution_layer(
        _state.exec_layer, category, file_path, cat_def.access_mode,
        autosave_debounce_sec=cat_def.autosave_debounce,
    )
    _bind_asset_document(_state, cat_def)
    if category == "mesh":
        batch = _configure_mesh_import_batch(
            _state,
            tuple(selected_paths),
            cat_def,
        )
        if batch is None:
            _state.extra.pop("import_batch", None)
        else:
            _state.extra["import_batch"] = batch
            ctx.label(t("asset.model_multi_selection").format(count=len(batch.states)))
            ctx.separator()

    # ── Header (shared for all categories) ─────────────────────────────
    if cat_def.show_header:
        _render_header(ctx, cat_def, _state)

    # ── Custom header additions (e.g. texture preview) ─────────────────
    if cat_def.custom_header_fn:
        cat_def.custom_header_fn(ctx, panel, _state)

    # ── Body (auto-generated fields or custom) ─────────────────────────
    if cat_def.custom_body_fn:
        cat_def.custom_body_fn(ctx, panel, _state)
    elif cat_def.editable_fields:
        _render_import_fields(ctx, cat_def, _state)

    # ── Footer ─────────────────────────────────────────────────────────
    if (cat_def.access_mode == AssetAccessMode.READ_ONLY_RESOURCE
            and cat_def.editable_fields and not _is_plugin_page_texture(_state)):
        from infernux.engine.interaction import DocumentRegistry

        registry = DocumentRegistry.instance()
        batch = _state.extra.get("import_batch")
        document_ids = (
            tuple(controller.document_id for controller in batch.controllers)
            if isinstance(batch, _ImportSettingsBatch)
            else ((_state.document_id,) if _state.document_id else ())
        )
        saving = (isinstance(batch, _ImportSettingsBatch) and batch.is_applying()) or any(
            registry.is_save_pending(document_id) for document_id in document_ids
        )
        dirty = bool(batch.dirty_document_ids()) if isinstance(batch, _ImportSettingsBatch) else _state.is_dirty()
        if saving:
            ctx.label(t("asset.import_progress.model_processing") if category == "mesh"
                      else t("asset.import_progress.processing"))
        render_apply_revert(
            ctx, dirty and not saving,
            on_apply=lambda: _on_apply(),
            on_revert=_on_revert,
            semantic_prefix=f"asset.{category}.import",
        )
    elif cat_def.access_mode == AssetAccessMode.READ_WRITE_RESOURCE:
        if _state.resource_controller is not None:
            if _state.resource_controller.autosave_on_close:
                _state.resource_controller.flush_autosave()
        elif _state.exec_layer:
            _state.exec_layer.flush_rw_autosave()


def invalidate():
    """Reset all inspector state (called on selection change)."""
    from infernux.engine.interaction import ContinuousEditService, DocumentRegistry

    ContinuousEditService.instance().commit_owner("inspector")
    if _state.resource_controller is not None and _state.resource_controller.autosave_on_close:
        _state.resource_controller.flush_autosave(force=True)
    for controller in tuple(_state.extra.get("linked_resource_controllers", {}).values()):
        controller.flush_autosave(force=True)
    DocumentRegistry.instance().detach_view("inspector")
    if _state.category == "texture" and _state.file_path:
        from .asset_resource_preview import invalidate_live_texture_preview
        invalidate_live_texture_preview(_state.file_path)
    if _state.category == "material" and _state.file_path:
        from .asset_resource_preview import invalidate_live_material_preview
        from infernux.core.assets import AssetManager

        if not AssetManager.has_pending_local_revision(_state.file_path):
            invalidate_live_material_preview(_state.file_path)
    if _state.category == "audio":
        _stop_audio_preview()
    for state in _batch_import_states.values():
        if state.import_controller is not None:
            state.import_controller.state = None
    _batch_import_states.clear()
    _state.reset()
    _sprite_state.reset()


def invalidate_asset(path: str, *, keep_view: bool = False):
    """Clear inspector cache if *path* is the currently inspected asset.

    Call this when an asset file is deleted so that re-creating a file with
    the same name performs a fresh load instead of reusing stale cached data.
    A MODIFIED notification keeps the current model tab while replacing data.
    """
    if not path:
        return
    for key, state in tuple(_batch_import_states.items()):
        if same_path(state.file_path, path):
            if state.import_controller is not None:
                state.import_controller.state = None
            _batch_import_states.pop(key, None)
    if not _state.file_path:
        return
    if same_path(_state.file_path, path) or (
        _state.category == "prefab" and any(same_path(source, path)
                                            for source in _state.extra.get("prefab_dependencies", ()))
    ):
        from infernux.engine.interaction import ContinuousEditService

        ContinuousEditService.instance().commit_owner("inspector")
        for controller in tuple(
            _state.extra.get("linked_resource_controllers", {}).values()
        ):
            controller.flush_autosave(force=True)
        if _state.category in {"texture", "material"}:
            from .asset_resource_preview import (
                invalidate_live_material_preview,
                invalidate_live_texture_preview,
            )
            if _state.category == "texture":
                invalidate_live_texture_preview(_state.file_path)
            else:
                invalidate_live_material_preview(_state.file_path)
        _state.reset(keep_view=keep_view)


# ═══════════════════════════════════════════════════════════════════════════
# Shared rendering helpers
# ═══════════════════════════════════════════════════════════════════════════


# ── Apply / Revert actions ─────────────────────────────────────────────


# ═══════════════════════════════════════════════════════════════════════════
# Mesh — info section (custom_header_fn)
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Sprite slice editor (SPRITE-mode custom body)
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Texture — preview section (custom_header_fn)
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Shader — custom body (path editing + source preview)
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Material — custom body (delegates to inspector_material)
# ═══════════════════════════════════════════════════════════════════════════



from ._asset_details_animation import (  # noqa: E402, F401
    _load_animclip,
    _render_animclip_body,
    _load_animclip3d,
    _render_animclip3d_body,
    _resolve_authoring_texture_path,
    _safe_mtime_ns,
    _animclip_texture_stamp,
    _read_animclip_preview_settings,
    _sprite_frame_imgui_uv,
    _ensure_animclip_preview_texture,
    _render_animclip_preview,
    _load_animfsm,
    _load_particlegraph,
    _render_particlegraph_body,
    _render_animfsm_body,
)
from ._asset_details_sections import (  # noqa: E402, F401
    _render_header,
    _render_file_size,
    _audio_engine,
    _stop_audio_preview,
    _render_audio_header,
    _is_plugin_page_texture,
    _render_import_fields,
    _render_import_field_batch,
    _edit_import_settings,
    _on_apply,
    _on_revert,
    _model_mesh_preview_info,
    _render_model_mesh_resource,
    _render_mesh_header,
    _model_page_fields,
    _render_model_import_pages,
    _render_model_rig_definition,
    _HUMANOID_BONES,
    _render_humanoid_mapping,
    _render_model_animation_clips,
    _render_model_animation_clip_extras,
    _render_model_material_search,
    _model_material_diagnostic_messages,
    _render_model_materials,
    _request_model_material_extraction,
    _render_prefab_preview,
    _render_mesh_info,
    _SpriteEditorState,
    _sprite_state,
    _selected_sprite_frame_index,
    _sprite_selection_after,
    _select_sprite_frame,
    _ensure_sprite_texture,
    _render_sprite_body,
    _valid_sprite_grid,
    _auto_slice,
    _auto_slice_and_save,
    _auto_save_sprite,
    _collect_dividers,
    _fit_sprite_zoom,
    _clamp_sprite_pan,
    _hit_test_sprite_frame_edge,
    _frame_contains_point,
    _begin_frame_edge_drag,
    _commit_frame_edge_drag,
    _apply_frame_edge_drag_preview,
    _render_sprite_preview,
    _PREVIEW_MIN_H,
    _PREVIEW_MAX_H,
    _SPLITTER_H,
    _render_texture_preview,
    _render_shader_body,
    _render_font_body,
    _apply_shader_path,
    _render_shader_source,
    _render_material_body,
    _render_render_effect_body,
)

