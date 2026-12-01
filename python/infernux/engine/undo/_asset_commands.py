"""Undo commands for editor-owned Project asset mutations."""

from __future__ import annotations

import os
import shutil
import tempfile
import copy
from functools import wraps
from dataclasses import dataclass
from collections.abc import Callable
from typing import Any, Optional

from infernux.engine.asset_creation import AssetCreationResult
from infernux.engine.path_utils import (
    is_case_only_rename,
    resolve_destination_path,
    is_path_within,
    path_key,
    resolved_path,
    same_path,
)
from infernux.engine.undo._base import CompoundCommand, UndoCommand


def _defer_asset_content_publication(method):
    @wraps(method)
    def apply(self, *args, **kwargs):
        from infernux.engine.interaction.asset_mutations import AssetMutationService

        service = AssetMutationService.instance()
        if service is None:
            return method(self, *args, **kwargs)
        with service.defer_content_publication():
            return method(self, *args, **kwargs)

    return apply


class ImportSettingsDraftCommand(UndoCommand):
    """Replay one in-memory import-settings edit against its document.

    Import settings are deferred-authoring documents: editing changes the
    draft, while Apply persists the current revision and triggers reimport.
    Consequently this command never marks the active Scene dirty.
    """

    marks_dirty = False
    _is_property_edit = True
    MERGE_WINDOW = 0.3

    def __init__(
        self,
        controller: Any,
        old_settings: Any,
        new_settings: Any,
        *,
        edit_key: str,
        description: str,
    ) -> None:
        super().__init__(description)
        self._controller = controller
        self._old_settings = copy.deepcopy(old_settings)
        self._new_settings = copy.deepcopy(new_settings)
        self._document_id = str(getattr(controller, "document_id", ""))
        self._edit_key = str(edit_key or "")

    def execute(self) -> None:
        self._controller.restore_draft(self._new_settings)

    def undo(self) -> None:
        self._controller.restore_draft(self._old_settings)


    def can_merge(self, other: UndoCommand) -> bool:
        return (
            isinstance(other, ImportSettingsDraftCommand)
            and self._document_id == other._document_id
            and self._edit_key == other._edit_key
            and (other.timestamp - self.timestamp) <= self.MERGE_WINDOW
        )

    def merge(self, other: "ImportSettingsDraftCommand") -> None:
        self._new_settings = copy.deepcopy(other._new_settings)
        self.timestamp = other.timestamp


class EditableDocumentDraftCommand(UndoCommand):
    """Replay a resource document through its current controller."""

    marks_dirty = False
    _is_property_edit = True
    MERGE_WINDOW = 0.3

    def __init__(
        self,
        controller: Any,
        old_document: dict,
        new_document: dict,
        old_revision: int,
        new_revision: int,
        *,
        edit_key: str,
        description: str,
    ) -> None:
        from infernux.engine.interaction.documents import DocumentRegistry

        super().__init__(description)
        self._old_document = copy.deepcopy(old_document)
        self._new_document = copy.deepcopy(new_document)
        self._old_revision = int(old_revision)
        self._new_revision = int(new_revision)
        self._document_id = str(getattr(controller, "document_id", ""))
        self._edit_key = str(edit_key or "")
        self._imported_disk_revision = DocumentRegistry.instance().require(
            self._document_id
        ).imported_disk_revision

    def _current_controller(self):
        from infernux.engine.interaction.documents import DocumentRegistry

        document = DocumentRegistry.instance().require(self._document_id)
        if document.imported_disk_revision != self._imported_disk_revision:
            raise RuntimeError(
                "Cannot replay a whole-document edit after an external resource revision; "
                "edit the current document instead"
            )
        return document.controller

    def _apply_material_or_document(
        self,
        source_document: dict,
        target_document: dict,
        target_revision: int,
    ) -> None:
        controller = self._current_controller()
        if getattr(controller, "category", "") == "material" and self._edit_key:
            from infernux.engine.interaction.documents import DocumentRegistry
            from infernux.engine.undo._property_commands import try_apply_material_document_delta

            resource = getattr(controller, "resource", None)
            if try_apply_material_document_delta(
                resource,
                source_document,
                target_document,
                self._edit_key,
            ):
                on_restored = getattr(controller, "on_restored", None)
                if callable(on_restored):
                    on_restored(resource)
                DocumentRegistry.instance().restore_content_revision(
                    self._document_id,
                    int(target_revision),
                )
                state = getattr(controller, "state", None)
                if state is not None and getattr(state, "resource_controller", None) is controller:
                    state.settings = resource
                schedule = getattr(controller, "schedule_autosave", None)
                if callable(schedule):
                    schedule()
                return
        controller.restore_document(target_document, target_revision)

    def execute(self) -> None:
        self._apply_material_or_document(self._old_document, self._new_document, self._new_revision)

    def undo(self) -> None:
        self._apply_material_or_document(self._new_document, self._old_document, self._old_revision)

    def can_merge(self, other: UndoCommand) -> bool:
        if not (
            isinstance(other, EditableDocumentDraftCommand)
            and self._document_id == other._document_id
            and self._imported_disk_revision == other._imported_disk_revision
            and self._edit_key == other._edit_key
        ):
            return False
        if "@gesture:" in self._edit_key or "@gesture:" in other._edit_key:
            return self._edit_key == other._edit_key
        return (other.timestamp - self.timestamp) <= self.MERGE_WINDOW

    def merge(self, other: "EditableDocumentDraftCommand") -> None:
        self._new_document = copy.deepcopy(other._new_document)
        self._new_revision = other._new_revision
        self.timestamp = other.timestamp


class ProjectAssetRenameCommand(UndoCommand):
    """Replay a GUID-stable asset rename without creating another action."""

    marks_dirty = False

    def __init__(
        self,
        old_path: str,
        new_path: str,
        *,
        asset_database: Any = None,
        on_changed: Optional[Callable[[], None]] = None,
        move_fn: Optional[Callable[[str, str, Any], Optional[str]]] = None,
        description: str = "Rename Asset",
    ) -> None:
        super().__init__(description)
        self._old_path = resolved_path(old_path)
        self._new_path = resolve_destination_path(new_path)
        if same_path(self._old_path, self._new_path) and not is_case_only_rename(self._old_path, self._new_path):
            raise ValueError("asset rename command requires two different paths")
        if not same_path(
            os.path.dirname(self._old_path),
            os.path.dirname(self._new_path),
        ):
            raise ValueError("asset rename command cannot move between directories")
        self._asset_database = asset_database
        self._on_changed = on_changed
        self._move_fn = move_fn

    def _rename(self, source: str, destination: str) -> Optional[str]:
        from infernux.engine.ui import project_file_ops

        return project_file_ops.do_rename(
            source,
            os.path.basename(destination),
            self._asset_database,
            origin="user",
            operation_id=self.operation_id,
        )

    def _apply(self, source: str, destination: str) -> None:
        if not os.path.exists(source):
            raise RuntimeError(f"asset rename source no longer exists: {source}")
        if os.path.exists(destination) and not same_path(source, destination):
            raise RuntimeError(
                f"asset rename destination is occupied by an external change: {destination}"
            )
        result = (
            self._move_fn(source, destination, self._asset_database)
            if self._move_fn is not None
            else self._rename(source, destination)
        )
        if not result or not same_path(result, destination):
            raise RuntimeError(f"asset rename failed: {source} -> {destination}")
        if self._on_changed is not None:
            self._on_changed()

    def execute(self) -> None:
        self._apply(self._old_path, self._new_path)

    def undo(self) -> None:
        self._apply(self._new_path, self._old_path)



class ProjectAssetCreateCommand(UndoCommand):
    """Create one Project asset and preserve its identity across Undo/Redo."""

    marks_dirty = False

    def __init__(
        self,
        current_path: str,
        creator: Callable[[], AssetCreationResult],
        *,
        project_root: str = "",
        backup_root: str = "",
        asset_database: Any = None,
        on_changed: Optional[Callable[[], None]] = None,
        delete_fn: Optional[Callable[[str, Any], bool]] = None,
        import_fn: Optional[Callable[[str, Any], bool]] = None,
        description: str = "Create Asset",
    ) -> None:
        super().__init__(description)
        self._current_path = resolved_path(current_path)
        self._creator = creator
        self._project_root = resolved_path(project_root) if project_root else ""
        self._backup_root = resolved_path(backup_root) if backup_root else ""
        self._asset_database = asset_database
        self._on_changed = on_changed
        self._delete_fn = delete_fn
        self._import_fn = import_fn
        self._created_path = ""
        self._result = AssetCreationResult(False, "Asset creation has not run")
        self._delete_command: Optional[ProjectAssetDeleteCommand] = None

    @property
    def result(self) -> AssetCreationResult:
        return self._result

    @property
    def created_path(self) -> str:
        return self._created_path

    @_defer_asset_content_publication
    def execute(self) -> None:
        if self._delete_command is not None:
            raise RuntimeError("asset creation is already active; use redo to restore it")
        self._result = self._creator()
        if not isinstance(self._result, AssetCreationResult):
            raise TypeError("Project asset creators must return an AssetCreationResult with explicit ownership")
        created_path = resolved_path(self._result.created_path) if self._result.created_path else ""
        if created_path and (
            not same_path(os.path.dirname(created_path), self._current_path)
            or created_path.lower().endswith(".meta")
        ):
            raise RuntimeError("Asset creator returned an item outside its Project directory")
        if not self._result.success:
            from infernux.engine.ui import project_file_ops

            if created_path and os.path.exists(created_path):
                delete = self._delete_fn or project_file_ops.delete_item
                if not delete(created_path, self._asset_database):
                    raise RuntimeError(f"Asset creation failed and its owned item could not be removed: {created_path}")
            raise RuntimeError(self._result.detail or "asset creation failed")
        if not created_path or not os.path.exists(created_path):
            raise RuntimeError("Asset creator did not publish its declared Project item")
        self._created_path = created_path
        self._delete_command = ProjectAssetDeleteCommand(
            [self._created_path],
            project_root=self._project_root,
            backup_root=self._backup_root,
            asset_database=self._asset_database,
            on_deleted=self._on_changed,
            on_restored=self._on_changed,
            delete_fn=self._delete_fn,
            import_fn=self._import_fn,
            description=self.description,
        )
        self._delete_command.capture_owned_identity()
        if self._on_changed is not None:
            try:
                self._on_changed()
            except Exception as refresh_error:
                try:
                    # This is compensation, so do not invoke the same failing
                    # presentation callback while removing the owned asset.
                    self._delete_command._execute(notify=False)
                except Exception as rollback_error:
                    raise ExceptionGroup(
                        "Asset creation refresh failed and rollback also failed",
                        [refresh_error, rollback_error],
                    ) from refresh_error
                self._delete_command.dispose()
                self._delete_command = None
                self._created_path = ""
                raise

    def preflight_undo(self) -> None:
        if self._delete_command is None:
            raise RuntimeError("asset creation has not been executed")
        self._delete_command.preflight_execute()

    @_defer_asset_content_publication
    def undo(self) -> None:
        if self._delete_command is None:
            raise RuntimeError("asset creation has not been executed")
        self._delete_command.execute()

    @_defer_asset_content_publication
    def redo(self) -> None:
        if self._delete_command is None:
            raise RuntimeError("asset creation has not been executed")
        self._delete_command.undo()

    def dispose(self) -> None:
        if self._delete_command is not None:
            self._delete_command.dispose()
            self._delete_command = None


class ProjectAssetTextCommand(UndoCommand):
    """Replace one registered UTF-8 asset through Project history."""

    marks_dirty = False

    def __init__(
        self,
        path: str,
        old_content: str,
        new_content: str,
        *,
        asset_database: Any = None,
        on_changed: Optional[Callable[[], None]] = None,
        description: str = "Edit Text Asset",
    ) -> None:
        super().__init__(description)
        self._path = resolved_path(path)
        self._old_content = str(old_content)
        self._new_content = str(new_content)
        self._asset_database = asset_database
        self._on_changed = on_changed
        if asset_database is None:
            raise ValueError("Text asset history requires an AssetDatabase")
        self._guid = str(asset_database.get_guid_from_path(self._path) or "")
        if not self._guid:
            raise ValueError(f"Text asset history requires a registered identity: {self._path}")
        self._project_root = resolved_path(asset_database.project_root)
        self._resource_type = asset_database.get_resource_type(self._path)

    def _current_path(self) -> str:
        database = self._asset_database
        path = str(database.get_path_from_guid(self._guid) or "")
        if (
            not path
            or not os.path.isfile(path)
            or str(database.get_guid_from_path(path)) != self._guid
        ):
            raise RuntimeError(f"Text asset history identity is no longer available: {self._guid}")
        if database.get_resource_type(path) != self._resource_type:
            raise RuntimeError(f"Text asset history identity changed resource type: {self._guid}")
        path = resolved_path(path)
        if not is_path_within(path, self._project_root, allow_root=False):
            raise RuntimeError(f"Text asset history identity moved outside the project: {self._guid}")
        return path

    def _write_current(self, content: str, expected_content: str) -> None:
        from infernux.core.document_store import read_document_text_snapshot, write_document_text

        path = self._current_path()
        current, state = read_document_text_snapshot(path)
        if current != expected_content:
            raise RuntimeError(f"Text asset history cannot overwrite an external content revision: {self._guid}")
        write_document_text(path, content, expected_file_state=state)

    def _reimport(self) -> None:
        from infernux.core.assets import AssetManager

        path = self._current_path()
        if AssetManager._queue_project_shader_edit(path, self._asset_database):
            return
        result = AssetManager.reimport_asset(
            path,
            database=self._asset_database,
        )
        if not result or not bool(getattr(result, "succeeded", True)):
            detail = str(getattr(result, "error", "") or "asset reimport failed")
            raise RuntimeError(detail)

    def _apply(self, content: str, rollback_content: str) -> None:
        # A rejected conditional write has changed nothing and must never
        # trigger rollback over somebody else's file revision.
        self._write_current(content, rollback_content)
        try:
            self._reimport()
        except Exception as import_error:
            try:
                # Import callbacks can relocate/delete assets. Re-resolve the
                # same identity and only undo the bytes this action wrote.
                self._write_current(rollback_content, content)
                self._reimport()
            except Exception as rollback_error:
                raise ExceptionGroup(
                    "Text asset import failed and its owned edit could not be rolled back",
                    [import_error, rollback_error],
                ) from import_error
            raise
        if self._on_changed is not None:
            self._on_changed()

    def execute(self) -> None:
        self._apply(self._new_content, self._old_content)

    def undo(self) -> None:
        self._apply(self._old_content, self._new_content)



class ProjectPrefabCreateCommand(UndoCommand):
    """Own Prefab asset creation and source-hierarchy linkage as one action."""

    def __init__(
        self,
        asset_command: ProjectAssetCreateCommand,
        capture_linkage: Callable[[], Any],
        restore_linkage: Callable[[Any], None],
        description: str = "Create Prefab",
    ) -> None:
        super().__init__(description)
        if not isinstance(asset_command, ProjectAssetCreateCommand):
            raise TypeError("Prefab creation requires a ProjectAssetCreateCommand")
        if not callable(capture_linkage) or not callable(restore_linkage):
            raise TypeError("Prefab creation requires linkage snapshot callbacks")
        self._asset_command = asset_command
        self._capture_linkage = capture_linkage
        self._restore_linkage = restore_linkage
        self._before_linkage = None
        self._after_linkage = None

    @property
    def result(self) -> Any:
        return self._asset_command.result

    @property
    def created_path(self) -> str:
        return self._asset_command.created_path

    def execute(self) -> None:
        self._before_linkage = self._capture_linkage()
        try:
            self._asset_command.execute()
            self._after_linkage = self._capture_linkage()
        except Exception:
            self._restore_linkage(self._before_linkage)
            try:
                if self._asset_command.created_path:
                    self._asset_command.undo()
            except Exception as cleanup_error:
                from infernux.debug import Debug
                Debug.log_suppressed("AssetCommand.rollback_created_asset", cleanup_error)
            self._before_linkage = None
            self._after_linkage = None
            raise

    def undo(self) -> None:
        if self._before_linkage is None:
            raise RuntimeError("Prefab creation has not executed")
        self._restore_linkage(self._before_linkage)
        self._asset_command.undo()

    def redo(self) -> None:
        if self._after_linkage is None:
            raise RuntimeError("Prefab creation has no committed linkage state")
        self._asset_command.redo()
        self._restore_linkage(self._after_linkage)

    def dispose(self) -> None:
        self._asset_command.dispose()


@dataclass(frozen=True, slots=True)
class _AssetBackupEntry:
    original_path: str
    backup_path: str
    original_meta_path: str
    backup_meta_path: str
    is_directory: bool
    import_paths: tuple[str, ...]


class ProjectAssetDeleteCommand(UndoCommand):
    """Atomically delete and restore Project assets with their GUID metadata."""

    marks_dirty = False

    def __init__(
        self,
        paths: list[str] | tuple[str, ...],
        *,
        project_root: str = "",
        backup_root: str = "",
        asset_database: Any = None,
        on_deleted: Optional[Callable[[], None]] = None,
        on_restored: Optional[Callable[[], None]] = None,
        delete_fn: Optional[Callable[[str, Any], bool]] = None,
        import_fn: Optional[Callable[[str, Any], bool]] = None,
        description: str = "Delete Assets",
    ) -> None:
        super().__init__(description)
        self._project_root = resolved_path(project_root) if project_root else ""
        self._paths = self._normalize_roots(paths)
        if not self._paths:
            raise ValueError("asset delete command requires at least one path")
        if self._project_root:
            for path in self._paths:
                if not is_path_within(path, self._project_root, allow_root=False):
                    raise ValueError(f"asset delete path is outside the project: {path}")
        self._backup_root = resolved_path(backup_root) if backup_root else ""
        self._asset_database = asset_database
        self._on_deleted = on_deleted
        self._on_restored = on_restored
        self._delete_fn = delete_fn or self._delete_asset
        self._import_fn = import_fn or self._import_asset
        self._backup_directory = ""
        self._entries: tuple[_AssetBackupEntry, ...] = ()
        self._disposed = False
        self._owned_identities = None

    def capture_owned_identity(self, *, write_scope=None) -> None:
        """Bind Create/Copy Undo to the asset generation that action produced."""
        from infernux.engine.ui.project_file_ops import asset_mutation_scope
        from infernux.core.asset_types import read_meta_guid

        identities = []
        with asset_mutation_scope(self._paths, directories=self._paths, write_scope=write_scope):
            for root in self._paths:
                paths = [root]
                if os.path.isdir(root):
                    paths.extend(os.path.join(directory, name)
                                 for directory, _directories, names in os.walk(root)
                                 for name in names if not name.lower().endswith(".meta"))
                for path in paths:
                    os.stat(path)
                    guid = read_meta_guid(path) if os.path.isfile(path) else ""
                    identities.append((path, guid, os.path.isdir(path),
                                       None if guid else self._fallback_owned_identity(path)))
        self._owned_identities = tuple(identities)

    @staticmethod
    def _fallback_owned_identity(path):
        # Unregistered files and directories have no GUID. Their source data
        # survives a separate Delete Undo even though restored inodes differ.
        if os.path.isdir(path):
            return tuple(sorted(
                (os.path.relpath(os.path.join(directory, name), path), name in directories)
                for directory, directories, names in os.walk(path)
                for name in (*directories, *names) if not name.lower().endswith(".meta")
            ))
        observed = os.stat(path)
        return observed.st_size, observed.st_mtime_ns

    def _validate_owned_identity(self) -> None:
        if self._owned_identities is None:
            return
        from infernux.core.asset_types import read_meta_guid

        for path, expected_guid, directory, identity in self._owned_identities:
            try:
                os.stat(path)
            except FileNotFoundError as error:
                raise RuntimeError(f"Created/copied asset ownership changed: {path}") from error
            current = read_meta_guid(path) if expected_guid else ""
            if os.path.isdir(path) != directory or (expected_guid and current.casefold() != expected_guid.casefold()) or (
                not expected_guid and self._fallback_owned_identity(path) != identity
            ):
                raise RuntimeError(f"Created/copied asset ownership changed: {path}")

    @staticmethod
    def _normalize_roots(paths) -> tuple[str, ...]:
        candidates: list[str] = []
        seen: set[str] = set()
        for value in paths or ():
            path = resolved_path(str(value or ""))
            key = path_key(path)
            if not path or path.lower().endswith(".meta") or key in seen:
                continue
            seen.add(key)
            candidates.append(path)
        candidates.sort(key=lambda value: (len(path_key(value)), path_key(value)))
        roots: list[str] = []
        for candidate in candidates:
            if any(is_path_within(candidate, root, allow_root=True) for root in roots):
                continue
            roots.append(candidate)
        return tuple(roots)

    @staticmethod
    def _delete_asset(path: str, asset_database: Any, *, write_scope=None) -> bool:
        from infernux.engine.ui import project_file_ops

        return bool(project_file_ops.delete_item(path, asset_database, write_scope=write_scope))

    @staticmethod
    def _import_asset(path: str, asset_database: Any, *, write_scope=None) -> bool:
        from infernux.core.assets import AssetManager

        return bool(AssetManager._import_project_asset(path, asset_database, write_scope=write_scope))

    def _create_backup(self) -> None:
        if self._entries:
            return
        for path in self._paths:
            if not os.path.exists(path):
                raise RuntimeError(f"asset delete source no longer exists: {path}")

        if self._backup_root:
            os.makedirs(self._backup_root, exist_ok=True)
            directory = tempfile.mkdtemp(prefix="asset-delete-", dir=self._backup_root)
        else:
            directory = tempfile.mkdtemp(prefix="infernux-asset-delete-")
        entries: list[_AssetBackupEntry] = []
        try:
            for index, original in enumerate(self._paths):
                slot = os.path.join(directory, f"{index:04d}")
                os.makedirs(slot)
                backup = os.path.join(slot, "asset")
                is_directory = os.path.isdir(original)
                if is_directory:
                    shutil.copytree(original, backup, copy_function=shutil.copy2)
                else:
                    shutil.copy2(original, backup)

                original_meta = original + ".meta"
                backup_meta = os.path.join(slot, "asset.meta")
                if os.path.isfile(original_meta):
                    shutil.copy2(original_meta, backup_meta)
                import_paths = tuple(self._registered_assets_under(original))
                entries.append(
                    _AssetBackupEntry(
                        original,
                        backup,
                        original_meta,
                        backup_meta,
                        is_directory,
                        import_paths,
                    )
                )
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        self._backup_directory = directory
        self._entries = tuple(entries)

    def _registered_assets_under(self, root: str):
        candidates: list[str] = []
        if os.path.isdir(root):
            for directory, _dirnames, filenames in os.walk(root):
                candidates.extend(
                    os.path.join(directory, filename)
                    for filename in filenames
                    if not filename.lower().endswith(".meta")
                )
        else:
            candidates.append(root)
        for path in candidates:
            if os.path.isfile(path + ".meta"):
                yield path
                continue
            if self._asset_database is None:
                continue
            if self._asset_database.get_guid_from_path(path):
                yield path

    @staticmethod
    def _remove_path(path: str) -> None:
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)

    def _restore_entries(
        self,
        entries: tuple[_AssetBackupEntry, ...] | list[_AssetBackupEntry],
        *,
        replace_existing: bool,
        write_scope,
    ) -> None:
        if not replace_existing:
            occupied = [
                entry.original_path
                for entry in entries
                if os.path.exists(entry.original_path)
                or os.path.exists(entry.original_meta_path)
            ]
            if occupied:
                raise RuntimeError(
                    "asset restore destination is occupied by an external change: "
                    + occupied[0]
                )

        restored: list[_AssetBackupEntry] = []
        try:
            for entry in entries:
                if replace_existing:
                    self._remove_path(entry.original_path)
                    self._remove_path(entry.original_meta_path)
                os.makedirs(os.path.dirname(entry.original_path), exist_ok=True)
                if entry.is_directory:
                    shutil.copytree(
                        entry.backup_path,
                        entry.original_path,
                        copy_function=shutil.copy2,
                    )
                else:
                    shutil.copy2(entry.backup_path, entry.original_path)
                if os.path.isfile(entry.backup_meta_path):
                    shutil.copy2(entry.backup_meta_path, entry.original_meta_path)
                restored.append(entry)

            for entry in restored:
                for asset_path in entry.import_paths:
                    if not self._import_fn(asset_path, self._asset_database, write_scope=write_scope):
                        raise RuntimeError(f"asset restore import failed: {asset_path}")
        except Exception:
            if not replace_existing:
                for entry in reversed(restored):
                    self._remove_path(entry.original_path)
                    self._remove_path(entry.original_meta_path)
            raise

    def _delete_entries(self, *, write_scope) -> None:
        for entry in self._entries:
            if not os.path.exists(entry.original_path):
                raise RuntimeError(
                    f"asset delete source no longer exists: {entry.original_path}"
                )

        attempted: list[_AssetBackupEntry] = []
        try:
            for entry in reversed(self._entries):
                attempted.append(entry)
                if not self._delete_fn(entry.original_path, self._asset_database, write_scope=write_scope):
                    raise RuntimeError(f"asset delete failed: {entry.original_path}")
                if os.path.exists(entry.original_path):
                    raise RuntimeError(
                        f"asset delete reported success but source remains: {entry.original_path}"
                    )
                if os.path.exists(entry.original_meta_path):
                    self._remove_path(entry.original_meta_path)
        except Exception as delete_error:
            try:
                self._restore_entries(tuple(reversed(attempted)), replace_existing=True, write_scope=write_scope)
            except Exception as rollback_error:
                raise RuntimeError(
                    f"asset delete failed and rollback also failed: {rollback_error}"
                ) from delete_error
            raise

    def preflight_execute(self) -> None:
        if self._disposed:
            raise RuntimeError("asset delete command has already been disposed")
        from infernux.engine.interaction.asset_mutations import validate_asset_deletion

        # A scene may have been opened since this command was recorded. This
        # boundary also protects Copy/Create Undo and replacement Redo.
        validate_asset_deletion(self._paths, self._asset_database)

    @_defer_asset_content_publication
    def execute(self) -> None:
        self._execute()

    def _execute(self, *, notify: bool = True) -> None:
        self.preflight_execute()
        from infernux.engine.ui.project_file_ops import asset_mutation_scope

        with asset_mutation_scope(self._paths, directories=self._paths,
                                  asset_database=self._asset_database, delete=True) as write_scope:
            self._validate_owned_identity()
            self._create_backup()
            self._delete_entries(write_scope=write_scope)
            if notify and self._on_deleted is not None:
                try:
                    self._on_deleted()
                except Exception as refresh_error:
                    try:
                        self._restore_entries(self._entries, replace_existing=False, write_scope=write_scope)
                    except Exception as rollback_error:
                        raise ExceptionGroup(
                            "Asset deletion refresh failed and rollback also failed",
                            [refresh_error, rollback_error],
                        ) from refresh_error
                    raise

    @_defer_asset_content_publication
    def undo(self) -> None:
        if self._disposed or not self._entries:
            raise RuntimeError("asset delete backup is unavailable")
        from infernux.engine.ui.project_file_ops import asset_mutation_scope

        with asset_mutation_scope(self._paths, directories=self._paths,
                                  asset_database=self._asset_database, delete=True) as write_scope:
            self._restore_entries(self._entries, replace_existing=False, write_scope=write_scope)
            if self._owned_identities is not None:
                self.capture_owned_identity(write_scope=write_scope)
            if self._on_restored is not None:
                try:
                    self._on_restored()
                except Exception as refresh_error:
                    try:
                        self._delete_entries(write_scope=write_scope)
                    except Exception as rollback_error:
                        raise ExceptionGroup(
                            "Asset restoration refresh failed and rollback also failed",
                            [refresh_error, rollback_error],
                        ) from refresh_error
                    raise


    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        if self._backup_directory:
            shutil.rmtree(self._backup_directory, ignore_errors=True)
        self._backup_directory = ""
        self._entries = ()
        self._owned_identities = None


class ProjectAssetMoveCommand(UndoCommand):
    """Move one asset between exact paths while preserving its GUID."""

    marks_dirty = False

    def __init__(
        self,
        source_path: str,
        destination_path: str,
        *,
        asset_database: Any = None,
        move_fn: Optional[Callable[[str, str, Any], Optional[str]]] = None,
        description: str = "Move Asset",
    ) -> None:
        super().__init__(description)
        self._source_path = resolved_path(source_path)
        self._destination_path = resolved_path(destination_path)
        if same_path(self._source_path, self._destination_path):
            raise ValueError("asset move command requires two different paths")
        self._asset_database = asset_database
        self._move_fn = move_fn

    def _move(self, source: str, destination: str) -> Optional[str]:
        from infernux.engine.ui import project_file_ops

        return project_file_ops.move_path(
            source,
            destination,
            self._asset_database,
            origin="user",
            operation_id=self.operation_id,
        )

    def _apply(self, source: str, destination: str) -> None:
        if not os.path.exists(source):
            raise RuntimeError(f"asset move source no longer exists: {source}")
        if os.path.exists(destination):
            raise RuntimeError(
                f"asset move destination is occupied by an external change: {destination}"
            )
        try:
            result = (
                self._move_fn(source, destination, self._asset_database)
                if self._move_fn is not None
                else self._move(source, destination)
            )
        except Exception as move_error:
            self._rollback_partial_move(source, destination, move_error)
            raise
        if not result or not same_path(result, destination):
            move_error = RuntimeError(f"asset move failed: {source} -> {destination}")
            self._rollback_partial_move(source, destination, move_error)
            raise move_error

    def _rollback_partial_move(
        self,
        source: str,
        destination: str,
        move_error: Exception,
    ) -> None:
        if os.path.exists(source) or not os.path.exists(destination):
            return
        try:
            result = (
                self._move_fn(destination, source, self._asset_database)
                if self._move_fn is not None
                else self._move(destination, source)
            )
        except Exception as rollback_error:
            raise RuntimeError(
                "asset move failed and rollback also failed: "
                f"{destination} -> {source}: {rollback_error}"
            ) from move_error
        if not result or not same_path(result, source):
            raise RuntimeError(
                "asset move failed and rollback did not restore the source: "
                f"{destination} -> {source}"
            ) from move_error

    def execute(self) -> None:
        self._apply(self._source_path, self._destination_path)

    def undo(self) -> None:
        self._apply(self._destination_path, self._source_path)



class ProjectAssetMoveBatchCommand(UndoCommand):
    """Move multiple workspace roots through one relocation transaction."""

    marks_dirty = False

    def __init__(
        self,
        moves: list[tuple[str, str]] | tuple[tuple[str, str], ...],
        *,
        asset_database: Any = None,
        move_fn: Optional[Callable[..., Any]] = None,
        description: str = "Move Assets",
    ) -> None:
        super().__init__(description)
        normalized = tuple(
            (resolved_path(source), resolved_path(destination))
            for source, destination in moves
        )
        if not normalized:
            raise ValueError("asset move batch requires at least one move")
        if any(same_path(source, destination) for source, destination in normalized):
            raise ValueError("asset move batch requires different source and destination paths")
        self._moves = normalized
        self._asset_database = asset_database
        self._move_fn = move_fn

    def _apply(self, moves: tuple[tuple[str, str], ...]) -> None:
        for source, destination in moves:
            if not os.path.exists(source):
                raise RuntimeError(f"asset move source no longer exists: {source}")
            if os.path.exists(destination):
                raise RuntimeError(
                    f"asset move destination is occupied by an external change: {destination}"
                )

        if self._move_fn is not None:
            result = self._move_fn(
                moves,
                self._asset_database,
                origin="user",
                operation_id=self.operation_id,
            )
        else:
            from infernux.engine.ui import project_file_ops

            result = project_file_ops.move_paths_batch(
                moves,
                self._asset_database,
                origin="user",
                operation_id=self.operation_id,
            )
        expected = tuple(destination for _source, destination in moves)
        if result is None or len(result) != len(expected) or any(
            not same_path(actual, wanted)
            for actual, wanted in zip(result, expected)
        ):
            raise RuntimeError("asset move batch failed")

    def execute(self) -> None:
        self._apply(self._moves)

    def undo(self) -> None:
        self._apply(tuple((destination, source) for source, destination in self._moves))



class ProjectAssetCopyCommand(UndoCommand):
    """Copy one distinct asset and retain its generated identity for redo."""

    marks_dirty = False

    def __init__(
        self,
        source_path: str,
        destination_path: str,
        *,
        project_root: str = "",
        backup_root: str = "",
        asset_database: Any = None,
        copy_fn: Optional[Callable[[str, str, Any], Optional[str]]] = None,
        delete_fn: Optional[Callable[[str, Any], bool]] = None,
        import_fn: Optional[Callable[[str, Any], bool]] = None,
        description: str = "Copy Asset",
    ) -> None:
        super().__init__(description)
        self._source_path = resolved_path(source_path)
        self._destination_path = resolved_path(destination_path)
        if same_path(self._source_path, self._destination_path):
            raise ValueError("asset copy command requires two different paths")
        self._project_root = resolved_path(project_root) if project_root else ""
        self._backup_root = resolved_path(backup_root) if backup_root else ""
        if self._project_root and not is_path_within(
            self._destination_path,
            self._project_root,
            allow_root=False,
        ):
            raise ValueError(
                "asset copy destination is outside the project: "
                + self._destination_path
            )
        self._asset_database = asset_database
        self._copy_fn = copy_fn or self._copy
        self._uses_default_copy = copy_fn is None
        self._delete_fn = delete_fn
        self._import_fn = import_fn
        self._delete_command: Optional[ProjectAssetDeleteCommand] = None
        self._disposed = False

    @staticmethod
    def _copy(source: str, destination: str, asset_database: Any) -> Optional[str]:
        from infernux.engine.ui import project_file_ops

        return project_file_ops.copy_path_as_new_asset(
            source,
            destination,
            asset_database,
        )

    @_defer_asset_content_publication
    def execute(self) -> None:
        if self._disposed:
            raise RuntimeError("asset copy command has already been disposed")
        if self._delete_command is not None:
            self._delete_command.undo()
            return
        if not os.path.exists(self._source_path):
            raise RuntimeError(f"asset copy source no longer exists: {self._source_path}")
        if os.path.exists(self._destination_path):
            raise RuntimeError(
                "asset copy destination is occupied by an external change: "
                + self._destination_path
            )
        delete_command = ProjectAssetDeleteCommand(
            [self._destination_path],
            project_root=self._project_root,
            backup_root=self._backup_root,
            asset_database=self._asset_database,
            delete_fn=self._delete_fn,
            import_fn=self._import_fn,
            description="Remove Copied Asset",
        )
        try:
            result = self._copy_fn(
                self._source_path,
                self._destination_path,
                self._asset_database,
            )
        except Exception as copy_error:
            from infernux.engine.ui.project_file_ops import _AssetCopyFailure

            if not self._uses_default_copy or (
                isinstance(copy_error, _AssetCopyFailure) and copy_error.owns_destination
            ):
                self._rollback_initial_copy(delete_command, copy_error)
            else:
                delete_command.dispose()
            raise
        if not result or not same_path(result, self._destination_path):
            copy_error = RuntimeError(
                f"asset copy failed: {self._source_path} -> {self._destination_path}"
            )
            if not self._uses_default_copy:
                self._rollback_initial_copy(delete_command, copy_error)
            else:
                delete_command.dispose()
            raise copy_error
        delete_command.capture_owned_identity()
        self._delete_command = delete_command

    def _rollback_initial_copy(
        self,
        delete_command: ProjectAssetDeleteCommand,
        copy_error: Exception,
    ) -> None:
        try:
            if os.path.exists(self._destination_path):
                delete_command.execute()
        except Exception as rollback_error:
            raise RuntimeError(
                "asset copy failed and rollback also failed: "
                f"{self._destination_path}: {rollback_error}"
            ) from copy_error
        finally:
            delete_command.dispose()

    def preflight_undo(self) -> None:
        if self._delete_command is None:
            raise RuntimeError("asset copy has not been executed")
        self._delete_command.preflight_execute()

    @_defer_asset_content_publication
    def undo(self) -> None:
        if self._delete_command is None:
            raise RuntimeError("asset copy has not been executed")
        self._delete_command.execute()


    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        if self._delete_command is not None:
            self._delete_command.dispose()


class ProjectAssetPasteCommand(UndoCommand):
    """Apply a planned multi-asset paste as one chronological action."""

    marks_dirty = False

    def __init__(
        self,
        commands: list[UndoCommand] | tuple[UndoCommand, ...],
        result_paths: list[str] | tuple[str, ...],
        *,
        on_applied: Optional[Callable[[list[str]], None]] = None,
        on_reverted: Optional[Callable[[], None]] = None,
        description: str = "Paste Assets",
    ) -> None:
        super().__init__(description)
        if not commands:
            raise ValueError("asset paste command requires at least one mutation")
        if not result_paths:
            raise ValueError("asset paste command requires at least one result path")
        self._compound = CompoundCommand(list(commands), description)
        self._compound.bind_operation_id(self.operation_id)
        # These Undo operations remove newly created files. Validate the whole
        # batch before any removal can close an unrelated authoring document.
        # Moves only relocate identity and must remain legal for open scenes.
        self._undo_removals = tuple(
            command for command in commands
            if isinstance(command, (ProjectAssetCreateCommand, ProjectAssetCopyCommand, ProjectAssetPasteCommand))
        )
        self._result_paths = [resolved_path(path) for path in result_paths]
        self._on_applied = on_applied
        self._on_reverted = on_reverted

    def _notify_applied_or_rollback(self) -> None:
        if self._on_applied is None:
            return
        try:
            self._on_applied(list(self._result_paths))
        except Exception:
            self._compound.undo()
            raise

    @_defer_asset_content_publication
    def execute(self) -> None:
        self._compound.execute()
        self._notify_applied_or_rollback()

    def preflight_undo(self) -> None:
        for command in self._undo_removals:
            command.preflight_undo()

    @_defer_asset_content_publication
    def undo(self) -> None:
        self.preflight_undo()
        self._compound.undo()
        if self._on_reverted is not None:
            self._on_reverted()

    @_defer_asset_content_publication
    def redo(self) -> None:
        self._compound.redo()
        self._notify_applied_or_rollback()

    def dispose(self) -> None:
        self._compound.dispose()
