"""Typed asset path mutations shared by every editor surface."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import os
import uuid
from typing import Any, Callable, Iterable, Optional, TypeAlias

from infernux.engine.path_utils import is_case_only_rename, is_path_within, lexical_path, path_key, resolved_path, same_path

from .action_journal import ActionOrigin
from .documents import DocumentKind, DocumentRegistry
from ..runtime_dispatch import (
    ReloadableCallbackRef,
    ReloadableCallbackRegistry,
    current_runtime_epoch,
)
from .selection import SelectionService


def registered_asset_guids_under(paths: Iterable[str], database: Any) -> frozenset[str]:
    """Resolve asset identity before a filesystem tree is changed."""
    if database is None:
        return frozenset()
    candidates: list[str] = []
    for path in paths:
        if os.path.isdir(path):
            for root, _directories, files in os.walk(path):
                candidates.extend(os.path.join(root, name) for name in files)
        else:
            candidates.append(path)
    return frozenset(
        guid.casefold()
        for candidate in candidates
        if not candidate.lower().endswith(".meta")
        if (guid := str(database.get_guid_from_path(candidate) or "").strip())
    )


def validate_asset_deletion(paths: Iterable[str], database: Any) -> None:
    """Reject removal of resident scenes, including overwrite and history replay.

    Called before any backup or deletion. Non-scene documents retain the
    normal committed-deletion contract, which closes their authoring views.
    """
    from infernux.engine.scene_manager import SceneFileManager

    roots = tuple(paths)
    manager = SceneFileManager.instance()
    active_path = manager.current_scene_path if manager is not None else ""
    if active_path and any(is_path_within(active_path, root, allow_root=True) for root in roots):
        raise ValueError(
            "Refusing to delete the active scene. "
            "Save/close it through the scene API first."
        )
    registry = DocumentRegistry._instance
    if registry is None:
        return
    guids = registered_asset_guids_under(roots, database)
    if any(
        document.kind is DocumentKind.SCENE
        for root in roots
        for document in registry.documents_under_resource(root, guids=guids)
    ):
        raise ValueError(
            "Refusing to delete an open scene document. "
            "Close it through the scene API first."
        )


class AssetMutationKind(str, Enum):
    CREATED = "created"
    MODIFIED = "modified"
    MOVED = "moved"
    DELETED = "deleted"


@dataclass(frozen=True, slots=True)
class AssetMutation:
    """One authoritative asset identity/path change.

    The filesystem and AssetDatabase have already committed when this value is
    published. Editor projections consume it as a consequence of that single
    mutation; they must not create another Undo action.
    """

    kind: AssetMutationKind
    source_path: str
    destination_path: str = ""
    guid: str = ""
    origin: ActionOrigin = ActionOrigin.SYSTEM
    operation_id: str = ""

    def __post_init__(self) -> None:
        kind = AssetMutationKind(self.kind)
        normalize = lexical_path if kind is AssetMutationKind.MOVED else resolved_path
        source = normalize(self.source_path)
        destination = normalize(self.destination_path) if self.destination_path else ""
        if not source:
            raise ValueError("asset mutation requires a source path")
        if kind is AssetMutationKind.MOVED:
            if not destination or (same_path(source, destination) and not is_case_only_rename(source, destination)):
                raise ValueError("asset move requires two different paths")
        elif destination:
            raise ValueError(f"{kind.value} asset mutation must not have a destination")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "source_path", source)
        object.__setattr__(self, "destination_path", destination)
        object.__setattr__(self, "guid", str(self.guid or "").strip())
        object.__setattr__(self, "origin", ActionOrigin(self.origin))
        object.__setattr__(
            self,
            "operation_id",
            str(self.operation_id or uuid.uuid4().hex),
        )

    @property
    def path(self) -> str:
        """Return the current path after this mutation has committed."""
        return self.destination_path if self.kind is AssetMutationKind.MOVED else self.source_path

    @property
    def previous_path(self) -> str:
        return self.source_path if self.kind is AssetMutationKind.MOVED else ""


@dataclass(frozen=True, slots=True)
class AssetMutationChange:
    mutation: AssetMutation
    remapped_document_ids: tuple[str, ...] = ()
    selection_changed: bool = False


@dataclass(frozen=True, slots=True)
class AssetContentChange:
    """One committed create/reimport/delete notification.

    Content notifications never own Undo. They are consequences of an asset
    database transaction and only invalidate live projections.
    """

    mutation: AssetMutation
    revision: int

    def __post_init__(self) -> None:
        if self.mutation.kind is AssetMutationKind.MOVED:
            raise ValueError("asset moves must use AssetRelocationChange")
        if self.revision <= 0:
            raise ValueError("asset content change requires a positive revision")

    @property
    def mutations(self) -> tuple[AssetMutation, ...]:
        return (self.mutation,)


@dataclass(frozen=True, slots=True)
class AssetRelocationPlan:
    """Preflighted, immutable description of one editor asset operation."""

    mutations: tuple[AssetMutation, ...]
    operation_id: str
    origin: ActionOrigin

    def __post_init__(self) -> None:
        if not self.mutations:
            raise ValueError("asset relocation plan requires at least one mutation")
        operation_id = str(self.operation_id or "").strip()
        if not operation_id:
            raise ValueError("asset relocation plan requires an operation id")
        if any(mutation.operation_id != operation_id for mutation in self.mutations):
            raise ValueError("asset relocation mutations must share one operation id")
        object.__setattr__(self, "operation_id", operation_id)
        object.__setattr__(self, "origin", ActionOrigin(self.origin))

    def inverse(self, *, origin: ActionOrigin | None = None) -> "AssetRelocationPlan":
        inverse_origin = self.origin if origin is None else ActionOrigin(origin)
        operation_id = uuid.uuid4().hex
        mutations = tuple(
            AssetMutation(
                mutation.kind,
                mutation.destination_path,
                mutation.source_path,
                mutation.guid,
                inverse_origin,
                operation_id,
            )
            for mutation in reversed(self.mutations)
        )
        return AssetRelocationPlan(mutations, operation_id, inverse_origin)


@dataclass(frozen=True, slots=True)
class AssetRelocationChange:
    """One publication barrier for a file rename, move, or directory move."""

    plan: AssetRelocationPlan
    changes: tuple[AssetMutationChange, ...]

    @property
    def operation_id(self) -> str:
        return self.plan.operation_id

    @property
    def mutations(self) -> tuple[AssetMutation, ...]:
        return self.plan.mutations


AssetMutationNotification: TypeAlias = AssetContentChange | AssetRelocationChange


def iter_asset_mutations(
    change: AssetMutationNotification | AssetMutationChange | AssetMutation,
) -> tuple[AssetMutation, ...]:
    """Flatten every public mutation notification into typed mutations."""
    if isinstance(change, AssetMutation):
        return (change,)
    if isinstance(change, AssetMutationChange):
        return (change.mutation,)
    if isinstance(change, AssetContentChange):
        return change.mutations
    if isinstance(change, AssetRelocationChange):
        return change.mutations
    raise TypeError(f"unsupported asset mutation notification: {type(change).__name__}")


class AssetMutationService:
    """Project-session authority for propagating asset identity changes."""

    _instance: Optional["AssetMutationService"] = None

    def __init__(
        self,
        documents: DocumentRegistry,
        selection: SelectionService,
    ) -> None:
        self._documents = documents
        self._selection = selection
        # Editor observers are deliberately pinned.  They are not game
        # callbacks and must keep their creation-time semantics.
        self._listeners: list[Callable[[AssetMutationNotification], None]] = []
        # Component-owned callbacks use weak owners and resolve their method
        # body through the current runtime epoch at notification time.
        self._component_listeners = ReloadableCallbackRegistry()
        # One-shot work is intentionally pinned until the next publication;
        # it is a transaction callback, not a persistent runtime binding.
        self._one_shot_listeners: list[
            Callable[[AssetMutationNotification], None]
        ] = []
        self._reported_component_states: set[tuple[ReloadableCallbackRef, int, str]] = set()
        self._paths_by_guid: dict[str, str] = {}
        self._prepared: dict[str, AssetRelocationPlan] = {}
        self._revision = 0
        self._publication_buffers: list[list[AssetMutationNotification]] = []
        AssetMutationService._instance = self

    @classmethod
    def instance(cls) -> Optional["AssetMutationService"]:
        return cls._instance

    @property
    def revision(self) -> int:
        return self._revision

    def add_observer(
        self,
        callback: Callable[[AssetMutationNotification], None],
    ) -> None:
        """Register a pinned editor observer.

        This path is for panels, caches, and ordinary functions.  It never
        enters the game runtime epoch and keeps the historical strong-callable
        behavior used by editor code.
        """
        if not callable(callback):
            raise TypeError("asset observer must be callable")
        if callback not in self._listeners:
            self._listeners.append(callback)
            from infernux.engine.reload.owners import own_cleanup
            own_cleanup(callback, lambda: self.remove_observer(callback))

    def remove_observer(
        self,
        callback: Callable[[AssetMutationNotification], None],
    ) -> None:
        try:
            self._listeners.remove(callback)
        except ValueError:
            pass

    def add_component_listener(
        self,
        callback: Callable[[AssetMutationNotification], None],
        *,
        expected_signature: Optional[str] = None,
    ) -> ReloadableCallbackRef:
        """Register an ``InxComponent`` bound method as a persistent callback.

        The explicit API prevents ordinary editor callbacks from accidentally
        becoming runtime-reloadable.  The registry holds only a weak owner
        reference, so destroy/GC naturally removes the subscription.
        """
        owner = getattr(callback, "__self__", None)
        function = getattr(callback, "__func__", None)
        try:
            from infernux.components.component import InxComponent
        except ImportError as exc:
            raise RuntimeError("InxComponent is unavailable") from exc
        if not isinstance(owner, InxComponent) or function is None:
            raise TypeError(
                "persistent asset callbacks must be InxComponent bound methods"
            )
        return self._component_listeners.add_listener(
            callback,
            expected_signature=expected_signature,
        )

    def remove_component_listener(
        self,
        callback: Callable[[AssetMutationNotification], None] | ReloadableCallbackRef,
    ) -> None:
        self._component_listeners.remove_listener(callback)
        if isinstance(callback, ReloadableCallbackRef):
            self._reported_component_states = {
                item
                for item in self._reported_component_states
                if item[0] != callback
            }

    def add_one_shot_listener(
        self,
        callback: Callable[[AssetMutationNotification], None],
    ) -> None:
        """Run a pinned transaction callback once on the next publication."""
        if not callable(callback):
            raise TypeError("one-shot asset callback must be callable")
        self._one_shot_listeners.append(callback)

    @property
    def listener_diagnostics(self) -> dict[str, int]:
        """Return subscription counts without exposing mutable registries."""
        return {
            "editor_observers": len(self._listeners),
            "component_callbacks": self._component_listeners.listener_count,
            "one_shot_callbacks": len(self._one_shot_listeners),
        }

    def resolve_path_hint(self, guid: str, fallback: str = "") -> str:
        return self._paths_by_guid.get(str(guid or "").strip(), str(fallback or ""))

    def prepare_relocation(
        self,
        entries: Iterable[tuple[str, str, str]],
        *,
        origin: ActionOrigin = ActionOrigin.SYSTEM,
        operation_id: str = "",
    ) -> AssetRelocationPlan:
        """Validate every editor projection before the workspace is mutated."""
        action_origin = ActionOrigin(origin)
        operation = str(operation_id or uuid.uuid4().hex)
        mutations = tuple(
            AssetMutation(
                AssetMutationKind.MOVED,
                source,
                destination,
                guid,
                action_origin,
                operation,
            )
            for source, destination, guid in entries
        )
        plan = AssetRelocationPlan(mutations, operation, action_origin)
        source_keys = {path_key(mutation.source_path) for mutation in mutations}
        destination_keys = {path_key(mutation.destination_path) for mutation in mutations}
        if len(source_keys) != len(mutations) or len(destination_keys) != len(mutations):
            raise ValueError("asset relocation contains duplicate source or destination paths")
        self._documents.preflight_resource_remaps(
            (mutation.source_path, mutation.destination_path, mutation.guid)
            for mutation in mutations
        )
        if operation in self._prepared:
            raise RuntimeError(f"asset relocation operation is already prepared: {operation}")
        self._prepared[operation] = plan
        return plan

    def abort_relocation(self, plan: AssetRelocationPlan) -> None:
        if self._prepared.get(plan.operation_id) is plan:
            self._prepared.pop(plan.operation_id, None)

    def commit_relocation(self, plan: AssetRelocationPlan) -> AssetRelocationChange:
        """Publish a preflighted relocation once, after the workspace commit."""
        if self._prepared.get(plan.operation_id) is not plan:
            raise RuntimeError("asset relocation plan is not prepared by this session")

        applied: list[AssetMutation] = []
        changes: list[AssetMutationChange] = []
        try:
            for mutation in plan.mutations:
                if mutation.guid:
                    self._paths_by_guid[mutation.guid] = mutation.destination_path
                document_ids = self._documents.remap_resource_path(
                    mutation.source_path,
                    mutation.destination_path,
                    guid=mutation.guid,
                    title=os.path.splitext(os.path.basename(mutation.destination_path))[0],
                )
                selection_changed = False
                changes.append(AssetMutationChange(mutation, document_ids, selection_changed))
                applied.append(mutation)
        except Exception:
            for mutation in reversed(applied):
                self._documents.remap_resource_path(
                    mutation.destination_path,
                    mutation.source_path,
                    guid=mutation.guid,
                    title=os.path.splitext(os.path.basename(mutation.source_path))[0],
                )
                if mutation.guid:
                    self._paths_by_guid[mutation.guid] = mutation.source_path
            raise
        finally:
            self._prepared.pop(plan.operation_id, None)

        relocation = AssetRelocationChange(plan, tuple(changes))
        self._revision += 1
        self._notify(relocation)
        return relocation

    @contextmanager
    def defer_content_publication(self):
        """Publish editor consequences only after an asset command succeeds.

        Filesystem/catalog mutations and their rollback still run immediately.
        Nested commands merge into their enclosing paste operation; an exception
        discards both the failed operation's events and its compensation events.
        Reserved revisions remain monotonic even when an operation is rejected.
        """
        pending: list[AssetMutationNotification] = []
        self._publication_buffers.append(pending)
        try:
            yield
        except BaseException:
            self._publication_buffers.pop()
            raise
        else:
            self._publication_buffers.pop()
            if self._publication_buffers:
                self._publication_buffers[-1].extend(pending)
            else:
                for change in pending:
                    if isinstance(change, AssetContentChange):
                        self._publish_content_change(change)
                    else:
                        # Relocation already applied its reversible document
                        # remap. Keep its notification ordered with content.
                        for mutation in change.mutations:
                            if mutation.guid:
                                self._paths_by_guid[mutation.guid] = mutation.destination_path
                        self._notify(change)

    def publish_content_change(
        self,
        path: str,
        kind: AssetMutationKind,
        *,
        guid: str = "",
        origin: ActionOrigin = ActionOrigin.SYSTEM,
        operation_id: str = "",
    ) -> AssetContentChange:
        """Publish one committed create, reimport, or delete consequence."""
        mutation_kind = AssetMutationKind(kind)
        if mutation_kind is AssetMutationKind.MOVED:
            raise ValueError("asset moves require source and destination paths")
        mutation = AssetMutation(
            mutation_kind,
            path,
            guid=guid,
            origin=origin,
            operation_id=operation_id,
        )
        self._revision += 1
        change = AssetContentChange(mutation, self._revision)
        if self._publication_buffers:
            self._publication_buffers[-1].append(change)
        else:
            self._publish_content_change(change)
        return change

    def _publish_content_change(self, change: AssetContentChange) -> None:
        mutation = change.mutation
        if mutation.guid:
            if mutation.kind is AssetMutationKind.DELETED:
                self._paths_by_guid.pop(mutation.guid, None)
            else:
                self._paths_by_guid[mutation.guid] = mutation.path
        if (
            mutation.origin is ActionOrigin.EXTERNAL
            and mutation.kind in {
                AssetMutationKind.MODIFIED,
                AssetMutationKind.DELETED,
            }
        ):
            self._documents.publish_external_resource_change(
                mutation.path,
                guid=mutation.guid,
                deleted=mutation.kind is AssetMutationKind.DELETED,
            )
        self._notify(change)

    def _notify(self, change: AssetMutationNotification) -> None:
        if self._publication_buffers:
            self._publication_buffers[-1].append(change)
            return
        # Capture once for the whole publication.  A callback cannot observe
        # two different runtime bodies while the same asset event is being
        # dispatched.
        epoch = current_runtime_epoch()
        for callback in tuple(self._listeners):
            try:
                callback(change)
            except Exception as exc:
                from infernux.debug import Debug

                Debug.log_suppressed("AssetMutationService.listener", exc)

        results = self._component_listeners.invoke(change, epoch=epoch)
        for result in results:
            reference = result.reference
            if result.status in {"owner_unavailable", "owner_invalid"}:
                self._reported_component_states = {
                    item
                    for item in self._reported_component_states
                    if item[0] != reference
                }
                continue
            if result.status == "exception":
                from infernux.debug import Debug

                Debug.log_suppressed(
                    "AssetMutationService.component_listener",
                    RuntimeError(result.message),
                )
                continue
            if result.status in {"method_missing", "signature_mismatch"}:
                diagnostic = (reference, epoch.epoch_id, result.status)
                if diagnostic not in self._reported_component_states:
                    self._reported_component_states.add(diagnostic)
                    from infernux.debug import Debug

                    Debug.log_warning(
                        "AssetMutationService persistent component callback skipped: "
                        f"{reference.method_name}: {result.message}"
                    )

        one_shot = tuple(self._one_shot_listeners)
        for callback in one_shot:
            try:
                callback(change)
            except Exception as exc:
                from infernux.debug import Debug

                Debug.log_suppressed("AssetMutationService.one_shot", exc)
            finally:
                try:
                    self._one_shot_listeners.remove(callback)
                except ValueError:
                    pass

    def publish_move(
        self,
        source_path: str,
        destination_path: str,
        *,
        guid: str = "",
        origin: ActionOrigin = ActionOrigin.SYSTEM,
        operation_id: str = "",
    ) -> AssetMutationChange:
        plan = self.prepare_relocation(
            ((source_path, destination_path, guid),),
            origin=origin,
            operation_id=operation_id,
        )
        return self.commit_relocation(plan).changes[0]

    def shutdown(self) -> None:
        self._publication_buffers.clear()
        self._listeners.clear()
        self._component_listeners.remove_all_listeners()
        self._one_shot_listeners.clear()
        self._reported_component_states.clear()
        self._prepared.clear()
        self._paths_by_guid.clear()
        if AssetMutationService._instance is self:
            AssetMutationService._instance = None
