import os
import sys
import stat
import re
import threading
import time
import types
import uuid
from collections import deque
from concurrent.futures import Future
from importlib.machinery import EXTENSION_SUFFIXES
from infernux._source_kinds import is_gpu_source, is_host_python_source, source_extension

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from infernux.lib import Infernux
from infernux.engine.path_utils import (
    VERSION_CONTROL_DIRECTORIES,
    is_path_within,
    is_version_control_path,
    path_key,
    portable_path,
    resolved_path,
)
from infernux.engine.project_context import (
    get_project_script_roots,
    is_preload_python_library,
    is_project_component_script,
    package_script_role,
)
from infernux.engine.script_change_collector import (
    ScriptChangeCollector,
    ScriptChangeResult,
)
from infernux.engine.script_dependency_graph import ScriptDependencyGraph
from infernux.engine.import_coordinator import (
    AssetFsEvent,
    AssetFsEventKind,
    ImportCoordinator,
    ProjectSourceWrite,
    is_document_store_temporary_path,
)
from infernux.debug import Debug


_NATIVE_SOURCE_SUFFIXES = tuple(EXTENSION_SUFFIXES)


class _AssetImportNotReady(RuntimeError):
    pass


class _AssetImportRejected(RuntimeError):
    """A source failure that retrying unchanged bytes cannot resolve."""

    def __init__(self, message: str, *, compiled: bool = False):
        super().__init__(message)
        self.compiled = compiled


def _reject_failed_asset_import(path, result) -> None:
    from infernux.core.asset_types import RENDER_EFFECT_EXTENSIONS, SHADER_SOURCE_EXTENSIONS
    from infernux.lib import AssetMutationErrorCode

    if result.error_code == AssetMutationErrorCode.IMPORT_FAILED:
        # The native importer also uses IMPORT_FAILED when it cannot open the
        # source. An editor holding an exclusive write handle can release it
        # without sending another modification event.
        if result.error.startswith("failed to open source file:"):
            raise _AssetImportNotReady(result.error)
        raise _AssetImportRejected(result.error)
    lower = path.lower()
    compiled_source = any(
        source_extension(source) in SHADER_SOURCE_EXTENSIONS | RENDER_EFFECT_EXTENSIONS
        or source.lower().endswith((".particlegraph", ".particle.py"))
        for source in (lower, result.previous_path)
    )
    if result.error_code == AssetMutationErrorCode.RUNTIME_APPLY_FAILED:
        raise _AssetImportRejected(result.error, compiled=compiled_source)


class _AssetLocalWritePending(_AssetImportNotReady):
    """A watcher echo is waiting for an editor-owned persistence ticket."""

    pass


class _ScriptSourceChanged(RuntimeError):
    """A newer disk revision superseded the compiled source snapshot."""


def _is_plugin_editor_translation_catalog(path: str, project_root: str) -> bool:
    return (
        os.path.basename(path).casefold() == "translations.json"
        and os.path.basename(os.path.dirname(path)).casefold() == "editor"
        and package_script_role(path, project_root) == "editor"
    )


class _ScriptPublicationTransaction:
    """Owner-thread state for one dependency-aware script publication.

    Frontend results are immutable and may arrive in any order.  This small
    mutable record is deliberately owned by ``ResourceChangeHandler`` so no
    worker can publish a partial dependency closure.
    """

    def __init__(
        self,
        transaction_id: str,
        paths=(),
        *,
        retire_paths=(),
        initial_scan: bool = False,
    ) -> None:
        self.transaction_id = transaction_id
        self.expected_paths: list[str] = []
        self._expected_keys: set[str] = set()
        # Initial-scan members need their collector generation recorded at
        # submission time.  A later revision may remove the old result before
        # the owner drains it, leaving no result object to compare against.
        self.expected_generations: dict[str, int] = {}
        self.capture_incomplete = False
        self.results: dict[str, ScriptChangeResult] = {}
        self.failed = False
        self.error = None
        self.read_retry_at = 0.0
        self.read_deadline = 0.0
        self.initial_scan = bool(initial_scan)
        self.closure_seeded = bool(initial_scan)
        self.rebuild_helpers = False
        self.graph_stage = None
        # Once the collector has advanced LKG, live publication must never be
        # replayed or rolled back.  Native CDS finalization is deliberately a
        # retryable post-durable step so a transient owner/finalize failure
        # cannot strand an active schema transaction or publish twice.
        self.durable_token = None
        self.durable_ordered: tuple[ScriptChangeResult, ...] = ()
        self.durable_finalized = False
        self.durable_move_finalized = False
        self.retire_paths: tuple[str, ...] = tuple(
            dict.fromkeys(os.fspath(path) for path in retire_paths if path)
        )
        self.add_paths(paths)

    def add_paths(self, paths) -> None:
        for value in paths:
            display = os.fspath(value)
            key = path_key(display)
            if key in self._expected_keys:
                continue
            self._expected_keys.add(key)
            self.expected_paths.append(display)

    def add_retire_paths(self, paths) -> None:
        """Record paths retired by this transaction without mutating live state."""
        values = list(self.retire_paths)
        seen = {path_key(path) for path in values}
        for value in paths:
            display = os.fspath(value)
            key = path_key(display)
            if not display or key in seen:
                continue
            seen.add(key)
            values.append(display)
        self.retire_paths = tuple(values)

    def has_path(self, path: str) -> bool:
        return path_key(path) in self._expected_keys

    def complete(self) -> bool:
        return all(path_key(path) in self.results for path in self.expected_paths)


class _ScriptPublicationRollback:
    """Rollback token retained by ``publish_ready_batch``."""

    def __init__(
        self,
        *,
        play_batch=None,
        registry_snapshot=None,
        graph_transaction=None,
        graph_committed=False,
    ):
        self.play_batch = play_batch
        self.registry_snapshot = registry_snapshot
        self.graph_transaction = graph_transaction
        self.graph_committed = bool(graph_committed)


_BLENDER_BACKUP_PATTERN = re.compile(r"\.blend\d+$", re.IGNORECASE)


def _is_blender_backup_path(file_path: str) -> bool:
    """Return whether *file_path* is Blender's numbered save backup.

    Blender normally publishes ``Model.blend`` by first moving the previous
    generation to ``Model.blend1`` (and may keep higher numbered generations).
    Those files are not project assets.  Treating that rename as an author
    asset move transfers the stable GUID away from ``Model.blend`` exactly
    when an artist saves in Blender.
    """
    basename = os.path.basename(os.fspath(file_path or ""))
    return _BLENDER_BACKUP_PATTERN.search(basename) is not None


class _NoOpReloadAdapter:
    """Baseline adapter for the shared source coordinator.

    Component scripts stay on the resources pipeline; package preloads install
    their own adapter, so this baseline only needs to satisfy the protocol.
    """

    def guid_for_path(self, path):
        return ""

    def prepare(self, modules, owner):
        return None

    def bind(self, prepared):
        return None

    def initialize(self, prepared, owner):
        return None

    def activate(self, prepared):
        return None

    def fail(self, paths, error):
        return None

    def retire(self, paths):
        return None

    def validate_sources(self, paths):
        return None

    def record_dependencies(self, graph):
        return None


class ResourceChangeHandler(FileSystemEventHandler):

    def __init__(
        self,
        engine: Infernux,
        *,
        project_path: str | None = None,
        frontend_wake=None,
    ):
        self._engine = engine
        self._project_path = project_path
        self._reload = None
        self._script_change_collector = ScriptChangeCollector()
        self._frontend_wake = frontend_wake
        self._frontend_worker_running = False
        self._dependency_graph = (
            ScriptDependencyGraph(project_path)
            if project_path is not None
            else None
        )
        self._last_dependency_affected = ()
        self._stale_script_revisions = set()
        self._play_script_sources = {}
        self._disk_script_catalog = None
        self._disk_graph_candidate = None
        self._disk_graph_jobs = deque()
        self._disk_graph_jobs_lock = threading.Lock()
        self._startup_warmup_paths = {}
        self._rejected_compiled_assets: set[str] = set()
        # Every entry is owner-thread state.  A frontend worker can only add
        # immutable results to the collector; it can never mutate this map.
        self._script_transactions: dict[str, _ScriptPublicationTransaction] = {}
        # Frontend work already queued for a retired initial barrier may still
        # finish after a deleted member was removed from the replacement
        # barrier.  Consume such results without recreating the dead state.
        self._retired_script_transactions: set[str] = set()
        self._initial_scan_transaction_id: str | None = None
        self._coordinator = ImportCoordinator(max_attempts=8)
        self._active_watcher_import = None
        self._watcher_shader_reloads = {}
        self._registered_shader_imports = {}
        self._shader_cache_invalidation_callbacks = []
        self._asset_database = engine.get_asset_database()
        if self._asset_database is None:
            raise RuntimeError("ResourceChangeHandler requires an initialized AssetDatabase")

    @property
    def reload(self):
        """Lazily expose the source coordinator plugins use for preload roots.

        Package sources are owned by the plugin preload manager; the editor
        resources pipeline keeps its own transaction worker for component
        scripts. Both share the same coordinator so a package source is admitted,
        retired and rebuilt exactly once.
        """
        if self._reload is None:
            from infernux.engine.reload.coordinator import ReloadCoordinator

            self._reload = ReloadCoordinator(
                self._project_path,
                adapter=_NoOpReloadAdapter(),
                on_publish=self._on_managed_source_published,
            )
        return self._reload

    def _on_managed_source_published(self, path: str) -> None:
        from infernux.host.queries import emit_signal

        emit_signal("scripts.changed", {"path": path})
        manager = ResourcesManager.instance()
        if manager is not None:
            for callback in tuple(manager._script_reload_callbacks.get(path_key(path), ())):
                callback(path)
            record = self._reload.graph.module_for_path(path)
            module = sys.modules.get(record.id.module_name) if record is not None else None
            published_catalog = vars(module).get("__infernux_pipeline_catalog__") if module is not None else None
            manager.notify_script_catalog_changed(path, "modified", published_pipeline=published_catalog)

    def _is_managed_script_source(self, path: str) -> bool:
        coordinator = self._reload
        return coordinator is not None and (
            coordinator.graph.module_for_path(path) is not None
            or package_script_role(path, self._project_path) == "editor"
            or is_preload_python_library(path)
        )

    @property
    def dependency_graph(self):
        return self._dependency_graph

    def dependency_graph_snapshot(self):
        if self._dependency_graph is None:
            return None
        return self._dependency_graph.snapshot()

    def dependency_affected(self, changed=None):
        if self._dependency_graph is None:
            return tuple(self._last_dependency_affected)
        if changed is None:
            return tuple(self._last_dependency_affected)
        return self._dependency_graph.affected_closure(changed)

    def set_frontend_worker_running(self, running: bool) -> None:
        self._frontend_worker_running = bool(running)

    def _wake_editor(self) -> None:
        request_wake = getattr(self._engine, "request_editor_wake", None)
        if callable(request_wake):
            request_wake()

    def begin_script_transaction(
        self,
        paths=(),
        *,
        retire_paths=(),
        transaction_id: str | None = None,
        initial_scan: bool = False,
    ) -> str:
        """Register an owner-side batch before frontend work is submitted."""
        transaction_id = transaction_id or uuid.uuid4().hex
        if transaction_id in self._script_transactions:
            state = self._script_transactions[transaction_id]
            state.add_paths(paths)
            state.add_retire_paths(retire_paths)
            return transaction_id
        self._script_transactions[transaction_id] = _ScriptPublicationTransaction(
            transaction_id,
            paths,
            retire_paths=retire_paths,
            initial_scan=initial_scan,
        )
        if initial_scan:
            self._initial_scan_transaction_id = transaction_id
        return transaction_id

    def process_script_worker(self, max_items: int | None = None) -> int:
        """Pump the collector frontend on the caller-owned worker thread.

        This method never creates a thread and never publishes AssetDatabase,
        registry, or live component state.  ``force=True`` callers may invoke
        it on the owner thread when the watcher is unavailable.
        """
        processed = self._process_disk_graph_job()
        remaining = None if max_items is None else max(0, max_items - processed)
        if remaining is None or remaining:
            processed += len(self._script_change_collector.process_worker_batch(remaining))
        if processed:
            self._wake_editor()
        return processed

    def _process_disk_graph_job(self) -> int:
        with self._disk_graph_jobs_lock:
            if not self._disk_graph_jobs:
                return 0
            future, graph, sources = self._disk_graph_jobs.popleft()
        if future.set_running_or_notify_cancel():
            try:
                result = graph.stage_transaction(sources)
            except Exception as error:
                future.set_exception(error)
            else:
                future.set_result(result)
        return 1

    def _iter_stage_disk_graph(self, sources):
        graph = self._dependency_graph
        key = (graph.analysis_revision, self._asset_database.catalog_generation, tuple(sorted(sources.items())))
        cached = self._disk_graph_candidate
        if cached is not None and cached[0] == key:
            return cached[1]
        if self._frontend_worker_running:
            future = Future()
            with self._disk_graph_jobs_lock:
                self._disk_graph_jobs.append((future, graph, dict(sources)))
            if callable(self._frontend_wake):
                self._frontend_wake()
            try:
                while not future.done():
                    yield future
                result = future.result()
            finally:
                # A running analysis only owns immutable sources and a graph
                # snapshot. Cancelling its scene never publishes that result.
                if future.cancel():
                    with self._disk_graph_jobs_lock:
                        self._disk_graph_jobs = deque(job for job in self._disk_graph_jobs if job[0] is not future)
        else:
            # The same explicit synchronous path is used by startup/headless
            # callers when the manager's frontend worker is unavailable.
            result = graph.stage_transaction(sources)
        if graph.analysis_revision == key[0]:
            self._disk_graph_candidate = key, result
        return result

    def _disk_python_catalog(self):
        generation = self._asset_database.catalog_generation
        cached = self._disk_script_catalog
        if cached is None or cached[0] != generation:
            paths = frozenset(path for path in self._asset_database.get_all_asset_paths() if is_host_python_source(path))
            cached = self._disk_script_catalog = generation, paths
        return cached[1]

    def begin_script_source_publication(self, paths, *, snapshots=None, rebuild_helpers=False):
        """Submit a batch whose completion can be observed between editor frames."""
        if self._initial_scan_transaction_id is not None:
            raise RuntimeError("Finish the initial script publication first")
        transaction_id = self.begin_script_transaction(paths)
        state = self._script_transactions[transaction_id]
        state.rebuild_helpers = rebuild_helpers
        # A caller with snapshots already selected the complete closure.
        state.closure_seeded = snapshots is not None
        changes = []
        try:
            for path in paths:
                change = self._check_script(
                    path, catalog_event=None, origin="initial_scan",
                    change_kind="initial_scan", transaction_id=transaction_id, force=True,
                    source=snapshots[path] if snapshots is not None else None,
                )
                if change is None:
                    raise RuntimeError(f"Could not capture script source: {path}")
                changes.append(change)
        except BaseException:
            self._abort_initial_scan_transaction(state)
            raise
        return state, changes

    def poll_script_source_publication(self, publication):
        """Return the exact published source bytes, or None while pending."""
        from infernux.components.script_loader import get_script_error_by_path

        state, changes = publication
        if state.transaction_id in self._script_transactions:
            if state.durable_token is None:
                for change in changes:
                    if self._script_change_collector.latest(change.path) != change.revision:
                        self._abort_initial_scan_transaction(state)
                        raise _ScriptSourceChanged(f"Script source changed during publication: {change.path}")
            return None
        if state.error is not None:
            if isinstance(state.error, (OSError, _ScriptSourceChanged)):
                raise state.error
            raise RuntimeError(f"Script publication failed: {state.error}") from state.error
        for change in changes:
            if self._script_change_collector.last_known_good(change.path) != change.revision:
                if detail := get_script_error_by_path(change.path):
                    raise RuntimeError(f"Script publication failed: {change.path}: {detail}")
                raise RuntimeError(f"Script revision was not published: {change.path}")
        return {change.path: change.source for change in changes}

    def cancel_script_source_publication(self, publication):
        state, _ = publication
        if state.transaction_id in self._script_transactions and state.durable_token is None:
            self._abort_initial_scan_transaction(state)

    def publish_script_sources(self, paths, *, snapshots=None, timeout=180.0, rebuild_helpers=False) -> dict[str, bytes]:
        """Drive the same source publication synchronously when there is no frame loop."""
        if not paths:
            return {}
        publication = self.begin_script_source_publication(
            paths, snapshots=snapshots, rebuild_helpers=rebuild_helpers,
        )
        state, _ = publication
        try:
            deadline = time.monotonic() + timeout
            while True:
                self.process_pending_reloads(force=True)
                sources = self.poll_script_source_publication(publication)
                if sources is not None:
                    return sources
                now = time.monotonic()
                if now >= deadline:
                    raise RuntimeError("Script publication did not finish")
                time.sleep(max(0., min(state.read_retry_at, deadline) - now))
        except BaseException:
            self.cancel_script_source_publication(publication)
            raise

    def publish_saved_play_scripts(self, paths) -> None:
        """Reconcile disk with the published script graph before entering Play."""
        from infernux.core.file_read_cache import read_model_frame

        with read_model_frame():
            paths = tuple(paths)
        deadline = time.monotonic() + 0.5
        while True:
            try:
                self._publish_play_snapshot(paths)
                return
            except (PermissionError, _ScriptSourceChanged):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

    def prepare_saved_play_scripts(self, enumerate_paths):
        """Publish the saved snapshot between frames, without driving a nested loop."""
        from infernux.core.file_read_cache import read_model_frame

        retry_deadline = time.monotonic() + 0.5
        while True:
            publication = None
            try:
                snapshots, missing = {}, {}
                paths = iter(enumerate_paths())
                while True:
                    slice_end = time.perf_counter() + 0.004
                    # Siblings share the plugin registry and manifest reads.
                    # Release those observations before yielding to editor edits.
                    with read_model_frame():
                        for path in paths:
                            self._read_play_script_source(path, snapshots, missing)
                            if time.perf_counter() >= slice_end:
                                break
                        else:
                            break
                    yield
                batch = self._plan_play_snapshot_publication(snapshots, missing)
                if not batch:
                    return
                publication = self.begin_script_source_publication(
                    tuple(batch), snapshots=batch, rebuild_helpers=True,
                )
                deadline = time.monotonic() + 10.0
                while self.poll_script_source_publication(publication) is None:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Script publication did not finish")
                    yield
                return
            except (PermissionError, _ScriptSourceChanged):
                if time.monotonic() >= retry_deadline:
                    raise
            finally:
                if publication is not None:
                    self.cancel_script_source_publication(publication)
            yield

    def _publish_play_snapshot(self, paths) -> None:
        batch = self._capture_play_snapshot(paths)
        if batch:
            self.publish_script_sources(tuple(batch), snapshots=batch, timeout=10., rebuild_helpers=True)

    def _capture_play_snapshot(self, paths):
        snapshots, missing = {}, {}
        for path in paths:
            self._read_play_script_source(path, snapshots, missing)
        return self._plan_play_snapshot_publication(snapshots, missing)

    def _read_play_script_source(self, path, snapshots, missing, *, refresh=False):
        key = path_key(path)
        try:
            cached = self._play_script_sources.get(key)
            if not refresh and cached is not None and cached[0].unchanged():
                snapshots[key] = (path, cached[1])
                return
            from infernux.core.file_read_cache import FileObservations
            observations = FileObservations()
            observations.watch(path)
            with open(path, "rb") as stream:
                source = stream.read()
            # Reuse the existing platform observations (Windows file USN /
            # Linux inode+parent watches). Restored mtimes and missed watchdog
            # events still invalidate bytes; unsupported journals force a read.
            if observations.unchanged():
                self._play_script_sources[key] = (observations, source)
            else:
                self._play_script_sources.pop(key, None)
            snapshots[key] = (path, source)
        except FileNotFoundError:
            self._play_script_sources.pop(key, None)
            missing[key] = path

    def _plan_play_snapshot_publication(self, snapshots, missing):
        from infernux.components.script_loader import get_script_error_by_path

        graph = self._dependency_graph
        changed = {}
        for path, source in snapshots.values():
            if graph.published_source(path) != source or get_script_error_by_path(path):
                changed[path] = source
        # A replacement may briefly remove the file while opening the snapshot.
        for path in missing.values():
            try:
                os.stat(path)
            except FileNotFoundError:
                continue
            raise _ScriptSourceChanged(f"Script source changed during publication: {path}")
        for module in graph.snapshot().modules:
            path = module.source_path
            if (module.id.path_key not in snapshots and graph.owns_path(path)
                    and (module.id.path_key in missing or not os.path.isfile(path))):
                self._commit_deleted(path)
                if graph.module_for_path(path) is not None:
                    if module.id.path_key in missing and os.path.isfile(path):
                        raise _ScriptSourceChanged(f"Script source changed during publication: {path}")
                    raise RuntimeError(f"Deleted script is still published: {path}")
        if changed:
            affected = graph.stage_transaction(changed).affected
            current_dependents = graph.affected_closure(changed)
            keys = {path_key(path) for path in changed} | {module.path_key for module in (*affected, *current_dependents)}
            batch = dict(snapshots[key] for key in sorted(keys & snapshots.keys()))
            return batch
        return {}

    @staticmethod
    def _is_meta_sidecar_path(file_path: str) -> bool:
        lower = portable_path(file_path).lower()
        return lower.endswith(".meta") and not lower.endswith(".meta.tmp")

    @staticmethod
    def _owner_path_for_meta_sidecar(meta_path: str) -> str:
        return meta_path[:-5]

    def _should_ignore(self, file_path: str) -> bool:
        """Ignore sidecars as source assets; their events have a separate path."""
        lower = portable_path(file_path).lower()
        if (
            is_version_control_path(file_path)
            or lower.endswith(".meta")
            or lower.endswith(".meta.tmp")
            or lower.endswith(".tmp")
            or _is_blender_backup_path(file_path)
            or is_document_store_temporary_path(file_path)
        ):
            return True
        if "/__pycache__/" in lower or lower.endswith((".pyc", ".pyo")):
            return True
        basename = lower.rsplit("/", 1)[-1]
        if basename == "imgui.ini":
            return True
        return False

    def _is_editor_translation_change(self, file_path: str) -> bool:
        project_root = str(
            getattr(self._dependency_graph, "project_root", "") or ""
        )
        return bool(project_root) and _is_plugin_editor_translation_catalog(
            file_path, project_root
        )

    def on_created(self, event):
        if not event.is_directory and self._is_meta_sidecar_path(event.src_path):
            self._submit_metadata_change(event.src_path)
            return
        if event.is_directory or self._should_ignore(event.src_path):
            return
        lower = str(event.src_path or "").lower()
        script_change = is_host_python_source(lower)
        editor_catalog_change = self._is_editor_translation_change(event.src_path)
        registered_guid = self._asset_database.get_guid_from_path(event.src_path)
        self._coordinator.submit(
            # Atomic external writers can report a replacement at an already
            # registered path as CREATED. The existing GUID makes this a
            # content revision, never a second asset identity.
            AssetFsEventKind.MODIFIED if registered_guid else AssetFsEventKind.CREATED,
            event.src_path,
            guid_hint=registered_guid,
            unresolved_identity=not registered_guid,
            debounce_seconds=0.0 if script_change or editor_catalog_change else None,
        )
        if script_change or editor_catalog_change:
            self._wake_editor()

    def on_deleted(self, event):
        if event.is_directory:
            return
        if self._is_meta_sidecar_path(event.src_path):
            owner_path = self._owner_path_for_meta_sidecar(event.src_path)
            if self._should_ignore(owner_path):
                return
            self._coordinator.submit(
                AssetFsEventKind.META_DELETED,
                owner_path,
            )
            return
        if self._should_ignore(event.src_path):
            return
        self._coordinator.submit(
            AssetFsEventKind.DELETED,
            event.src_path,
            guid_hint=self._asset_database.get_guid_from_path(event.src_path),
        )
        if self._is_editor_translation_change(event.src_path):
            self._wake_editor()

    def on_modified(self, event):
        if not event.is_directory and self._is_meta_sidecar_path(event.src_path):
            self._submit_metadata_change(event.src_path)
            return
        if event.is_directory or self._should_ignore(event.src_path):
            return
        lower = str(event.src_path or "").lower()
        script_change = is_host_python_source(lower)
        editor_catalog_change = self._is_editor_translation_change(event.src_path)
        self._coordinator.submit(
            AssetFsEventKind.MODIFIED,
            event.src_path,
            debounce_seconds=0.0 if script_change or editor_catalog_change else None,
        )
        if script_change or editor_catalog_change:
            self._wake_editor()

    def on_moved(self, event):
        if event.is_directory:
            return
        if self._is_meta_sidecar_path(event.dest_path):
            self._submit_metadata_change(event.dest_path)
            return
        if self._is_meta_sidecar_path(event.src_path):
            self.on_deleted(event)
            return
        if self._should_ignore(event.dest_path):
            return
        source_guid = self._asset_database.get_guid_from_path(event.src_path)
        source_registered = bool(source_guid)
        # Only a registered source has asset identity to relocate. Editors
        # may publish via arbitrarily named staging files, including ignored
        # .tmp files; these writes update/import the destination instead.
        if source_registered and self._should_ignore(event.src_path):
            return
        self._coordinator.submit(
            AssetFsEventKind.MOVED,
            event.src_path,
            destination=event.dest_path,
            guid_hint=(source_guid if source_registered else
                       self._asset_database.get_guid_from_path(event.dest_path)),
            source_registered=source_registered,
            debounce_seconds=(
                0.0
                if is_host_python_source(event.dest_path)
                or self._is_editor_translation_change(event.dest_path)
                else None
            ),
        )
        destination_lower = str(event.dest_path or "").lower()
        if is_host_python_source(destination_lower) or self._is_editor_translation_change(event.dest_path):
            self._wake_editor()

    def _submit_metadata_change(self, meta_path: str) -> None:
        owner_path = self._owner_path_for_meta_sidecar(meta_path)
        if not self._should_ignore(owner_path):
            self._coordinator.submit(AssetFsEventKind.META_MODIFIED, owner_path)
            self._wake_editor()

    @property
    def pending_count(self) -> int:
        return (
            self._coordinator.pending_count
            + int(self._active_watcher_import is not None)
            + len(self._watcher_shader_reloads)
            + len(self._registered_shader_imports)
            + self._script_change_collector.pending_count
            + self._script_change_collector.completed_count
        )

    def process_pending_reloads(self, *, force: bool = False) -> int:
        """Drain frontend results and commit events on the owner thread.

        The frontend is pumped here only when forced or when no manager-owned
        watcher worker is attached.  Normal frames consume completed frontend
        results only; all AssetDatabase, registry, and live publication work
        remains on this owner thread.
        """
        if force or not self._frontend_worker_running:
            self.process_script_worker()

        if force and self._active_watcher_import is not None:
            self._asset_database._complete_pending_watcher_import()
        if self._active_watcher_import is None:
            self._poll_watcher_shader_reloads(wait=force)

        # The catalog has one writer. A shader that has finished its catalog
        # transaction keeps only its coordinator claim while Slang is running.
        # That claim orders edits to this source while unrelated assets proceed.
        events = (self._coordinator.drain(force=force, max_events=None if force else 1)
                  if self._active_watcher_import is None else ())
        if events:
            request_full_speed = getattr(self._engine, "request_full_speed_frame", None)
            if callable(request_full_speed):
                request_full_speed()
        for event in events:
            if not self._coordinator.begin_dispatch(event):
                continue
            retained = False
            try:
                # A catalog transaction owns mutation until its prepared
                # commit is published on this thread.
                # Watcher events observed during that interval are valid work,
                # not failed imports.  Requeue them without consuming the
                # bounded importer retry budget or emitting user-facing errors.
                if (getattr(self._asset_database, "refresh_pending", False) or
                        getattr(self._asset_database, "model_reimport_publishing", False)):
                    self._reschedule_asset_event(event, retry=False)
                    continue
                retained = self._dispatch_event(event)
                if retained and force:
                    self._asset_database._complete_pending_watcher_import()
                    self._poll_watcher_shader_reloads(wait=True)
                elif force and event.kind is AssetFsEventKind.MOVED and event.project_write is not None:
                    relocated = self._coordinator.claim_relocated_project_write(event)
                    if relocated is not None:
                        events.append(relocated)
            except Exception as exc:
                self._handle_asset_event_failure(event, exc)
            finally:
                if not retained:
                    self._coordinator.complete(event)

        # Dispatch first: a script event can submit its immutable snapshot to
        # the frontend worker, whose result may already be ready by the time
        # this frame reaches publication. This also avoids always charging a
        # full extra editor frame after every save.
        processed = self._drain_script_results()

        # Asset dispatch may have submitted a script snapshot.  A forced or
        # worker-less call must be deterministic, so finish that same batch.
        if force or not self._frontend_worker_running:
            self.process_script_worker()
            processed += self._drain_script_results()
        if self._registered_shader_imports:
            self._poll_registered_shader_imports(wait=force)
        return processed + len(events)

    def pending_refreshed_shader_sources(self) -> set[str]:
        return {guid for _, _, _, _, _, sources in self._registered_shader_imports.values() for guid in sources}

    def prepare_registered_shader(self, path, guid, *, previous_path="", removed_surface=False, refreshed_sources=()):
        """Prepare the program changes from a committed catalog revision."""
        from infernux.engine.interaction import current_action_origin

        native = self._engine
        if not native.has_renderer:
            return
        previous = self._registered_shader_imports.pop(guid, None)
        if previous is not None:
            previous[2].cancel()
        if refreshed_sources:
            sources = set(refreshed_sources)
            for key, publication in tuple(self._registered_shader_imports.items()):
                if key in sources or not sources.isdisjoint(publication[-1]):
                    publication[2].cancel()
                    del self._registered_shader_imports[key]
        if previous_path:
            self._rejected_compiled_assets.discard(path_key(previous_path))
            # Relocation can overtake a queued save. Prepare the destination's
            # metadata and program together from its current source revision.
            if not refreshed_sources and self._coordinator.relocate_project_write(previous_path, path, guid):
                self._wake_editor()
                return
        if refreshed_sources:
            ticket = native._begin_shader_author_reload(path, refreshed_sources=refreshed_sources)
        else:
            ticket = (native._begin_shader_author_reload(path, guid) if removed_surface
                      else native._begin_shader_author_reload(path))
        self._registered_shader_imports[guid] = (path, native, ticket, current_action_origin(), removed_surface,
                                                 refreshed_sources)
        self._wake_editor()

    def submit_project_shader_edit(self, path: str) -> None:
        """Hand a committed Project source revision to the shared import queue."""
        from infernux.core.assets import AssetManager
        from infernux.engine.interaction import current_action_origin

        fingerprint = AssetManager._capture_file_fingerprint(path)
        authored = ProjectSourceWrite(current_action_origin().value, fingerprint)
        guid = self._asset_database.get_guid_from_path(path)
        self._coordinator.submit(AssetFsEventKind.MODIFIED, path, guid_hint=guid, debounce_seconds=0,
                                 project_write=authored)
        AssetManager._remember_watcher_echo("modified", path, "", fingerprint)
        self._wake_editor()

    def _watcher_has_successor(self, event: AssetFsEvent) -> bool:
        if event.project_write is not None:
            from infernux.core.assets import AssetManager

            self._coordinator.acknowledge_project_write_echo(
                event, lambda: AssetManager._capture_file_fingerprint(event.path) == event.project_write.fingerprint,
            )
        return self._coordinator.has_source_successor(event)

    def _poll_registered_shader_imports(self, *, wait: bool) -> None:
        from infernux.core.assets import AssetManager
        from infernux.engine.interaction import action_origin_scope

        for guid, (path, native, ticket, origin, removed_surface, refreshed_sources) in tuple(
            self._registered_shader_imports.items()
        ):
            source_current = (not self._asset_database.get_path_from_guid(guid) if removed_surface
                              else self._asset_database.get_guid_from_path(path) == guid)
            if not source_current:
                ticket.cancel()
                del self._registered_shader_imports[guid]
                continue
            try:
                error = native._try_commit_shader_author_reload(ticket, wait=wait)
                while (removed_surface or refreshed_sources) and ticket.superseded:
                    ticket = (native._begin_shader_author_reload(path, guid) if removed_surface else
                              native._begin_shader_author_reload(path, refreshed_sources=refreshed_sources))
                    self._registered_shader_imports[guid] = (path, native, ticket, origin, removed_surface,
                                                             refreshed_sources)
                    if not wait:
                        error = None
                        self._wake_editor()
                        break
                    error = native._try_commit_shader_author_reload(ticket, wait=True)
            except Exception as exc:
                ticket.cancel()
                del self._registered_shader_imports[guid]
                Debug.log_error(f"Shader publication failed: {path}: {exc}")
                continue
            if error is None:
                continue
            del self._registered_shader_imports[guid]
            if not ticket.superseded:
                with action_origin_scope(origin):
                    if removed_surface:
                        sources = native._shader_reload_sources
                        if sources:
                            AssetManager._publish_shader_compile_result(sources[0], error, native)
                            if not error:
                                self._notify_shader_reloaded(sources[0])
                    else:
                        if refreshed_sources:
                            AssetManager._record_refreshed_shader_outcome(refreshed_sources, error)
                        AssetManager._publish_shader_compile_result(path, error, native)
                        if error:
                            self._rejected_compiled_assets.add(path_key(path))
                        else:
                            self._rejected_compiled_assets.discard(path_key(path))
                            AssetManager.note_imported_disk_change(path, capture_file_state=False)
                            self._notify_shader_reloaded(path)
                self._wake_editor()
            if not wait:
                break

    def _poll_watcher_shader_reloads(self, *, wait: bool) -> None:
        for event, (native, ticket, finish) in tuple(self._watcher_shader_reloads.items()):
            try:
                if self._watcher_has_successor(event):
                    ticket.cancel()
                    outcome, error = "superseded", ""
                else:
                    error = native._try_commit_shader_author_reload(ticket, wait=wait)
                    if error is None:
                        continue
                    outcome = "superseded" if ticket.superseded else "published"
            except Exception as exc:
                ticket.cancel()
                outcome = "failed"
                error = exc
            del self._watcher_shader_reloads[event]
            finish(outcome, error)
            if not wait and outcome != "superseded":
                break

    def _handle_asset_event_failure(self, event: AssetFsEvent, exc: Exception) -> None:
        if isinstance(exc, _AssetLocalWritePending):
            self._reschedule_asset_event(event, retry=False)
        elif isinstance(exc, _AssetImportRejected):
            # Recompiling identical invalid source cannot make it valid.
            if exc.compiled:
                self._rejected_compiled_assets.add(path_key(event.destination or event.path))
        elif isinstance(exc, (_AssetImportNotReady, PermissionError)):
            if not self._reschedule_asset_event(event, retry=True):
                Debug.log_error(f"Asset event exhausted retries: {event}: {exc}")
        else:
            Debug.log_error(f"Asset event failed: {event}: {exc}")

    def _reschedule_asset_event(self, event: AssetFsEvent, *, retry: bool, authored_guid: str = "") -> bool:
        # An importer can wait after its create/move catalog commit. The
        # remaining work is then a content revision at the published path,
        # rather than another identity mutation. Only waiting work needs this
        # owner-thread lookup; successful imports do not pay for it.
        published = False
        if event.kind in (AssetFsEventKind.CREATED, AssetFsEventKind.MOVED):
            guid = self._asset_database.get_guid_from_path(event.destination or event.path)
            published = bool(guid) and (not event.guid_hint or guid == event.guid_hint)
        if retry:
            return self._coordinator.retry(event, asset_published=published, authored_guid=authored_guid)
        self._coordinator.defer(event, asset_published=published, authored_guid=authored_guid)
        return True

    def _record_frontend_failure(self, result: ScriptChangeResult) -> None:
        from infernux.components.script_loader import set_script_error

        diagnostic = result.diagnostic
        if diagnostic is None:
            message = "script frontend rejected the source"
            line = None
        else:
            location = ""
            if diagnostic.line is not None:
                location = f":{diagnostic.line}"
            message = diagnostic.message
            line = diagnostic.line
            message = f"{os.path.basename(result.path)}{location}  {message}"
        set_script_error(result.path, message)
        Debug.set_diagnostic("script.compile", path_key(result.path), message,
                             source_file=result.path, source_line=line or 0,
                             details=(f"{diagnostic.phase}: {diagnostic.code}\n{diagnostic.message}"
                                      if diagnostic is not None else ""))

    @staticmethod
    def _require_current_script_source(result: ScriptChangeResult) -> None:
        try:
            with open(result.path, "rb") as source_file:
                if source_file.read() == result.source:
                    return
        except FileNotFoundError:
            pass
        raise _ScriptSourceChanged(f"Script source changed during publication: {result.path}")

    @staticmethod
    def _defer_locked_script(state: _ScriptPublicationTransaction, error: PermissionError) -> bool:
        now = time.monotonic()
        if not state.read_deadline:
            state.read_deadline = now + 0.5
        if now < state.read_deadline:
            state.read_retry_at = now + 0.01
            return True
        state.error = error
        state.failed = True
        Debug.log_error(f"Could not read script for reload: {error}", source_file=error.filename or "")
        return False

    def _transaction_for_result(self, result: ScriptChangeResult):
        transaction_id = result.change.transaction_id
        state = self._script_transactions.get(transaction_id)
        if state is None:
            state = _ScriptPublicationTransaction(
                transaction_id,
                (result.path,),
                initial_scan=result.change.change_kind == "initial_scan",
            )
            self._script_transactions[transaction_id] = state
        elif not state.has_path(result.path):
            # A transaction may discover additional members while its root is
            # being processed.  The owner records them before publication.
            state.add_paths((result.path,))
        # The collector intentionally coalesces identical source snapshots and
        # keeps the first transaction as their publication owner. Internal
        # editor/MCP writes can therefore carry a later watchdog transaction
        # ID as provenance. That is an echo, not a mixed publication batch:
        # only the canonical transaction can claim or commit this revision.
        # Rejecting the canonical owner here made every internally-created
        # script fail as soon as its filesystem echo arrived.
        return state

    def _initial_scan_superseded(
        self,
        state: _ScriptPublicationTransaction,
    ) -> bool:
        """Return whether an initial member moved to a newer revision.

        ``ScriptChangeCollector`` intentionally removes stale results when a
        newer generation is submitted.  Therefore checking only
        ``state.results`` cannot detect this race; the journal's latest
        generation is the durable source of truth.
        """
        if state.capture_incomplete:
            return True
        for path in state.expected_paths:
            expected_generation = state.expected_generations.get(path_key(path))
            latest = self._script_change_collector.latest(path)
            if latest is None:
                # A deleted member is removed from the replacement barrier;
                # it is not allowed to keep startup blocked forever.
                continue
            if (
                expected_generation is not None
                and latest.generation != expected_generation
            ):
                return True
        return False

    def _abort_initial_scan_transaction(
        self,
        state: _ScriptPublicationTransaction,
    ) -> None:
        """Atomically retire an obsolete initial barrier.

        Only still-current old-generation results are passed to the collector;
        superseded members have already been removed by the collector and
        must not make cleanup fail.  The collector keeps diagnostics while
        discarding pending/failed publication candidates.
        """
        self._retired_script_transactions.add(state.transaction_id)
        surviving_paths: list[str] = []
        for path in state.expected_paths:
            result = state.results.get(path_key(path))
            latest = self._script_change_collector.latest(path)
            if (
                result is not None
                and latest is not None
                and latest.generation == result.generation
                and result.change.transaction_id == state.transaction_id
            ):
                surviving_paths.append(path)
        if surviving_paths:
            discarded = self._script_change_collector.abort_transaction(
                surviving_paths,
                transaction_id=state.transaction_id,
            )
            if not discarded:
                Debug.log_error(
                    "Failed to retire superseded initial script scan "
                    f"(transaction={state.transaction_id})"
                )
        self._remove_script_transaction(state)

    def _restart_initial_scan_transaction(
        self,
        state: _ScriptPublicationTransaction,
    ) -> None:
        """Restart one initial barrier from the current disk snapshot."""
        paths = tuple(
            path
            for path in state.expected_paths
            if os.path.isfile(path)
        )
        self._abort_initial_scan_transaction(state)
        if not paths:
            return
        transaction_id = self.begin_script_transaction(
            paths,
            initial_scan=True,
        )
        submitted = 0
        for path in paths:
            # Force a fresh generation even if the journal still contains the
            # superseded initial source.  _check_script reads the bytes at the
            # point of restart, so the user's newest edit is in this barrier.
            if self._check_script(
                path,
                catalog_event=None,
                origin="initial_scan",
                change_kind="initial_scan",
                transaction_id=transaction_id,
                force=True,
            ) is not None:
                submitted += 1
        if not submitted:
            self._remove_script_transaction(
                self._script_transactions[transaction_id]
            )
            return

    def _seed_script_dependency_closure(
        self,
        state: _ScriptPublicationTransaction,
        result: ScriptChangeResult,
    ) -> None:
        """Stage the root graph and enqueue its complete affected closure."""
        if (
            self._dependency_graph is None
            or state.initial_scan
            or state.closure_seeded
            or result.change.change_kind == "dependency"
            or result.change.origin == "dependency"
        ):
            return
        if state.read_retry_at and time.monotonic() < state.read_retry_at:
            return
        graph = self._dependency_graph
        graph_upserts = {
            result.path: result.source
        } if graph.owns_path(result.path) else {}
        graph_removals = tuple(
            path
            for path in state.retire_paths
            if graph.module_for_path(path) is not None
        )
        if not graph_upserts and not graph_removals:
            state.closure_seeded = True
            return
        try:
            stage = graph.stage_transaction(
                graph_upserts,
                removals=graph_removals,
            )
        except Exception as exc:
            state.error = exc
            state.failed = True
            Debug.log_error(
                f"Script dependency transaction staging failed for {result.path}: {exc}"
            )
            return

        retired_keys = {path_key(path) for path in state.retire_paths}
        dependent_paths = []
        for module_id in stage.affected:
            record = self._dependency_graph.module_for_path(module_id.path_key)
            if record is None:
                continue
            dependent_path = record.source_path
            if (
                path_key(dependent_path) == result.change.identity_key
                or not is_host_python_source(dependent_path)
                or path_key(dependent_path) in retired_keys
            ):
                continue
            if not state.has_path(dependent_path):
                dependent_paths.append(dependent_path)
        sources = {}
        for dependent_path in dependent_paths:
            try:
                with open(dependent_path, "rb") as stream:
                    sources[dependent_path] = stream.read()
            except PermissionError as exc:
                self._defer_locked_script(state, exc)
                return
            except FileNotFoundError as exc:
                state.error = exc
                state.failed = True
                Debug.log_error(
                    f"Script dependency transaction member disappeared: {dependent_path}"
                )
                return
        state.graph_stage = stage
        state.closure_seeded = True
        state.add_paths(dependent_paths)
        for dependent_path, source in sources.items():
            self._check_script(
                dependent_path,
                catalog_event=None,
                origin="dependency",
                change_kind="dependency",
                transaction_id=state.transaction_id,
                force=True,
                source=source,
            )

    def _publish_script_registry_member(self, result: ScriptChangeResult) -> None:
        """Publish the rollbackable component registry entry."""
        from infernux.components.registry import register_component_script

        register_component_script(result.path, source=result.source)

    def _publish_script_post_commit_member(self, result: ScriptChangeResult) -> None:
        """Publish diagnostics and callbacks after collector LKG commit."""
        from infernux.components.script_loader import _clear_script_error

        _clear_script_error(result.path)
        from infernux.engine.startup_warmup import source_declares_startup_warmup
        key = path_key(result.path)
        if source_declares_startup_warmup(result.source, result.path):
            self._startup_warmup_paths[key] = result.path
        else:
            self._startup_warmup_paths.pop(key, None)
        rm = ResourcesManager.instance()
        if rm is not None:
            # The initial project scan only registers the current source and
            # must preserve a matching persisted warmup record.  Dependency
            # members are likewise publication bookkeeping for the root edit;
            # the root change owns invalidation and the warmup run.  Clearing
            # the cache here made every fresh editor start compile all hooks
            # again, even when the source hash was unchanged.
            change = result.change
            origins = (change.origin, *change.merged_origins)
            kinds = (change.change_kind, *change.merged_change_kinds)
            warmup_required = any(
                value not in {"initial_scan", "dependency"}
                for value in (*origins, *kinds)
            )
            if warmup_required:
                from infernux.engine.startup_warmup import invalidate_source
                invalidate_source(result.path, project_path=rm._project_path)
            catalog_event = result.change.effective_catalog_event
            if catalog_event is not None:
                rm.notify_script_catalog_changed(result.path, catalog_event)
            abs_path = path_key(result.path)
            for callback in list(rm._script_reload_callbacks.get(abs_path, [])):
                callback(result.path)
            if warmup_required:
                from infernux.engine.startup_warmup import run_script_warmup
                run_script_warmup(
                    result.path,
                    project_path=rm._project_path,
                    scope="script-save",
                )

    def _rollback_script_publication(self, token: _ScriptPublicationRollback) -> None:
        rollback_errors: list[str] = []
        if token.play_batch is not None:
            play_mode = __import__(
                "infernux.engine.play_mode",
                fromlist=("PlayModeManager",),
            ).PlayModeManager.instance()
            if play_mode is not None:
                try:
                    play_mode.rollback_script_reload_batch(token.play_batch)
                except Exception as exc:
                    rollback_errors.append(f"live script rollback failed: {exc}")
        if token.registry_snapshot is not None:
            from infernux.components.registry import restore_component_registry_state
            try:
                restore_component_registry_state(token.registry_snapshot)
            except Exception as exc:
                rollback_errors.append(f"component registry rollback failed: {exc}")
        graph = self._dependency_graph
        rollback = getattr(graph, "rollback_transaction", None)
        if (
            graph is not None
            and token.graph_transaction is not None
            and token.graph_committed
            and callable(rollback)
        ):
            try:
                rollback(token.graph_transaction)
            except Exception as exc:
                rollback_errors.append(f"dependency graph rollback failed: {exc}")
        if rollback_errors:
            raise RuntimeError("; ".join(rollback_errors))

    @staticmethod
    def _finalize_script_publication(token: _ScriptPublicationRollback) -> None:
        if token.play_batch is None:
            return
        play_mode = __import__(
            "infernux.engine.play_mode",
            fromlist=("PlayModeManager",),
        ).PlayModeManager.instance()
        if play_mode is None:
            raise RuntimeError("script publication owner disappeared before finalization")
        play_mode.finalize_script_reload_batch(token.play_batch)

    def _complete_durable_script_publication(
        self,
        state: _ScriptPublicationTransaction,
    ) -> bool:
        """Finish irreversible work after collector LKG has advanced once."""
        token = state.durable_token
        if token is None:
            return False
        if not state.durable_finalized:
            try:
                self._finalize_script_publication(token)
            except Exception as exc:
                Debug.log_error(
                    f"Script publication finalization failed and will retry "
                    f"(transaction={state.transaction_id}): {exc}"
                )
                return False
            state.durable_finalized = True
        if state.retire_paths and not state.durable_move_finalized:
            try:
                self._finalize_script_move(state)
            except Exception as exc:
                Debug.log_error(
                    f"Script move finalization failed and will retry "
                    f"(transaction={state.transaction_id}): {exc}"
                )
                return False
            state.durable_move_finalized = True
        for result in state.durable_ordered:
            try:
                self._publish_script_post_commit_member(result)
            except Exception as exc:
                # Catalog/UI observers are post-commit notifications.  A bad
                # observer must not roll back a durable script commit.
                Debug.log_error(
                    f"Script post-commit callback failed for {result.path}: {exc}"
                )
        self._remove_script_transaction(state)
        return True

    def _ordered_script_results(
        self,
        state: _ScriptPublicationTransaction,
        stage,
    ) -> tuple[ScriptChangeResult, ...]:
        """Map final dependency-first graph order back to frontend results."""
        by_key = {
            path_key(result.path): result
            for result in state.results.values()
        }
        ordered: list[ScriptChangeResult] = []
        seen: set[str] = set()
        if stage is not None:
            for module_id in stage.ordered_modules:
                key = module_id.path_key
                result = by_key.get(key)
                if result is not None and key not in seen:
                    seen.add(key)
                    ordered.append(result)
        for path in state.expected_paths:
            key = path_key(path)
            result = by_key.get(key)
            if result is not None and key not in seen:
                seen.add(key)
                ordered.append(result)
        return tuple(ordered)

    def _publish_script_transaction(
        self,
        state: _ScriptPublicationTransaction,
        ready: tuple[ScriptChangeResult, ...],
        *,
        replacing_scene=None,
    ):
        """Publish one complete ready closure under the collector lock."""
        from infernux.components.registry import (
            snapshot_component_registry_state,
        )
        from infernux.components.script_loader import ScriptHelperLayoutChanged, ScriptLoadError, set_script_error
        from infernux.engine.play_mode import (
            PlayModeManager,
            ScriptReloadBatchInput,
        )

        graph = self._dependency_graph
        ready_stage = None
        if graph is not None:
            graph_upserts = {
                result.path: result.source
                for result in ready
                if graph.owns_path(result.path)
            }
            graph_removals = tuple(
                path
                for path in state.retire_paths
                if graph.module_for_path(path) is not None
            )
            if graph_upserts or graph_removals:
                ready_stage = graph.stage_transaction(
                    graph_upserts,
                    removals=graph_removals,
                )
        registry_snapshot = snapshot_component_registry_state()
        play_mode = PlayModeManager.instance()
        play_batch = None
        token = _ScriptPublicationRollback(
            registry_snapshot=registry_snapshot,
            graph_transaction=ready_stage,
        )
        try:
            ordered = self._ordered_script_results(state, ready_stage)
            move_owner_key = (
                path_key(state.expected_paths[0])
                if state.expected_paths
                else ""
            )
            if play_mode is not None:
                revisions = tuple(
                    ScriptReloadBatchInput(
                        file_path=result.path,
                        script_guid=(
                            self._asset_database.get_guid_from_path(result.path) or ""
                        ),
                        source=result.source,
                        code=(
                            result.artifact.code
                            if result.artifact is not None
                            else None
                        ),
                        retire_script_paths=(
                            state.retire_paths
                            if path_key(result.path) == move_owner_key
                            else ()
                        ),
                    )
                    for result in ordered
                )
                options = {"replacing_scene": replacing_scene} if replacing_scene is not None else {}
                if state.rebuild_helpers:
                    options["rebuild_helpers"] = True
                play_batch = play_mode.prepare_script_reload_batch(revisions, **options)
                token.play_batch = play_batch
                outcome = play_mode.commit_script_reload_batch(play_batch)
                if not outcome.success:
                    raise ScriptLoadError(outcome.error or "Script publication rejected", source_file=ordered[0].path)
                for result in ordered:
                    self._publish_script_registry_member(result)
            else:
                for result in ordered:
                    if not self._publish_valid_script(
                        result.path,
                        source=result.source,
                        code=(
                            result.artifact.code
                            if result.artifact is not None
                            else None
                        ),
                        catalog_event=result.change.effective_catalog_event,
                        _defer_post_commit=True,
                    ):
                        raise RuntimeError(
                            f"headless script publication rejected for {result.path}"
                        )

            if ready_stage is not None:
                mutation = graph.commit_transaction(ready_stage)
                token.graph_committed = True
                self._last_dependency_affected = tuple(mutation.affected)
            return token
        except Exception as exc:
            self._rollback_script_publication(token)
            state.error = exc
            if replacing_scene is not None:
                raise
            source_file = exc.source_file if isinstance(exc, ScriptLoadError) else ""
            source_line = exc.source_line if isinstance(exc, ScriptLoadError) else 0
            if isinstance(exc, ScriptHelperLayoutChanged) and not state.rebuild_helpers:
                Debug.log_warning(f"{source_file}: {exc}")
                return False
            if source_file:
                set_script_error(source_file, str(exc))
            Debug.log_error(
                f"Script transaction publication failed "
                f"(transaction={state.transaction_id}): {exc}",
                source_file=source_file,
                source_line=source_line,
            )
            return False

    def prepare_disk_scene_scripts(self, scene, document):
        """Prepare the script revision needed to interpret a new disk scene."""
        iterator = self.iter_prepare_disk_scene_scripts(scene, document)
        while True:
            try:
                pending = next(iterator)
            except StopIteration as completed:
                return completed.value
            if pending is not None:
                pending.result()

    def iter_prepare_disk_scene_scripts(self, scene, document):
        """Inspect disk snapshots incrementally, then publish changed schema atomically."""
        from infernux.engine.component_restore import (
            _collect_scene_document_python_descriptors,
            _decode_python_component_record,
            resolve_script_from_guid,
        )
        from infernux.engine.play_mode import PlayModeManager
        from infernux.engine.script_dependency_graph import DependencyKind

        graph = self._dependency_graph
        if graph is None or PlayModeManager.instance() is None:
            return None
        _, _, descriptors = _collect_scene_document_python_descriptors(document)
        script_guids = {
            _decode_python_component_record(descriptor, location)[0]
            for _, location, descriptor in descriptors
        }
        roots = set()
        for guid in script_guids:
            path = resolve_script_from_guid(guid, self._asset_database)
            if path and graph.owns_path(path):
                roots.add(path)
        if not roots:
            return None

        python_catalog = self._disk_python_catalog() | roots
        snapshots, missing = {}, {}
        # An unchanged, resolved closure only needs the published modules.
        # A new catalog entry may resolve an import previously seen as external.
        for path in roots.union(graph.dependency_paths(roots)):
            record = graph.module_for_path(path)
            if record is None or record.parse_error or any(
                edge.target is None and edge.kind in (DependencyKind.UNRESOLVED, DependencyKind.DYNAMIC)
                for edge in record.dependencies
            ):
                break
            self._read_play_script_source(path, snapshots, missing)
            yield
            captured = snapshots.get(path_key(path))
            if captured is None or graph.published_source(path) != captured[1]:
                break
        else:
            if all(
                graph.module_for_path(path) is not None or not graph.owns_path(path)
                for path in python_catalog
            ):
                return None

        # Reparse changed files together so newly added imports and their
        # providers can be published in the same transaction.
        sources = {}
        changed = {}
        for path in sorted(python_catalog):
            if not is_host_python_source(path) or not graph.owns_path(path):
                continue
            key = path_key(path)
            if key not in snapshots and key not in missing:
                self._read_play_script_source(path, snapshots, missing)
                yield
            captured = snapshots.get(key)
            if captured is None:
                continue
            _, source = captured
            sources[key] = (path, source)
            if graph.published_source(path) != source:
                changed[path] = source
        if not changed:
            return None
        candidate = yield from self._iter_stage_disk_graph(changed)
        dependencies = candidate.dependency_paths(roots)
        relevant = {path: source for path, source in changed.items() if path_key(path) in dependencies}
        if not relevant:
            return None
        affected = (yield from self._iter_stage_disk_graph(relevant)).affected
        paths = {path_key(path) for path in relevant} | {member.path_key for member in affected}
        # Compile the disk snapshot independently of the watcher queue. The
        # queue may be handling an earlier half of this same external write.
        collector = ScriptChangeCollector()
        state = _ScriptPublicationTransaction(uuid.uuid4().hex)
        for key in sorted(paths & sources.keys()):
            path, source = sources[key]
            state.add_paths((path,))
            collector.submit(path, source, origin="editor", transaction_id=state.transaction_id)
        results = tuple(collector.process_worker_batch())
        for result in results:
            if not result.succeeded:
                detail = result.diagnostic.message if result.diagnostic else "script source could not be compiled"
                raise RuntimeError(f"{result.path}: {detail}")
            self._require_current_script_source(result)
            state.results[result.change.identity_key] = result
        token = self._publish_script_transaction(state, results, replacing_scene=scene)
        if not token:
            raise RuntimeError("script source changed while the disk scene was loading")
        state.durable_token = token
        state.durable_ordered = self._ordered_script_results(state, token.graph_transaction)
        return state

    def finish_disk_scene_scripts(self, state, *, published: bool) -> None:
        if not published:
            self._rollback_script_publication(state.durable_token)
            return
        # Use the existing retryable finalization path after the scene commit.
        self._script_transactions[state.transaction_id] = state
        self._complete_durable_script_publication(state)

    def _remove_script_transaction(self, state: _ScriptPublicationTransaction) -> None:
        self._script_transactions.pop(state.transaction_id, None)
        if self._initial_scan_transaction_id == state.transaction_id:
            self._initial_scan_transaction_id = None

    def _retire_rejected_script_sources(self, state, surviving_paths) -> None:
        from infernux.components.registry import unregister_component_script
        from infernux.components.script_loader import get_script_error_by_path, retire_script_module, set_script_error
        from infernux.engine.play_mode import PlayModeManager
        from infernux.host.queries import emit_signal
        from infernux.renderstack.discovery import retire_rejected_discovery_source

        if isinstance(state.error, _ScriptSourceChanged):
            return
        rejected = tuple(
            path for path in surviving_paths
            if not state.initial_scan or not state.results[path_key(path)].succeeded
        )
        if not rejected:
            return
        graph = self._dependency_graph
        paths = dict.fromkeys((*rejected, *state.retire_paths))
        if graph is not None:
            for identity in graph.affected_closure(rejected):
                record = graph.module_for_path(identity.path_key)
                if record is not None:
                    paths[record.source_path] = None
        reason = next(
            (value for path in rejected if (value := get_script_error_by_path(path))),
            str(state.error or "Saved script revision could not be published"),
        )
        play_mode = PlayModeManager.instance()
        resources = ResourcesManager.instance()
        for path in paths:
            error = get_script_error_by_path(path) or reason
            set_script_error(path, error)
            guid = self._asset_database.get_guid_from_path(path)
            if play_mode is not None and guid:
                play_mode.mark_components_missing_for_script(guid, path, error=error)
            unregister_component_script(path)
            retire_script_module(path)
            if retire_rejected_discovery_source(path, error) and resources is not None:
                resources.notify_script_catalog_changed(path, "modified")
        emit_signal("scripts.changed")

    def _discard_failed_script_transaction(
        self,
        state: _ScriptPublicationTransaction,
    ) -> bool:
        if not state.complete():
            return False
        # A member can be superseded while another member of this transaction
        # is still current.  Discard only the surviving old-generation subset;
        # the collector owns the newer generation and must keep it pending.
        rejected_paths = []
        surviving_paths = []
        for path in state.expected_paths:
            result = state.results.get(path_key(path))
            if (
                result is not None
                and result.change.transaction_id == state.transaction_id
                and self._script_change_collector.latest(path) == result.change.revision
            ):
                # A rejected publisher releases its claim and removes the
                # completed result. The disk revision still owns retirement.
                rejected_paths.append(path)
                if self._script_change_collector.current_result(path) is not None:
                    surviving_paths.append(path)
        self._retire_rejected_script_sources(state, rejected_paths)
        discarded = True
        if surviving_paths:
            discarded = self._script_change_collector.abort_transaction(
                surviving_paths,
                transaction_id=state.transaction_id,
            )
            if not discarded:
                Debug.log_error(
                    f"Failed to discard surviving script transaction members "
                    f"(transaction={state.transaction_id})"
                )
        self._remove_script_transaction(state)
        return discarded

    def _try_publish_script_transaction(
        self,
        state: _ScriptPublicationTransaction,
    ) -> bool:
        if state.durable_token is not None:
            return self._complete_durable_script_publication(state)
        if state.failed:
            return self._discard_failed_script_transaction(state)
        if not state.complete() or (self._dependency_graph is not None and not state.closure_seeded):
            return False
        if state.read_retry_at and time.monotonic() < state.read_retry_at:
            return False
        if any(not result.succeeded for result in state.results.values()):
            state.failed = True
            return self._discard_failed_script_transaction(state)
        try:
            # Reading may need to wait for the writer. Keep the completed
            # artifacts unclaimed until their disk snapshots can be checked.
            for result in state.results.values():
                self._require_current_script_source(result)
            published = self._script_change_collector.publish_ready_batch(
                state.expected_paths,
                state.transaction_id,
                lambda ready: self._publish_script_transaction(state, ready),
                rollback=self._rollback_script_publication,
            )
        except PermissionError as exc:
            if self._defer_locked_script(state, exc):
                return False
            return self._discard_failed_script_transaction(state)
        except _ScriptSourceChanged as exc:
            if state.initial_scan:
                self._restart_initial_scan_transaction(state)
                return False
            state.error = exc
            state.failed = True
            return self._discard_failed_script_transaction(state)
        except Exception as exc:
            state.error = exc
            state.failed = True
            Debug.log_error(
                f"Script transaction publication raised "
                f"(transaction={state.transaction_id}): {exc}"
            )
            self._discard_failed_script_transaction(state)
            return False
        if published is False:
            if state.initial_scan and state.capture_incomplete:
                self._restart_initial_scan_transaction(state)
                return False
            state.failed = True
            self._discard_failed_script_transaction(state)
            return False
        if isinstance(published, _ScriptPublicationRollback):
            # publish_ready_batch has durably advanced LKG at this point.  It
            # is now safe to close the native CDS rollback window.  Store the
            # token first: finalization may be retried, but publication may
            # never be replayed after this edge.
            state.durable_token = published
            state.durable_ordered = self._ordered_script_results(
                state,
                published.graph_transaction,
            )
            return self._complete_durable_script_publication(state)
        self._remove_script_transaction(state)
        return True

    def _finalize_script_move(self, state: _ScriptPublicationTransaction) -> None:
        """Retire old script identities only after the collector commit edge."""
        from infernux.components.script_loader import (
            clear_deleted_script_errors,
            retire_script_module,
        )

        if not state.expected_paths:
            return
        new_path = state.expected_paths[0]
        manager = ResourcesManager.instance()
        callbacks = []
        for old_path in state.retire_paths:
            self._play_script_sources.pop(path_key(old_path), None)
            self._startup_warmup_paths.pop(path_key(old_path), None)
            clear_deleted_script_errors(old_path)
            Debug.clear_source_entries(old_path)
            retire_script_module(old_path)
            if manager is not None:
                callbacks.extend(
                    manager._script_reload_callbacks.pop(path_key(old_path), [])
                )
        if manager is not None and callbacks:
            manager._script_reload_callbacks.setdefault(path_key(new_path), []).extend(
                callback
                for callback in callbacks
                if callback not in manager._script_reload_callbacks.get(path_key(new_path), [])
            )

    def _drain_script_results(self) -> int:
        """Consume frontend output and publish complete dependency closures."""
        completed = self._script_change_collector.drain_completed()
        initial_scan_count = 0
        for result in completed:
            if result.change.transaction_id in self._retired_script_transactions:
                current = self._script_change_collector.current_result(result.path)
                if (current is not None and current.generation == result.generation
                        and current.change.transaction_id == result.change.transaction_id):
                    self._script_change_collector.abort_transaction(
                        (result.path,), transaction_id=result.change.transaction_id,
                    )
                continue
            if result.change.change_kind == "initial_scan":
                initial_scan_count += 1
            state = self._transaction_for_result(result)
            state.results[result.change.identity_key] = result
            if not result.succeeded:
                self._record_frontend_failure(result)
                state.failed = True
                continue
            # An initial scan owns the dependency graph baseline.  Results
            # arriving from the watcher during that window are retained but
            # cannot calculate a closure against the empty graph.
            if self._initial_scan_transaction_id is None:
                self._seed_script_dependency_closure(state, result)

        # A normal revision can supersede one member of the large startup
        # barrier before that member's old frontend result is drained.  Retire
        # and rebuild the barrier as one owner-thread operation, using the
        # current bytes for every still-existing original member.  This is
        # deliberately checked once per drain round so a burst of edits causes
        # one restart rather than a restart storm.
        initial_state = None
        if self._initial_scan_transaction_id is not None:
            initial_state = self._script_transactions.get(
                self._initial_scan_transaction_id
            )
        if (
            initial_state is not None
            and self._initial_scan_superseded(initial_state)
        ):
            self._restart_initial_scan_transaction(initial_state)

        # Finish the initial transaction first.  Once its graph/LKG barrier is
        # gone, seed any ordinary transactions that arrived concurrently.
        for state in tuple(self._script_transactions.values()):
            if state.initial_scan:
                self._try_publish_script_transaction(state)
        if self._initial_scan_transaction_id is None:
            for state in tuple(self._script_transactions.values()):
                if state.initial_scan or state.failed or state.closure_seeded:
                    continue
                roots = tuple(
                    result
                    for result in state.results.values()
                    if result.succeeded
                    and result.change.change_kind != "dependency"
                    and result.change.origin != "dependency"
                )
                if roots:
                    self._seed_script_dependency_closure(state, roots[0])
        # Ordinary transactions may accumulate while the startup barrier is
        # active, but they cannot publish against a partially built baseline.
        # They are revisited on the owner safe point after the barrier clears.
        if self._initial_scan_transaction_id is None:
            for state in tuple(self._script_transactions.values()):
                if not state.initial_scan:
                    self._try_publish_script_transaction(state)
        return initial_scan_count

    @staticmethod
    def _is_source_watcher_echo(event: AssetFsEvent) -> bool:
        from infernux.core.assets import AssetManager

        if AssetManager.is_watcher_echo_suppressed(event.kind.value, event.path, event.destination):
            return True
        # A create notification at an already registered path is normalized
        # to MODIFIED. The same explicit creation may still own this echo.
        return event.kind is AssetFsEventKind.MODIFIED and AssetManager.is_watcher_echo_suppressed(
            AssetFsEventKind.CREATED.value, event.path, event.destination,
        )

    def _dispatch_event(self, event: AssetFsEvent) -> bool:
        from infernux.core.assets import AssetManager
        if (event.kind is AssetFsEventKind.MODIFIED and event.project_write is not None
                and self._asset_database.get_guid_from_path(event.path) != event.guid_hint):
            return False
        if event.kind is AssetFsEventKind.META_DELETED:
            # META_DELETED is advisory: watchdog may deliver it after the
            # owning asset was renamed/deleted or after an atomic sidecar
            # replace has already completed. Never rebuild a missing sidecar
            # for a vanished owner or during our own atomic write gap.
            if not os.path.isfile(event.path):
                return False
            if (not os.path.isfile(event.path + ".meta")
                    and AssetManager.is_meta_watcher_suppressed(event.path)):
                return False
        elif (event.kind is not AssetFsEventKind.META_MODIFIED
              and (event.kind is not AssetFsEventKind.MODIFIED or event.project_write is None)
              and self._is_source_watcher_echo(event)):
            return False
        if self._reload is not None and event.kind not in (
            AssetFsEventKind.META_DELETED, AssetFsEventKind.META_MODIFIED,
        ):
            native_paths = tuple(
                path for path in (event.path, event.destination)
                if path and path.casefold().endswith(_NATIVE_SOURCE_SUFFIXES)
            )
            if native_paths:
                self._reload.retire_native_sources(native_paths)
        from infernux.engine.interaction import ActionOrigin, action_origin_scope

        with action_origin_scope(ActionOrigin.EXTERNAL):
            if event.kind in (AssetFsEventKind.CREATED, AssetFsEventKind.MODIFIED):
                return self._begin_watcher_import(event)
            elif event.kind is AssetFsEventKind.DELETED:
                if os.path.isfile(event.path):
                    return self._begin_watcher_import(event)
                self._commit_deleted(event.path, guid_hint=event.guid_hint)
            elif event.kind is AssetFsEventKind.MOVED:
                self._commit_moved(event.path, event.destination)
            elif event.kind is AssetFsEventKind.META_DELETED:
                if os.path.isfile(event.path + ".meta"):
                    # Notifications can arrive out of order after replacement.
                    # Inspect the surviving candidate instead of losing a real
                    # meta edit when its stale delete was delivered last.
                    return self._begin_watcher_metadata_import(event)
                else:
                    self._process_meta_missing_rebuild(event.path)
            elif event.kind is AssetFsEventKind.META_MODIFIED:
                return self._begin_watcher_metadata_import(event)
            else:
                raise RuntimeError(f"Unhandled asset event kind: {event.kind}")
        return False

    def _begin_watcher_import(self, event: AssetFsEvent, *, metadata_only: bool = False) -> bool:
        from infernux.core.asset_types import SHADER_DEPENDENCY_EXTENSIONS, SHADER_EXTENSIONS
        from infernux.core.assets import AssetManager
        from infernux.engine.interaction import ActionOrigin, action_origin_scope

        path = event.path
        if not self._source_ready_for_import(path):
            return False
        prepare_first_shader = source_extension(path) in SHADER_EXTENSIONS | SHADER_DEPENDENCY_EXTENSIONS
        database = self._asset_database
        documents = None
        asset_guid = ""
        runtime = {}
        created = False
        successor = False
        move_source = ""
        rejected = None
        origin = ActionOrigin.EXTERNAL
        committed_write = False

        def ready(result, before_write):
            nonlocal documents, asset_guid, runtime, created, successor, move_source, rejected, origin
            nonlocal committed_write
            try:
                successor = self._watcher_has_successor(event)
                if successor:
                    return False
                if before_write and event.project_write is not None and result.guid == event.guid_hint:
                    committed_write = AssetManager._capture_file_fingerprint(path) == event.project_write.fingerprint
                    if committed_write:
                        origin = ActionOrigin(event.project_write.origin)
                with action_origin_scope(origin):
                    if not metadata_only and event.project_write is None and self._is_source_watcher_echo(event):
                        return False
                    created = event.kind is AssetFsEventKind.CREATED and result.operation == "import"
                    if created and result._authored_metadata_guid:
                        old_path = database.get_path_from_guid(result._authored_metadata_guid)
                        if old_path and path_key(old_path) != path_key(path) and not os.path.isfile(old_path):
                            move_source = old_path
                            return False
                    if not before_write:
                        return True
                    if not created:
                        preflight = self._preflight_modified(
                            path, metadata_only=metadata_only,
                            metadata_file_state=result._observed_metadata if metadata_only else None,
                            committed_write=committed_write,
                        )
                        if preflight is None:
                            return False
                        documents, asset_guid = preflight
                    if result.operation == "reimport":
                        runtime = AssetManager._reimport_shader_runtime(path, database.get_meta_by_guid(result.guid))
                    elif prepare_first_shader:
                        runtime = AssetManager._reimport_shader_runtime(path, None)
                    AssetManager._suppress_meta_watcher(path)
                    return True
            except Exception as exc:
                rejected = exc
                return False

        def finished(outcome, result, old_version, old_scale, *, shader_error=None):
            if self._active_watcher_import is event:
                self._active_watcher_import = None
            deferred = False
            with action_origin_scope(origin):
                try:
                    if rejected is not None:
                        raise rejected
                    if isinstance(shader_error, Exception):
                        raise shader_error
                    if outcome == "retry_source":
                        self._reschedule_asset_event(event, retry=True, authored_guid=result._authored_metadata_guid)
                        return
                    has_successor = successor or (
                        outcome in {"superseded", "busy"} and self._watcher_has_successor(event)
                    )
                    if has_successor or outcome in {"superseded", "busy"}:
                        if documents is not None:
                            documents._cancel_external_resource_change_preflight(path, guid=asset_guid)
                        # The queued source import reads the sidecar too. A
                        # deferred older sidecar event would block that source.
                        relocated = (event.project_write is not None
                                     and database.get_guid_from_path(path) != event.guid_hint)
                        if not relocated and not (has_successor and metadata_only):
                            self._reschedule_asset_event(event, retry=False, authored_guid=result._authored_metadata_guid)
                        return
                    if outcome == "skipped":
                        if move_source:
                            guid = result._authored_metadata_guid
                            move = None
                            if not os.path.isfile(move_source) and os.path.isfile(path):
                                move = self._coordinator.resolve_created_move(event, guid, move_source)
                            if move is not None and self._coordinator.begin_dispatch(move):
                                try:
                                    self._dispatch_event(move)
                                except Exception as exc:
                                    self._handle_asset_event_failure(move, exc)
                                finally:
                                    self._coordinator.complete(move)
                            elif not self._reschedule_asset_event(event, retry=True, authored_guid=guid):
                                Debug.log_error(f"Asset move event did not arrive for '{move_source}' -> '{path}'")
                        return
                    if not result.database_committed:
                        AssetManager._meta_write_suppression.pop(AssetManager._normalize_asset_path(path), None)
                    if result:
                        if shader_error is None and runtime.get("has_shader_runtime"):
                            native = runtime["native"]
                            ticket = native._begin_shader_author_reload(path)

                            def resume(outcome, error):
                                finished(outcome, result, old_version, old_scale, shader_error=error)

                            self._watcher_shader_reloads[event] = (native, ticket, resume)
                            deferred = True
                            return
                        if result.operation == "reimport":
                            if shader_error is not None:
                                runtime["shader_reload_error"] = shader_error
                            result = AssetManager._publish_reimport_result(
                                path, result, database=database, suppress_watcher_echo=False,
                                model_baseline=(old_version, old_scale),
                                capture_file_state=bool(documents.documents_for_resource(path, guid=asset_guid)),
                                **runtime,
                            )
                        else:
                            result = AssetManager._publish_import_result(
                                path, result, database=database, suppress_watcher_echo=False,
                                shader_reload=(runtime["native"], shader_error) if shader_error is not None else None,
                            )
                    if not result:
                        if AssetManager._publish_shader_import_failure(path, result):
                            raise _AssetImportRejected(result.error, compiled=True)
                        _reject_failed_asset_import(path, result)
                        raise _AssetImportNotReady(f"{result.operation} failed: {path}: {result.error}")
                    if created:
                        self._publish_created(path, result)
                    else:
                        self._publish_modified(path, result, documents, asset_guid, metadata_only=metadata_only)
                except Exception as exc:
                    if documents is not None:
                        documents.fail_external_resource_change(path, guid=asset_guid, message=str(exc))
                    self._handle_asset_event_failure(event, exc)
                finally:
                    if not deferred:
                        self._coordinator.complete(event)
                        self._wake_editor()

        try:
            started = database._begin_watcher_import(
                path, ready, finished, metadata_only=metadata_only,
                retry_source_failure=self._coordinator.can_retry(event),
            )
        except RuntimeError as exc:
            raise _AssetImportNotReady(str(exc)) from exc
        if not started:
            self._reschedule_asset_event(event, retry=False)
            return False
        self._active_watcher_import = event
        return True

    def _source_ready_for_import(self, path: str) -> bool:
        try:
            mode = os.stat(path).st_mode
        except FileNotFoundError:
            # An atomic save can leave a late create/modify notification for
            # its vanished staging file. Only a registered path still owns work.
            if not self._asset_database.get_guid_from_path(path):
                return False
        except OSError as exc:
            raise _AssetImportNotReady(f"asset file is not ready: {path}: {exc}") from exc
        else:
            if stat.S_ISREG(mode):
                return True
            from infernux.core.assets import AssetManager

            AssetManager._report_import_failure(
                path, f"Asset is not a regular file: {path}", database=self._asset_database,
            )
            return False
        raise _AssetImportNotReady(f"asset file is not ready: {path}")

    def _publish_created(self, path, result) -> None:
        if is_host_python_source(path):
            if self._is_managed_script_source(path) or is_project_component_script(path, self._dependency_graph.project_root):
                self._check_script(path, catalog_event="created")
            elif package_script_role(path, self._dependency_graph.project_root) == "editor":
                manager = ResourcesManager.instance()
                if manager is not None:
                    manager.notify_script_catalog_changed(path, "created")
        elif self._is_editor_translation_change(path) or path.lower().endswith(".theme.json"):
            manager = ResourcesManager.instance()
            if manager is not None:
                manager.notify_script_catalog_changed(path, "created")
        elif is_gpu_source(path):
            self._notify_shader_reloaded(path)
        elif path.lower().endswith(".prefab"):
            # A restored GUID is a new catalog entry, but existing instances
            # and variants still depend on it across all resident scenes.
            from infernux.engine.scene_manager import SceneFileManager

            files = SceneFileManager.instance()
            if files is not None:
                files.sync_prefab_dependents(str(result.guid))
        self._rejected_compiled_assets.discard(path_key(path))

    def _begin_watcher_metadata_import(self, event: AssetFsEvent) -> bool:
        # A sidecar can outlive a deleted/moved source, or arrive before the
        # source's create event. The source transaction owns registration.
        path = event.path
        if not os.path.isfile(path) or not os.path.isfile(path + ".meta"):
            return False
        if not self._asset_database.get_guid_from_path(path):
            return False
        return self._begin_watcher_import(event, metadata_only=True)

    def _preflight_modified(self, path: str, *, metadata_only: bool = False, metadata_file_state=None,
                            committed_write: bool = False):
        from infernux.core.assets import AssetManager
        from infernux.engine.interaction import DocumentRegistry

        documents = DocumentRegistry.instance()
        asset_guid = str(self._asset_database.get_guid_from_path(path) or "").strip()
        # A self-write watcher event may arrive before AssetManager has polled
        # its ticket. Acknowledge an exact committed fingerprint and defer an
        # incomplete write; neither path is an external edit.
        local_write_state = "" if metadata_only else AssetManager.local_write_event_state(path)
        if local_write_state == "ack" and not committed_write and path_key(path) not in self._rejected_compiled_assets:
            return
        if local_write_state == "pending":
            raise _AssetLocalWritePending(
                f"local document write is still pending: {path}"
            )
        accepted = documents.preflight_external_resource_change(
            path, guid=asset_guid, metadata_only=metadata_only,
            baseline_only=local_write_state == "ack" and not committed_write,
            metadata_file_state=metadata_file_state,
        )
        if accepted is None:
            raise _AssetImportNotReady(
                f"durable resource identity is not ready: {path}"
            )
        if accepted or committed_write:
            return documents, asset_guid

    def _commit_modified(self, path: str, *, metadata_only: bool = False) -> None:
        from infernux.core.assets import AssetManager

        if not self._source_ready_for_import(path):
            return
        preflight = self._preflight_modified(path, metadata_only=metadata_only)
        if preflight is None:
            return
        documents, asset_guid = preflight
        was_registered = self._asset_database.contains_path(path)
        try:
            if was_registered:
                result = AssetManager.reimport_asset(
                    path,
                    database=self._asset_database,
                    suppress_watcher_echo=False,
                )
                if not result:
                    _reject_failed_asset_import(path, result)
                    detail = str(
                        getattr(result, "error", "") or "unknown reimport error"
                    )
                    if metadata_only:
                        raise RuntimeError(f"metadata reimport rejected: {path}: {detail}")
                    raise _AssetImportNotReady(
                        f"reimport failed: {path}: {detail}"
                    )
            else:
                result = AssetManager.import_asset(
                    path,
                    database=self._asset_database,
                    suppress_watcher_echo=False,
                )
                if not result:
                    _reject_failed_asset_import(path, result)
                    detail = str(
                        getattr(result, "error", "") or "unknown import error"
                    )
                    raise _AssetImportNotReady(
                        f"import failed: {path}: {detail}"
                    )
        except Exception as exc:
            documents.fail_external_resource_change(
                path,
                guid=asset_guid,
                message=str(exc),
            )
            raise
        self._publish_modified(path, result, documents, asset_guid, metadata_only=metadata_only)

    def _publish_modified(self, path, result, documents, asset_guid, *, metadata_only=False) -> None:
        # AssetMutationService normally consumes the approved preflight.
        published_guid = str(getattr(result, "guid", "") or asset_guid).strip()
        if documents.has_pending_external_change_preflight(path, guid=published_guid):
            documents.publish_external_resource_change(path, guid=published_guid)
        script_change = is_host_python_source(path)
        if script_change:
            if self._is_managed_script_source(path):
                if not metadata_only:
                    self._check_script(path, catalog_event="modified")
            elif is_project_component_script(path, self._dependency_graph.project_root):
                self._check_script(path, catalog_event="modified")
            elif (
                not metadata_only
                and package_script_role(path, self._dependency_graph.project_root) == "editor"
            ):
                # Import-sidecar publication does not replace editor Python
                # source. Package preload identities come from the installed
                # file ledger; restarting their services here can cancel the
                # very build that refreshed the asset catalog.
                manager = ResourcesManager.instance()
                if manager is not None:
                    manager.notify_script_catalog_changed(path, "modified")
        elif self._is_editor_translation_change(path) or path.lower().endswith(".theme.json"):
            manager = ResourcesManager.instance()
            if manager is not None:
                manager.notify_script_catalog_changed(path, "modified")
        elif is_gpu_source(path):
            self._notify_shader_reloaded(path)
        elif path.lower().endswith(".prefab"):
            from infernux.engine.scene_manager import SceneFileManager

            files = SceneFileManager.instance()
            if files is not None:
                files.sync_prefab_dependents(str(result.guid))
        self._rejected_compiled_assets.discard(path_key(path))

    def _commit_deleted(self, path: str, *, guid_hint: str = "") -> None:
        from infernux.core.assets import AssetManager
        # A replace-in-place write may surface as a delete followed by a move
        # or create. Watcher delivery can be reordered, so never let a stale
        # delete event remove a newly published asset from disk/database.
        if os.path.isfile(path):
            self._commit_modified(path)
            return
        from infernux.engine.interaction import DocumentRegistry

        documents = DocumentRegistry.instance()
        asset_guid = str(
            guid_hint or self._asset_database.get_guid_from_path(path) or ""
        ).strip()
        accepted = documents.preflight_external_resource_change(
            path, guid=asset_guid, deleted=True,
        )
        if accepted is None:
            raise _AssetImportNotReady(
                f"durable resource identity is not ready: {path}"
            )
        if not accepted:
            return
        if not AssetManager.delete_asset(
            path,
            database=self._asset_database,
            suppress_watcher_echo=False,
            guid_hint=guid_hint,
        ):
            raise RuntimeError(f"asset deletion failed: {path}")
        self._rejected_compiled_assets.discard(path_key(path))
        if is_host_python_source(path):
            self._retire_script_path(path)
        elif self._is_editor_translation_change(path):
            manager = ResourcesManager.instance()
            if manager is not None:
                manager.notify_script_catalog_changed(path, "deleted")

    def _commit_moved(self, old_path: str, new_path: str) -> None:
        if not os.path.isfile(new_path):
            raise _AssetImportNotReady(f"moved file is not ready: {new_path}")
        source_guid = self._asset_database.get_guid_from_path(old_path)
        destination_guid = self._asset_database.get_guid_from_path(new_path)
        if destination_guid and destination_guid != source_guid:
            # The filesystem already replaced an existing destination. A
            # staging file may have lived long enough to be imported, but its
            # identity must never replace the target's GUID or import type.
            self._commit_modified(new_path)
            if source_guid:
                self._commit_deleted(old_path, guid_hint=source_guid)
            return
        from infernux.core.assets import AssetManager
        shader_move = AssetManager._can_prepare_shader_move(old_path, new_path)
        result = AssetManager._move_asset(
            old_path,
            new_path,
            database=self._asset_database,
            suppress_watcher_echo=False,
            origin="external",
            shader_handler=self if shader_move else None,
        )
        if not result and not result.database_committed:
            raise RuntimeError(f"asset move failed: {old_path} -> {new_path}: {result.error}")
        if path_key(old_path) in self._rejected_compiled_assets:
            self._rejected_compiled_assets.remove(path_key(old_path))
            self._rejected_compiled_assets.add(path_key(new_path))
        reload_destination = self._is_gameplay_script_source(new_path)
        if not reload_destination:
            # The source has already left the script domain. Even a rejected
            # import of its new asset type must not keep the old code alive.
            self._publish_script_path_move(old_path, new_path, origin="watchdog")
        if old_path.lower().endswith(".theme.json"):
            # The old source has already moved. Retire/resolve its contribution
            # even if the destination importer cannot publish the new type.
            manager = ResourcesManager.instance()
            if manager is not None:
                manager.notify_script_catalog_changed(old_path, "deleted")
        if not result:
            _reject_failed_asset_import(new_path, result)
            raise RuntimeError(f"moved asset runtime publication failed: {new_path}: {result.error}")
        if source_extension(old_path) != source_extension(new_path):
            # A real move preserves GUID identity, but changing the extension
            # changes the authoritative importer and resource metadata type.
            result = AssetManager.reimport_asset(
                new_path,
                database=self._asset_database,
                suppress_watcher_echo=False,
            )
            if not result:
                _reject_failed_asset_import(new_path, result)
                raise _AssetImportNotReady(f"renamed asset reimport failed: {new_path}")
            self._rejected_compiled_assets.discard(path_key(new_path))
        if reload_destination:
            self._publish_script_path_move(old_path, new_path, origin="watchdog")
        if self._is_editor_translation_change(
            old_path
        ) or self._is_editor_translation_change(new_path):
            manager = ResourcesManager.instance()
            if manager is not None:
                manager.notify_script_catalog_changed(old_path, "deleted")
                manager.notify_script_catalog_changed(new_path, "moved")
        elif new_path.lower().endswith(".theme.json"):
            manager = ResourcesManager.instance()
            if manager is not None:
                manager.notify_script_catalog_changed(new_path, "moved")
        elif is_gpu_source(new_path) and not shader_move:
            self._notify_shader_reloaded(new_path)
            self._rejected_compiled_assets.discard(path_key(new_path))

    def _retire_script_path(self, path: str) -> None:
        """Retire a committed deletion or move out of the gameplay domain."""
        from infernux.components.registry import unregister_component_script
        from infernux.components.script_loader import clear_deleted_script_errors, retire_script_module

        if self._is_managed_script_source(path):
            self._reload.request((), removed=(path,))
            self._reload.compile_pending()
            self._reload.drain()
        else:
            unregister_component_script(path)
            retire_script_module(path)
        clear_deleted_script_errors(path)
        self._play_script_sources.pop(path_key(path), None)
        self._startup_warmup_paths.pop(path_key(path), None)
        Debug.clear_source_entries(path)
        if self._dependency_graph is not None and self._dependency_graph.module_for_path(path) is not None:
            mutation = self._dependency_graph.remove(path)
            self._last_dependency_affected = tuple(mutation.affected)
        manager = ResourcesManager.instance()
        if manager is not None:
            manager.notify_script_catalog_changed(path, "deleted")

    def _publish_script_path_move(self, old_path: str, new_path: str, *, origin: str) -> None:
        """Apply one script-domain transition after the asset move commits."""
        old_script = is_host_python_source(old_path)
        new_script = is_host_python_source(new_path)
        if new_script and (self._is_managed_script_source(old_path) or self._is_managed_script_source(new_path)):
            if old_script:
                self._retire_script_path(old_path)
            self._check_script(new_path, origin=origin, catalog_event="moved")
            return
        if self._is_gameplay_script_source(new_path):
            self._submit_moved_script(old_path, new_path, origin=origin)
            return
        if old_script:
            self._retire_script_path(old_path)
        if new_script:
            manager = ResourcesManager.instance()
            if manager is not None:
                manager.notify_script_catalog_changed(new_path, "moved")

    def _is_gameplay_script_source(self, path: str) -> bool:
        return (
            is_host_python_source(path)
            and self._dependency_graph is not None
            and is_project_component_script(path, self._dependency_graph.project_root)
        )

    def _process_meta_missing_rebuild(self, owner_path: str):
        """Handle a deleted .meta sidecar (watchdog-driven, main thread).

        Deleting a .meta while the engine runs should immediately:
          1. Reimport (or import) through the canonical AssetDatabase transaction,
             which regenerates the sidecar while preserving the in-memory GUID.
          2. Reload the live resource + GPU caches so the change takes effect now.
        """
        if not owner_path or not os.path.isfile(owner_path):
            return
        if os.path.isfile(owner_path + ".meta"):
            return

        from infernux.core.assets import AssetManager
        if AssetManager.is_meta_watcher_suppressed(owner_path):
            return

        if self._asset_database.contains_path(owner_path):
            result = AssetManager.reimport_asset(
                owner_path,
                database=self._asset_database,
                suppress_watcher_echo=False,
            )
        else:
            result = AssetManager.import_asset(
                owner_path,
                database=self._asset_database,
                suppress_watcher_echo=False,
            )
        if not result:
            # DocumentStore may have already republished the sidecar even when
            # a subsequent runtime reload failed; treat that as recovered.
            if os.path.isfile(owner_path + ".meta"):
                AssetManager.invalidate_project_panel_cache()
                return
            detail = getattr(result, "error", "") or "asset mutation failed"
            raise _AssetImportNotReady(
                f"failed to rebuild missing metadata: {owner_path}: {detail}"
            )
        AssetManager.invalidate_project_panel_cache()

    def _check_script(
        self,
        file_path: str,
        *,
        catalog_event: str | None = "modified",
        origin: str = "watchdog",
        change_kind: str | None = None,
        transaction_id: str | None = None,
        force: bool | None = None,
        source: bytes | None = None,
    ):
        """Capture exact bytes and submit one immutable frontend revision."""
        if not is_host_python_source(file_path):
            return None
        if transaction_id is None and self._is_managed_script_source(file_path):
            snapshots = {resolved_path(file_path): source} if source is not None else None
            try:
                self._reload.ensure_ready((file_path,), snapshots=snapshots)
            except RuntimeError as exc:
                Debug.log_error(str(exc), source_file=file_path)
            return None
        if source is None:
            try:
                snapshots, missing = {}, {}
                # Watcher revisions always capture bytes. The cached receipt is
                # reused only by the saved-Play boundary's independent stat scan.
                self._read_play_script_source(file_path, snapshots, missing, refresh=True)
                if missing:
                    raise FileNotFoundError(file_path)
                source = next(iter(snapshots.values()))[1]
            except FileNotFoundError:
                state = self._script_transactions.get(transaction_id)
                if state is not None and state.initial_scan:
                    state.capture_incomplete = True
                return None
        if change_kind is None:
            change_kind = catalog_event if catalog_event in {
                "created",
                "modified",
                "deleted",
                "moved",
                "renamed",
            } else "modified"
        change = self._script_change_collector.submit(
            file_path,
            source,
            origin=origin,
            transaction_id=transaction_id,
            catalog_event=catalog_event,
            change_kind=change_kind,
            force=force,
        )
        if change is not None and callable(self._frontend_wake):
            self._frontend_wake()
        if change is not None and transaction_id is not None:
            state = self._script_transactions.get(transaction_id)
            if state is not None:
                state.expected_generations[path_key(file_path)] = change.generation
        return change

    def _submit_moved_script(
        self,
        old_path: str,
        new_path: str,
        *,
        origin: str = "watchdog",
    ):
        """Queue a moved script as one candidate transaction.

        The durable move has already succeeded when this method is called.
        The old path is metadata only until the new candidate, dependency
        graph, live reload, registry, and collector journal commit together.
        """
        transaction_id = self.begin_script_transaction(
            (new_path,),
            retire_paths=(old_path,),
        )
        change = self._check_script(
            new_path,
            origin=origin,
            catalog_event="moved",
            change_kind="moved",
            transaction_id=transaction_id,
            force=True,
        )
        if change is None:
            state = self._script_transactions.get(transaction_id)
            if state is not None:
                self._remove_script_transaction(state)
        return change

    def _publish_valid_script(
        self,
        file_path: str,
        *,
        source: bytes,
        code: types.CodeType | None = None,
        catalog_event: str | None,
        _defer_post_commit: bool = False,
    ) -> bool:
        """Apply the existing registry/reload behavior for one LKG candidate."""
        from infernux.components.script_loader import _clear_script_error
        from infernux.components.registry import register_component_script

        from infernux.engine.play_mode import PlayModeManager
        play_mode = PlayModeManager.instance()
        if play_mode:
            outcome = play_mode.reload_components_from_script_result(
                file_path,
                source=source,
                code=code,
            )
            if not outcome.success:
                detail = outcome.error or "live component reload was rejected"
                raise RuntimeError(
                    f"Script reload did not publish for {os.path.basename(file_path)}: {detail}"
                )

        # Publish catalog/error state only after every live target accepted the
        # candidate. A rejected body must leave the previous registry and
        # diagnostic state intact alongside the previous runtime revision.
        register_component_script(file_path, source=source)
        if _defer_post_commit:
            return True
        _clear_script_error(file_path)
        rm = ResourcesManager.instance()
        if rm is not None:
            from infernux.engine.startup_warmup import invalidate_source, run_script_warmup
            invalidate_source(file_path, project_path=rm._project_path)
            if catalog_event is not None:
                rm.notify_script_catalog_changed(file_path, catalog_event)
        abs_path = path_key(file_path)
        if rm is not None:
            for cb in list(rm._script_reload_callbacks.get(abs_path, [])):
                cb(file_path)
            run_script_warmup(
                file_path,
                project_path=rm._project_path,
                scope="script-save",
            )
        return True

    def _notify_shader_reloaded(self, file_path: str):
        """Invalidate editor shader caches after the canonical reimport succeeds."""
        # Invalidate shader caches in UI
        for callback in self._shader_cache_invalidation_callbacks:
            callback()
    
    def register_shader_cache_callback(self, callback):
        """Register a callback to be called when shader cache should be invalidated."""
        if callback not in self._shader_cache_invalidation_callbacks:
            self._shader_cache_invalidation_callbacks.append(callback)

    def cleanup(self) -> None:
        """Release collector and event queues after the owner has drained them."""
        self._frontend_worker_running = False
        with self._disk_graph_jobs_lock:
            while self._disk_graph_jobs:
                self._disk_graph_jobs.popleft()[0].cancel()
        self._disk_graph_candidate = None
        self._disk_script_catalog = None
        for _, ticket, _ in self._watcher_shader_reloads.values():
            ticket.cancel()
        self._watcher_shader_reloads.clear()
        for publication in self._registered_shader_imports.values():
            publication[2].cancel()
        self._registered_shader_imports.clear()
        self._script_change_collector.shutdown()
        self._coordinator.clear()
        self._stale_script_revisions.clear()
        self._script_transactions.clear()
        self._retired_script_transactions.clear()
        self._initial_scan_transaction_id = None

class ResourcesManager:
    _instance: 'ResourcesManager | None' = None

    @classmethod
    def instance(cls) -> 'ResourcesManager | None':
        """Return the active ResourcesManager singleton, or None."""
        return cls._instance

    def __init__(self, project_path: str, engine: Infernux):
        ResourcesManager._instance = self
        self._engine = engine
        self._project_path = resolved_path(project_path)
        self._script_roots = get_project_script_roots(self._project_path)
        # Assets and Packages are equally authoritative Editor source roots.
        # Create both before the watcher is scheduled: projects created before
        # the package system existed may have no Packages directory, and a
        # watcher cannot observe a tree that did not exist at startup.
        for script_root in self._script_roots:
            os.makedirs(script_root, exist_ok=True)
        self._assets_path = self._script_roots[0]
        self._observer = None
        self._observer_lock = threading.Lock()
        self._thread = None
        self._stop_event = threading.Event()
        self._frontend_wake_event = threading.Event()
        self._event_handler = None
        self._engine_source_scopes = None
        self._frontend_worker_running = False
        self._script_reload_callbacks = {}  # file_path -> [callbacks]
        self._script_catalog_callbacks = []  # [callback(file_path, event_type)]
        self._script_catalog_publications = {}
        self._catalog_refresh_result = None
        self._project_asset_creations = []
        self._player_catalog = None
        self._initial_scan_lock = threading.Lock()
        self._initial_scan_artifact = None
        self._startup_prepared = False
        self._skip_initial_scan = False

    @property
    def project_path(self) -> str:
        """Return the authoritative root owned by this resource session."""
        return self._project_path

    def _shutdown_observer(self, *, join_timeout: float = 5.0) -> bool:
        """Stop and join the currently published watchdog observer."""
        with self._observer_lock:
            observer = self._observer
            self._observer = None
        if observer is None:
            return True

        coordinator = getattr(self, "_reload", None)
        if coordinator is not None:
            try:
                coordinator.close()
            except Exception as exc:
                from infernux.debug import Debug

                Debug.log_exception(exc)
            self._reload = None

        observer.stop()
        observer.unschedule_all()
        observer.join(timeout=join_timeout)

        if observer.is_alive():
            Debug.log_warning("ResourcesManager observer did not stop cleanly before timeout")
            with self._observer_lock:
                if self._observer is None:
                    self._observer = observer
            return False
        return True

    def start(self, *, skip_initial_scan: bool = False):
        """
        Start to scan the project directory for resources in a sub-thread.
        """
        if self._thread and self._thread.is_alive():
            Debug.log_warning("ResourcesManager is already running")
            return
        self._skip_initial_scan = bool(skip_initial_scan or self._startup_prepared)
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._scan_resources,
            daemon=False,
            name="InfernuxResourceWatcher",
        )
        self._thread.start()

    def watch_engine_sources(self):
        """Adopt the declared built-in views into the shared source coordinator."""
        from infernux.engine.reload.engine_scopes import EngineSourceScopes

        self._engine_source_scopes = EngineSourceScopes(self)
        # The project watcher may already be running when the editor adopts its
        # built-in views; attach the new roots to that live observer.
        with self._observer_lock:
            observer = self._observer
        if observer is not None:
            for root in self._engine_source_scopes.watch_directories:
                try:
                    observer.schedule(self._engine_source_scopes, root, recursive=False)
                except Exception as exc:
                    from infernux.debug import Debug

                    Debug.log_warning(f"Engine source watch failed for {root}: {exc}")

    def engine_source_restart_required(self) -> tuple[str, ...]:
        """Core/native engine sources that changed and need a process restart."""
        if self._engine_source_scopes is None or self._event_handler is None:
            return ()
        coordinator = self._event_handler.reload
        return tuple(
            path for path in self._engine_source_scopes.restart_paths
            if (state := coordinator.states.get(path)) is not None and state.status == "restart_required"
        )

    def _ensure_event_handler(self):
        if self._event_handler is None:
            self._event_handler = ResourceChangeHandler(
                self._engine,
                project_path=self._project_path,
                frontend_wake=self._frontend_wake_event.set,
            )
        return self._event_handler

    def _shader_import_handler(self, database):
        handler = self._event_handler
        return handler if handler is not None and handler._asset_database is database else None

    def _startup_work_pending(self) -> bool:
        handler = self._event_handler
        if handler is None:
            return False
        if getattr(handler, "_initial_scan_transaction_id", None):
            return True
        if handler.pending_count:
            return True
        collector = getattr(handler, "_script_change_collector", None)
        if collector is not None and (
            collector.pending_count or collector.completed_count
        ):
            return True
        return False

    def _wait_for_startup_idle(self) -> None:
        deadline = time.monotonic() + 180.0
        idle_rounds = 0
        database = self._engine.get_asset_database()
        while time.monotonic() < deadline:
            # The watcher owns syntax/AST work during startup.  The owner
            # thread only publishes completed revisions, preserving the same
            # transaction boundary as ordinary hot reload without compiling
            # every project script on the UI thread.
            processed = self.process_pending_reloads(force=False)
            # The scene frame driver does not run before the editor opens.
            # Finish the catalog transaction so it can hand off to shader preparation.
            if getattr(database, "_watcher_import_pending", False):
                database._complete_pending_watcher_import()
            if not self._startup_work_pending() and processed == 0:
                idle_rounds += 1
                if idle_rounds >= 2:
                    return
            else:
                idle_rounds = 0
            pump_events = getattr(self._engine, "pump_events", None)
            if callable(pump_events):
                pump_events()
            time.sleep(0)
        raise RuntimeError(
            "startup resource refresh did not finish before the engine window opened"
        )

    def prepare_startup(self, on_progress=None) -> None:
        """Finish the startup script refresh before the engine window is shown.

        ``start()`` used to run this scan after ``Engine.show()``. The owner
        thread then published the barrier one poll at a time and the first
        minutes of the session hitch. The window must not appear until the
        ready-barrier has been published.
        """
        if self._startup_prepared:
            if not self.is_running():
                self.start(skip_initial_scan=True)
            return
        if on_progress:
            on_progress("Scanning project scripts...")
        self._ensure_event_handler()

        # Start the watcher/frontend worker before submitting the startup
        # snapshots.  skip_initial_scan keeps a single owner-created startup
        # transaction while the worker performs the expensive frontend work.
        self.start(skip_initial_scan=True)
        worker_deadline = time.monotonic() + 5.0
        while (
            self._thread is not None
            and self._thread.is_alive()
            and not self._frontend_worker_running
            and time.monotonic() < worker_deadline
        ):
            pump_events = getattr(self._engine, "pump_events", None)
            if callable(pump_events):
                pump_events()
            time.sleep(0)
        self._initial_script_scan()
        if on_progress:
            on_progress("Publishing project scripts...")
        self._wait_for_startup_idle()
        self._startup_prepared = True

    def _scan_resources(self):
        """
        Use watchdog to monitor project assets and installed package sources.
        """
        existing_roots = tuple(path for path in self._script_roots if os.path.isdir(path))
        if not existing_roots:
            Debug.log_warning(
                f"Project script roots not found: {', '.join(self._script_roots)}"
            )
            return
        if self._stop_event.is_set():
            return

        handler = self._ensure_event_handler()
        self._frontend_worker_running = True
        handler.set_frontend_worker_running(True)
        observer = Observer()
        observer.daemon = False

        try:
            for root in existing_roots:
                observer.schedule(handler, root, recursive=True)
            if self._engine_source_scopes is not None:
                for root in self._engine_source_scopes.watch_directories:
                    observer.schedule(self._engine_source_scopes, root, recursive=False)
            with self._observer_lock:
                if self._stop_event.is_set():
                    return
                self._observer = observer
                try:
                    observer.start()
                except Exception:
                    self._observer = None
                    raise

            # Initial full scan submits exact snapshots to the same collector
            # used by watchdog events.  The watcher owns the frontend budget
            # unless prepare_startup() already published that barrier.
            if not self._skip_initial_scan:
                self._initial_script_scan()

            while not self._stop_event.is_set():
                self._frontend_wake_event.wait(timeout=1.0)
                self._frontend_wake_event.clear()
                # One wake can represent the entire startup scan or an edit
                # burst. Keep batches bounded, but do not spend one second
                # between batches when the previous batch used the full quota.
                if handler.process_script_worker(max_items=32) == 32:
                    self._frontend_wake_event.set()
        finally:
            self._frontend_worker_running = False
            if self._event_handler is not None:
                self._event_handler.set_frontend_worker_running(False)
            self._shutdown_observer(join_timeout=5.0)

    def _initial_script_scan(self):
        """Walk project script roots and syntax-check every .py file.

        ``prepare_startup()`` runs this on the owner thread before the
        engine window is shown. The watcher thread only repeats it when
        that barrier was not already published.
        """
        self._ensure_event_handler()
        script_paths = tuple(self._gameplay_script_paths())
        if self._stop_event.is_set() or not script_paths or self._event_handler is None:
            return
        transaction_id = self._event_handler.begin_script_transaction(script_paths, initial_scan=True)
        for path in script_paths:
            self._event_handler._check_script(
                path, catalog_event=None, origin="initial_scan", change_kind="initial_scan",
                transaction_id=transaction_id, force=True,
            )

    def _gameplay_script_paths(self):
        for script_root in self._script_roots:
            if not os.path.isdir(script_root):
                continue
            for root, dirs, files in os.walk(script_root):
                if self._stop_event.is_set():
                    return
                dirs[:] = [d for d in dirs if d.casefold() not in VERSION_CONTROL_DIRECTORIES | {"__pycache__"}]
                for fname in files:
                    if not is_host_python_source(fname):
                        continue
                    fpath = os.path.join(root, fname)
                    if is_project_component_script(fpath, self._project_path, _source_roots=self._script_roots):
                        yield fpath

    def prepare_play_scripts(self) -> None:
        """Drain observed edits, then publish any saved revisions the watcher missed."""
        self.process_pending_reloads(force=True)
        if self._event_handler is not None:
            self._event_handler.publish_saved_play_scripts(self._gameplay_script_paths())

    def startup_warmup_script_paths(self):
        """Declarations indexed by the same startup/save publication Play consumes."""
        handler = self._event_handler
        if handler is None:
            return ()
        graph = handler.dependency_graph
        return tuple(sorted(
            (path for path in handler._startup_warmup_paths.values()
             if graph.module_for_path(path) is not None and is_path_within(path, self._assets_path)),
            key=str.casefold,
        ))

    def prepare_play_scripts_deferred(self):
        """Observe normal reload progress while the Enter task owns the request."""
        self.process_pending_reloads()
        handler = self._event_handler
        if handler is None:
            return
        while handler._initial_scan_transaction_id is not None:
            self._engine.request_full_speed_frame()
            yield
            self.process_pending_reloads()
        preparation = handler.prepare_saved_play_scripts(self._gameplay_script_paths)
        try:
            while True:
                try:
                    next(preparation)
                except StopIteration:
                    return
                self._engine.request_full_speed_frame()
                yield
                self.process_pending_reloads()
        finally:
            preparation.close()

    def request_catalog_refresh(self):
        """Start a frame-driven refresh and return its directory publication receipt."""
        from concurrent.futures import Future

        if self._catalog_refresh_result is not None:
            raise RuntimeError("An editor asset refresh is already in progress")
        self._engine.get_asset_database().begin_refresh()
        self._catalog_refresh_result = Future()
        self._engine.request_full_speed_frame()
        return self._catalog_refresh_result

    def request_player_asset_catalog(self):
        """Prepare the next immutable Player snapshot between editor frames."""
        from infernux.engine.player_build_preflight import _EditorPlayerCatalog

        if self._player_catalog is not None and not self._player_catalog.result.done():
            raise RuntimeError("Player asset catalog preparation is already in progress")
        self._player_catalog = _EditorPlayerCatalog(self._project_path)
        self._engine.request_full_speed_frame()
        return self._player_catalog

    def _finish_catalog_refresh(self, database, complete):
        from infernux.core.assets import AssetManager

        receipt = self._catalog_refresh_result
        if receipt is None:
            AssetManager._finish_editor_catalog_refresh(complete)
            return
        try:
            if AssetManager._run_catalog_refresh(complete) is False:
                return
            counts = AssetManager._catalog_refresh_counts(database)
        except Exception as error:
            self._catalog_refresh_result = None
            receipt.set_exception(error)
        else:
            self._catalog_refresh_result = None
            receipt.set_result(counts)

    @classmethod
    def complete_refresh_before_asset_mutation(cls, database) -> None:
        """Settle the catalog before a synchronous authoring operation writes files."""
        if not getattr(database, "refresh_pending", False):
            return
        manager = cls.instance()
        if manager is not None and manager._engine.get_asset_database() is database:
            manager._finish_catalog_refresh(database, database.complete_pending_refresh)
        else:
            from infernux.core.assets import AssetManager

            AssetManager._finish_editor_catalog_refresh(database.complete_pending_refresh)

    def defer_project_asset_creation(self, create) -> bool:
        """Hold a Project-panel creation request until the catalog is writable."""
        database = self._engine.get_asset_database()
        if not self._project_asset_creations and not database.refresh_pending:
            return False
        self._project_asset_creations.append(create)
        self._engine.request_full_speed_frame()
        return True

    def process_pending_reloads(self, *, force: bool = False, _skip_persistence_poll: bool = False) -> int:
        """Commit worker artifacts and asset events on the main thread."""
        # Settle completed DocumentStore writes so `durable_file_state`
        # and the self-write history are current before processing delayed
        # OS file-watcher notification is evaluated (fixes frame-order inversion).
        if not _skip_persistence_poll:
            try:
                from infernux.application import Application

                if not Application.is_player():
                    from infernux.core.assets import AssetManager
                    from infernux.engine.interaction import DocumentRegistry, EditorInteractionCore

                    AssetManager.poll_pending_asset_writes()
                    if EditorInteractionCore.instance() is not None:
                        DocumentRegistry.instance().process_pending_saves()
            except Exception as exc:
                from infernux.debug import Debug

                Debug.log_suppressed("ResourcesManager.process_pending_reloads.saves", exc)
        if self._engine_source_scopes is not None:
            try:
                self._engine_source_scopes.submit_pending()
                coordinator = self._event_handler.reload if self._event_handler is not None else None
                if coordinator is not None:
                    coordinator.compile_pending()
                    coordinator.drain()
            except Exception as exc:
                from infernux.debug import Debug

                Debug.log_warning(f"Engine source reload failed: {exc}")
        asset_database = self._engine.get_asset_database()
        if self._startup_prepared or self._catalog_refresh_result is not None:
            refresh_work = getattr(asset_database, "_has_editor_refresh_work", None)
            if refresh_work is None:
                refresh_work = getattr(asset_database, "refresh_pending", False)
            if refresh_work or self._catalog_refresh_result is not None:
                self._finish_catalog_refresh(asset_database, asset_database.try_commit_refresh)
        if self._project_asset_creations and not asset_database.refresh_pending:
            creations, self._project_asset_creations = self._project_asset_creations, []
            for create in creations:
                create()
        processed = 0
        if self._event_handler is not None:
            if force or not self._frontend_worker_running:
                self._event_handler.process_script_worker()
            processed = self._event_handler.process_pending_reloads(force=force)
        if self._script_catalog_publications:
            publications, self._script_catalog_publications = self._script_catalog_publications, {}
            for callback, args in publications:
                callback(*args)
        if self._player_catalog is not None:
            self._player_catalog.advance(asset_database, self)
            if self._player_catalog.result.done():
                self._player_catalog = None
        return processed

    def defer_script_catalog_publication(self, callback, *args) -> None:
        """Publish consumers after the notifying script transaction has retired."""
        self._script_catalog_publications[callback, args] = None

    def prepare_disk_scene_scripts(self, scene, document):
        if self._event_handler is not None:
            return self._event_handler.prepare_disk_scene_scripts(scene, document)
        return None

    def iter_prepare_disk_scene_scripts(self, scene, document):
        if self._event_handler is not None:
            return (yield from self._event_handler.iter_prepare_disk_scene_scripts(scene, document))
        return None

    def finish_disk_scene_scripts(self, state, *, published: bool) -> None:
        self._event_handler.finish_disk_scene_scripts(state, published=published)

    def begin_script_transaction(
        self,
        paths,
        *,
        retire_paths=(),
    ) -> str:
        """Create one atomic publication barrier for internal script writes."""

        members = tuple(resolved_path(path) for path in paths)
        retired = tuple(resolved_path(path) for path in retire_paths)
        if not members:
            raise ValueError("script transaction requires at least one path")
        for path in (*members, *retired):
            if not any(
                is_path_within(path, root, allow_root=False)
                for root in self._script_roots
            ):
                raise ValueError(f"script transaction path is outside the project: {path}")
        handler = self._ensure_event_handler()
        return handler.begin_script_transaction(
            members,
            retire_paths=retired,
        )

    def script_library_dependents(self, module_names) -> tuple[str, ...]:
        """Find component consumers of a reloaded preload library in the live graph."""
        if self._event_handler is None:
            return ()
        graph = self._event_handler._dependency_graph
        names = frozenset(module_names)
        seeds = {
            edge.source for edge in graph.external_dependencies()
            if any(edge.external_name == name or edge.external_name.startswith(name + ".")
                   for name in names)
        }
        return tuple(graph.module_for_path(module.path_key).source_path
                     for module in graph.affected_closure(seeds))

    def retire_script_paths(self, paths) -> None:
        """Retire package Runtime modules after a disable or uninstall commit."""

        from infernux.components.registry import unregister_component_script
        from infernux.components.script_loader import retire_script_module

        handler = self._ensure_event_handler()
        for raw_path in paths:
            path = resolved_path(raw_path)
            if not any(
                is_path_within(path, root, allow_root=False)
                for root in self._script_roots
            ):
                raise ValueError(f"retired script path is outside the project: {path}")
            unregister_component_script(path)
            retire_script_module(path)
            if handler.dependency_graph.module_for_path(path) is not None:
                mutation = handler.dependency_graph.remove(path)
                handler._last_dependency_affected = tuple(mutation.affected)

    def submit_script_change(
        self,
        file_path: str,
        *,
        origin: str,
        catalog_event: str | None = "modified",
        change_kind: str | None = None,
        transaction_id: str | None = None,
        force: bool | None = None,
    ):
        """Submit an internal script ingress without bypassing the collector.

        Internal asset mutations are project-scoped.  The manager wrapper
        keeps callers from accidentally submitting a script outside Assets and
        preserves the same owner/worker split as watchdog changes.
        """
        if not any(
            is_path_within(file_path, root, allow_root=False)
            for root in self._script_roots
        ):
            return None
        if self._event_handler is None:
            self._event_handler = ResourceChangeHandler(
                self._engine,
                project_path=self._project_path,
                frontend_wake=self._frontend_wake_event.set,
            )
        return self._event_handler._check_script(
            file_path,
            origin=origin,
            catalog_event=catalog_event,
            change_kind=change_kind,
            transaction_id=transaction_id,
            force=force,
        )

    def drain_pending_events(self) -> int:
        """Commit native refresh work, then drain the stopped observer once."""
        asset_database = self._engine.get_asset_database()
        if bool(asset_database.refresh_pending):
            self._finish_catalog_refresh(asset_database, asset_database.complete_pending_refresh)
        if getattr(asset_database, "model_reimport_publishing", False):
            asset_database.complete_pending_model_reimport()
        processed = self.process_pending_reloads(force=True)
        if self._event_handler is not None and self._event_handler.pending_count:
            raise RuntimeError(
                "asset event queue retained work after the shutdown drain"
            )
        return processed

    def register_script_reload_callback(self, file_path: str, callback) -> None:
        """Subscribe *callback(file_path)* to be called when *file_path* is saved.

        Called on the main thread after a successful syntax check.
        Safe to call multiple times (duplicates are ignored).
        """
        abs_path = path_key(file_path)
        cbs = self._script_reload_callbacks.setdefault(abs_path, [])
        if callback not in cbs:
            cbs.append(callback)

    def unregister_script_reload_callback(self, callback) -> None:
        """Remove *callback* from all file-path subscriptions."""
        for cbs in self._script_reload_callbacks.values():
            if callback in cbs:
                cbs.remove(callback)

    def register_script_catalog_callback(self, callback) -> None:
        """Subscribe to global Python script catalog changes.

        Callback signature: ``callback(file_path, event_type)`` where
        ``event_type`` is one of ``modified``, ``deleted``, ``moved``.
        """
        if callback not in self._script_catalog_callbacks:
            self._script_catalog_callbacks.append(callback)

    def unregister_script_catalog_callback(self, callback) -> None:
        """Unsubscribe from global Python script catalog changes."""
        if callback in self._script_catalog_callbacks:
            self._script_catalog_callbacks.remove(callback)

    def notify_script_catalog_changed(self, file_path: str, event_type: str, *, published_pipeline=None) -> None:
        """Notify listeners that Python script catalog may have changed."""
        from infernux.renderstack.discovery import (
            invalidate_discovery_cache,
            script_may_affect_pipeline_catalog,
        )
        # The catalog belongs to the project, not to whichever scenes currently
        # contain a RenderStack. Invalidate once before notifying consumers.
        if script_may_affect_pipeline_catalog(file_path, event_type, published_pipeline=published_pipeline):
            invalidate_discovery_cache(file_path)
        for cb in list(self._script_catalog_callbacks):
            try:
                cb(file_path, event_type)
            except Exception as e:
                Debug.log_error(f"Script catalog callback failed: {e}")

    def reload_moved_script(self, old_path: str, new_path: str) -> None:
        """Publish a script-domain move after the durable asset move."""
        if self._event_handler is None:
            return
        self._event_handler._publish_script_path_move(
            old_path,
            new_path,
            origin="editor",
        )

    def register_shader_cache_callback(self, callback):
        """Register a callback to be called when shader cache should be invalidated."""
        if self._event_handler:
            self._event_handler.register_shader_cache_callback(callback)

    def stop(self):
        """
        Stop the resource monitoring and clean up resources.
        """
        self._stop_event.set()
        self._frontend_wake_event.set()

        # Stop watchdog immediately from the calling thread as well. This makes
        # shutdown robust even if the worker thread is blocked or delayed.
        self._shutdown_observer(join_timeout=5.0)

        # Join the scanning thread (its finally block handles observer teardown).
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                raise RuntimeError("ResourcesManager thread did not stop before timeout")

        if not self._shutdown_observer(join_timeout=5.0):
            raise RuntimeError("ResourcesManager observer did not stop before timeout")

    def is_running(self):
        """
        Check if the ResourcesManager is currently running.
        
        Returns:
            bool: True if the manager is running, False otherwise.
        """
        return (self._thread is not None and 
                self._thread.is_alive() and 
                not self._stop_event.is_set())

    def cleanup(self):
        """
        Clean up all resources and stop monitoring.
        This method ensures complete cleanup of the ResourcesManager.
        """
        if self._player_catalog is not None:
            self._player_catalog.cancel()
            self._player_catalog = None
        self.stop()
        self.drain_pending_events()

        if self._event_handler is not None:
            self._event_handler.cleanup()

        # Reset internal state
        self._observer = None
        self._thread = None
        self._engine = None
        self._event_handler = None
        self._frontend_worker_running = False
        self._startup_prepared = False
        self._skip_initial_scan = False
        self._script_reload_callbacks.clear()
        self._script_catalog_callbacks.clear()
        self._script_catalog_publications.clear()
        if ResourcesManager._instance is self:
            ResourcesManager._instance = None
