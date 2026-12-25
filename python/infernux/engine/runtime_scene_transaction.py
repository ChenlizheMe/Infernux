"""Runtime-safe owner-thread transactions for complete Scene documents."""

from __future__ import annotations

import copy
from concurrent.futures import Future
import os
import threading
import time
from enum import Enum
from typing import Any, Callable, Optional

from infernux.lib import (
    _SceneDocumentReadTicket,
    _collect_scene_resource_dependencies,
    _pump_inline_jobs,
    _schedule_scene_document_read,
)
from infernux.engine.path_utils import resolved_path


class SceneDocumentTransactionError(RuntimeError):
    """Raised when a Scene document transaction cannot complete."""


class SceneDocumentTransactionState(Enum):
    CREATED = "created"
    READING = "reading"
    DOCUMENT_READY = "document_ready"
    MESH_PREFLIGHTING = "mesh_preflighting"
    RESOURCE_PREFLIGHTING = "resource_preflighting"
    RESOURCES_READY = "resources_ready"
    PREFLIGHTING = "preflighting"
    READY_TO_COMMIT = "ready_to_commit"
    COMMITTING = "committing"
    GPU_PREPARING = "gpu_preparing"
    ROLLING_BACK = "rolling_back"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_TERMINAL_STATES = frozenset(
    {
        SceneDocumentTransactionState.COMPLETED,
        SceneDocumentTransactionState.FAILED,
        SceneDocumentTransactionState.CANCELLED,
    }
)


class SceneDocumentTransaction:
    """Read, preflight, commit, and publish one complete Scene document.

    File IO and native structural validation run on the native JobSystem. Every
    Python operation and live-scene mutation is restricted to the thread that
    constructs the transaction.
    """

    def __init__(
        self,
        scene: Any,
        *,
        path: Optional[os.PathLike[str] | str] = None,
        document: Any = None,
        asset_database: Any = None,
        native_engine: Any = None,
        clear_registries: bool = True,
        borrow_document: bool = False,
        prefer_loaded_types: bool = False,
        allow_missing_scripts: bool = True,
        interactive: bool = False,
        before_commit: Optional[Callable[[], None]] = None,
        after_publish: Optional[Callable[[], None]] = None,
    ) -> None:
        if scene is None:
            raise ValueError("scene is required")
        if (path is None) == (document is None):
            raise ValueError("exactly one of path or document is required")
        is_native_snapshot = document is not None and callable(
            getattr(document, "_python_component_records", None)
        ) and callable(getattr(document, "_preflight_resource_dependencies", None))
        if document is not None and not isinstance(document, dict) and not is_native_snapshot:
            raise TypeError("scene document must be a dict or native Play Mode snapshot")

        self._scene = scene
        self._path = os.fspath(path) if path is not None else None
        self._document = (
            document
            if document is not None and (borrow_document or is_native_snapshot)
            else copy.deepcopy(document) if document is not None else None
        )
        self._asset_database = asset_database
        self._native_engine = native_engine
        self._clear_registries = bool(clear_registries)
        self._prefer_loaded_types = bool(prefer_loaded_types)
        self._allow_missing_scripts = bool(allow_missing_scripts)
        self._interactive = bool(interactive)
        # Streaming shares the owner thread with the live world. Bound elapsed
        # work, so a ready cache entry need not consume an entire frame.
        self._preflight_slice = 0.012 if interactive else 0.001
        self._before_commit = before_commit
        self._after_publish = after_publish
        self._owner_thread_id = threading.get_ident()
        self._state = SceneDocumentTransactionState.CREATED
        self._ticket: Optional[_SceneDocumentReadTicket] = None
        self._file_state = None
        self._asset_load_tickets: list[Any] = []
        self._pending_preload_dependencies: tuple[tuple[str, str], ...] = ()
        self._preload_schedule_cursor: int = 0
        self._preload_prefer_published: bool = False
        self._particle_preload: Future[tuple[list[tuple[str, str]], list[str], tuple[str, ...]]] | None = None
        self._particle_texture_guids: tuple[str, ...] = ()
        self._linked_shader_ticket: Any = None
        self._linked_shader_preload_started = False
        self._resource_dependencies: tuple[tuple[str, str], ...] = ()
        self._document_dependencies: tuple[tuple[str, str], ...] = ()
        self._model_source_document: Any = None
        self._model_meshes: list[tuple[str, int, Any]] = []
        self._resource_preflight_started: Optional[float] = None
        self._prepared_graph = None
        self._preload_modules = iter(())
        self._python_preflight = None
        self._python_preflight_revision = None
        self._atomic_script_preflight = False
        self._commit_token = None
        self._native_committed = False
        self._rolled_back = False
        self._rollback_error = ""
        self._error = ""
        self._failure_exception: Optional[BaseException] = None
        self._phase_timings_ms: dict[str, float] = {}
        self._document_reconciliation_count = 0
        self._physics_programs_started = False
        self._physics_programs_handle = None
        self._physics_programs_count = 0
        self._physics_programs_started_at = None

    def prepare_background_programs(self) -> None:
        """Advance model-independent programs without committing or gating readiness."""
        self._require_owner_thread()
        if self.is_complete or self._document is None:
            return
        try:
            if not self._physics_programs_started:
                begin = getattr(self._document, "_prepare_physics_core_programs", None)
                self._physics_programs_started = True
                if not callable(begin):
                    return
                started = time.perf_counter()
                self._physics_programs_count, self._physics_programs_handle = begin()
                self._physics_programs_started_at = started
                if self._physics_programs_count:
                    self._phase_timings_ms["physics_core_request"] = (time.perf_counter() - started) * 1000.0
            handle = self._physics_programs_handle
            if handle is not None and handle.prepare_pipelines():
                self._phase_timings_ms["physics_core_ready"] = (
                    time.perf_counter() - self._physics_programs_started_at) * 1000.0
                self._physics_programs_handle = None
        except Exception as error:
            if self._native_committed:
                self._rollback_after_commit(error)
            else:
                self._fail(error)

    @property
    def background_programs(self) -> dict[str, object]:
        return {"requested": self._physics_programs_started,
                "count": self._physics_programs_count,
                "pending": self._physics_programs_handle is not None}

    @property
    def state(self) -> SceneDocumentTransactionState:
        return self._state

    @property
    def status(self) -> str:
        return self._state.value

    @property
    def error(self) -> str:
        return self._error

    @property
    def failure_exception(self) -> Optional[BaseException]:
        return self._failure_exception

    @property
    def is_complete(self) -> bool:
        return self._state in _TERMINAL_STATES

    @property
    def succeeded(self) -> bool:
        return self._state is SceneDocumentTransactionState.COMPLETED

    @property
    def ran_on_worker(self) -> bool:
        return bool(self._ticket is not None and self._ticket.ran_on_worker)

    @property
    def rolled_back(self) -> bool:
        return self._rolled_back

    @property
    def rollback_error(self) -> str:
        return self._rollback_error

    @property
    def phase_timings_ms(self) -> dict[str, float]:
        return dict(self._phase_timings_ms)

    @property
    def document(self) -> Any:
        if callable(getattr(self._document, "_python_component_records", None)):
            return self._document
        return copy.deepcopy(self._document)

    @property
    def file_state(self):
        """Fingerprint of the exact bytes consumed by a path-backed read."""
        return self._file_state

    @property
    def document_reconciliation_count(self) -> int:
        return int(self._document_reconciliation_count)

    def _require_owner_thread(self) -> None:
        if threading.get_ident() != self._owner_thread_id:
            raise RuntimeError("SceneDocumentTransaction must run on its owner thread")

    def _fail(self, error: str | BaseException) -> None:
        if isinstance(error, BaseException):
            self._failure_exception = error
            self._error = str(error) or type(error).__name__
        else:
            self._error = error
        self._discard_python_preflight()
        self._state = SceneDocumentTransactionState.FAILED
        self._release_preloads()

    def _rebuild_python_registries(self) -> None:
        if not self._clear_registries:
            return
        from infernux.components.component import InxComponent
        from infernux.components.builtin_component import BuiltinComponent

        InxComponent._clear_all_instances()
        BuiltinComponent._retire_stale_wrappers()
        for scene in self._resident_scenes():
            self._reattach_scene_scripts(scene)

    @staticmethod
    def _reattach_scene_scripts(scene) -> None:
        objects = getattr(scene, "_get_py_component_objects", scene.get_all_objects)
        for obj in objects():
            for component in obj.get_py_components() or ():
                component._set_game_object(obj)
                component._refresh_native_handle()

    @staticmethod
    def _resident_scenes() -> tuple[Any, ...]:
        from infernux.lib import SceneManager

        manager = SceneManager.instance()
        get_scene_at = getattr(manager, "get_scene_at", None)
        if callable(get_scene_at):
            scenes = [
                get_scene_at(index)
                for index in range(int(manager.scene_count))
            ]
        elif os.environ.get("INFERNUX_WEB_RUNTIME") == "1" or os.sys.platform == "emscripten":
            active = manager.get_active_scene()
            scenes = [active] if active is not None else []
        else:
            raise AttributeError("native SceneManager.get_scene_at is unavailable")
        persistent_scene = manager.get_runtime_persistent_scene()
        if persistent_scene is not None:
            scenes.append(persistent_scene)
        return tuple(scene for scene in scenes if scene is not None)

    def _reconcile_resident_python_registries(self) -> None:
        """Restore components from every resident Scene after publication.

        Python component instances are tracked process-wide while Scene
        ownership remains per World.  Replacing one Scene therefore clears
        the shared index once, publishes the replacement, then reattaches the
        untouched resident Scenes.  Treating only DontDestroyOnLoad as
        resident made an additive load silently remove the first Scene from
        the Python lifecycle index.
        """
        if not self._clear_registries:
            return
        for scene in self._resident_scenes():
            if scene is not self._scene:
                self._reattach_scene_scripts(scene)

    def _start_asset_preloads(
        self, *, prefer_published: bool = False, bounded: bool = False
    ) -> None:
        self._reset_linked_shader_preload()
        self._asset_load_tickets = []
        # Material publication consumes shader defaults. Publish the already
        # prepared shader tickets before Material asks the registry for them.
        self._pending_preload_dependencies = tuple(
            sorted(self._resource_dependencies, key=lambda dep: dep[1] != "Shader")
        )
        self._preload_schedule_cursor = 0
        self._preload_prefer_published = prefer_published
        self._schedule_pending_asset_preloads(bounded=bounded)

    def _schedule_pending_asset_preloads(self, *, bounded: bool) -> bool:
        total = len(self._pending_preload_dependencies)
        cursor = self._preload_schedule_cursor
        if cursor >= total:
            return True
        from infernux.lib import AssetRegistry

        registry = AssetRegistry.instance()
        asset_database = registry.get_asset_database()
        begin_load = {
            "Material": getattr(registry, "begin_load_material_by_guid", None),
            "PhysicMaterial": getattr(
                registry, "begin_load_physic_material_by_guid", None
            ),
            "Audio": getattr(registry, "begin_load_audio_by_guid", None),
            "Mesh": getattr(registry, "begin_load_mesh_by_guid", None),
            "Shader": getattr(registry, "begin_load_shader_by_guid", None),
        }
        prefer_published = self._preload_prefer_published
        deadline = time.perf_counter() + self._preflight_slice if bounded else None
        shader_tickets = []
        while cursor < total:
            guid, resource_type = self._pending_preload_dependencies[cursor]
            cursor += 1
            schedule = begin_load.get(resource_type)
            if schedule is not None and asset_database.get_path_from_guid(guid):
                if prefer_published and resource_type == "Mesh":
                    self._asset_load_tickets.append(schedule(guid, prefer_published=True))
                elif resource_type == "Shader":
                    shader_tickets.append(schedule(guid))
                else:
                    self._asset_load_tickets.append(schedule(guid))
            if deadline is not None and time.perf_counter() >= deadline:
                break
        self._preload_schedule_cursor = cursor
        if shader_tickets:
            # Particle artifacts may reveal shaders after material IO began.
            # Keep those same tickets, but publish every shader before materials.
            self._asset_load_tickets[:0] = shader_tickets
        return cursor >= total

    def _release_preloads(self) -> None:
        self._close_python_preflight()
        handle, self._physics_programs_handle = self._physics_programs_handle, None
        if handle is not None:
            # Shared kernels remain owned by compute services. Dropping this
            # request never cancels another scene's use of the same program.
            handle.cancel()
        self._asset_load_tickets.clear()
        self._pending_preload_dependencies = ()
        self._preload_schedule_cursor = 0
        self._particle_texture_guids = ()
        if self._particle_preload is not None:
            self._particle_preload.cancel()
            self._particle_preload = None
        self._model_meshes.clear()
        self._model_source_document = None
        self._pending_model_reconcile_state = None
        self._reset_linked_shader_preload()

    def _close_python_preflight(self) -> None:
        iterator, self._python_preflight = self._python_preflight, None
        if iterator is not None:
            from infernux.components.value_ownership import value_world, scene_owner

            with value_world(scene_owner(self._scene)):
                iterator.close()

    def _discard_python_preflight(self) -> None:
        self._close_python_preflight()
        prepared, self._prepared_graph = self._prepared_graph, None
        if prepared is not None:
            from infernux.components.value_ownership import value_world, scene_owner

            with value_world(scene_owner(self._scene)):
                prepared.discard()

    def _poll_python_preflight(self, *, bounded: bool) -> None:
        from infernux.components.registry import get_component_registration_revision
        from infernux.components.value_ownership import value_world, scene_owner
        from infernux.engine.component_restore import _iter_preflight_scene_python_components

        started = time.perf_counter()
        try:
            # The generator suspends only detached records. Its native World
            # and value-decoding contexts always end before returning to host.
            with value_world(scene_owner(self._scene)):
                if self._python_preflight is None:
                    # Only this owner safe point can register new component
                    # classes. Keep the caller's live Update epoch immutable.
                    for name in self._preload_modules:
                        from infernux.engine.runtime_worlds import current_world_runtime
                        domain = current_world_runtime()
                        if domain is None:
                            import importlib
                            importlib.import_module(name)
                        else:
                            domain.modules.import_module(name)
                        if bounded and time.perf_counter() - started >= self._preflight_slice:
                            return
                    self._python_preflight = _iter_preflight_scene_python_components(
                        self._document, asset_database=self._asset_database,
                        prefer_loaded_types=self._prefer_loaded_types,
                        allow_missing_scripts=self._allow_missing_scripts,
                    )
                while True:
                    try:
                        next(self._python_preflight)
                    except StopIteration as completed:
                        self._prepared_graph = completed.value
                        self._python_preflight = None
                        self._state = SceneDocumentTransactionState.READY_TO_COMMIT
                        break
                    if bounded and time.perf_counter() - started >= self._preflight_slice:
                        break
        finally:
            # Imports performed by this slice may legitimately publish types.
            # A change between slices instead restarts the detached graph.
            self._python_preflight_revision = get_component_registration_revision()
            elapsed = (time.perf_counter() - started) * 1000.0
            timings = self._phase_timings_ms
            timings["python_preflight"] = timings.get("python_preflight", 0.0) + elapsed
            timings["python_preflight_max_poll"] = max(timings.get("python_preflight_max_poll", 0.0), elapsed)

    def _reset_linked_shader_preload(self) -> None:
        ticket = self._linked_shader_ticket
        if ticket is not None:
            cancel = getattr(ticket, "cancel", None)
            if callable(cancel):
                cancel()
        self._linked_shader_ticket = None
        self._linked_shader_preload_started = False
        self._material_queue_cursor = 0

    def _start_model_preflight(self, *, admit: bool) -> None:
        self._state = SceneDocumentTransactionState.MESH_PREFLIGHTING
        self._model_document_prepared = False
        self._pending_model_reconcile_state = None
        self._resource_dependencies = tuple(
            dependency for dependency in self._document_dependencies if dependency[1] == "Mesh"
        )
        has_renderer = bool(self._native_engine is not None and self._native_engine.has_renderer)
        prefer_published = bool(admit or has_renderer)
        self._start_asset_preloads(prefer_published=prefer_published, bounded=not admit and has_renderer)
        self._model_meshes.clear()
        self._reset_linked_shader_preload()

    def _prepare_model_document(self, *, bounded: bool = False) -> bool:
        from infernux.engine.model_instance_sync import (
            reconcile_scene_document_model_instances,
            reconcile_scene_document_model_source_graphs,
        )
        from infernux.lib import AssetRegistry

        registry = AssetRegistry.instance()
        source = self._model_source_document
        database = self._asset_database or registry.get_asset_database()
        if database is None:
            self._model_meshes = [
                (guid, registry.get_asset_version(guid), mesh)
                for guid, _ in self._resource_dependencies
                if (mesh := registry.get_mesh(guid)) is not None
            ]
            self._document_reconciliation_count = 0
            self._document = source
            self._pending_model_reconcile_state = None
            return True

        state = getattr(self, "_pending_model_reconcile_state", None)
        if state is None:
            self._model_meshes = [
                (guid, registry.get_asset_version(guid), mesh)
                for guid, _ in self._resource_dependencies
                if (mesh := registry.get_mesh(guid)) is not None
            ]
            to_dict = getattr(source, "_to_dict", None)
            filter_unreconciled = getattr(source, "_unreconciled_model_candidate_root_indices", None)
            extract_subset = getattr(source, "_extract_model_candidate_document_subset", None)
            apply_candidates = getattr(source, "_with_reconciled_model_candidates", None)
            if callable(to_dict) and callable(filter_unreconciled) and callable(extract_subset) and callable(apply_candidates):
                unreconciled = filter_unreconciled(database)
                if unreconciled is not None:
                    indices = [int(i) for i in unreconciled]
                    if not indices:
                        self._document_reconciliation_count = 0
                        self._document = source
                        return True
                    if not bounded:
                        extracted = extract_subset(indices)
                        if extracted is not None:
                            cand_indices, partial_doc = extracted
                            self._document_reconciliation_count = (
                                reconcile_scene_document_model_instances(partial_doc, database)
                                + reconcile_scene_document_model_source_graphs(partial_doc, database)
                            )
                            self._document = (
                                apply_candidates(cand_indices, partial_doc)
                                if self._document_reconciliation_count
                                else source
                            )
                            return True
                    else:
                        self._pending_model_reconcile_state = {
                            "current": source,
                            "indices": indices,
                            "cursor": 0,
                            "count": 0,
                            "changed_indices": [],
                            "partial": None,
                        }
                        return False
            is_up_to_date = getattr(source, "_is_model_reconciliation_up_to_date", None)
            if callable(to_dict) and callable(is_up_to_date) and is_up_to_date(database):
                self._document_reconciliation_count = 0
                self._document = source
                return True
            extract_candidates = getattr(source, "_extract_model_candidate_document", None)
            if callable(extract_candidates) and callable(apply_candidates):
                extracted = extract_candidates()
                if extracted is not None:
                    candidate_indices, partial_doc = extracted
                    if not candidate_indices:
                        self._document_reconciliation_count = 0
                        self._document = source
                        return True
                    self._document_reconciliation_count = (
                        reconcile_scene_document_model_instances(partial_doc, database)
                        + reconcile_scene_document_model_source_graphs(partial_doc, database)
                    )
                    self._document = (
                        apply_candidates(candidate_indices, partial_doc)
                        if self._document_reconciliation_count
                        else source
                    )
                    return True
            document = to_dict() if callable(to_dict) else copy.deepcopy(source)
            self._document_reconciliation_count = (
                reconcile_scene_document_model_instances(document, database)
                + reconcile_scene_document_model_source_graphs(document, database)
            )
            self._document = source if callable(to_dict) and not self._document_reconciliation_count else document
            return True

        current_doc = state["current"]
        indices = state["indices"]
        cursor = state["cursor"]
        deadline = time.perf_counter() + self._preflight_slice if bounded else None
        while cursor < len(indices):
            idx = indices[cursor]
            cursor += 1
            extracted = current_doc._extract_model_candidate_document_subset([idx])
            if extracted is None:
                self._pending_model_reconcile_state = None
                if state["partial"] is not None:
                    current_doc = current_doc._with_reconciled_model_candidates(
                        state["changed_indices"], state["partial"])
                document = current_doc._to_dict()
                state["count"] += (
                    reconcile_scene_document_model_instances(document, database)
                    + reconcile_scene_document_model_source_graphs(document, database)
                )
                self._document_reconciliation_count = state["count"]
                self._document = document if state["count"] else source
                return True
            cand_indices, partial_doc = extracted
            accumulated = state["partial"]
            if accumulated is not None:
                # Each root allocates from the preceding root's watermarks,
                # without copying the complete native document per root.
                partial_doc["nextObjectId"] = accumulated["nextObjectId"]
                partial_doc["nextComponentId"] = accumulated["nextComponentId"]
            delta = (
                reconcile_scene_document_model_instances(partial_doc, database)
                + reconcile_scene_document_model_source_graphs(partial_doc, database)
            )
            if delta:
                state["count"] += delta
                state["changed_indices"].extend(cand_indices)
                if accumulated is None:
                    state["partial"] = partial_doc
                else:
                    accumulated["objects"].extend(partial_doc["objects"])
                    accumulated["nextObjectId"] = partial_doc["nextObjectId"]
                    accumulated["nextComponentId"] = partial_doc["nextComponentId"]
                    for table, identities in partial_doc.get("authoring_identity", {}).items():
                        accumulated.setdefault("authoring_identity", {}).setdefault(table, {}).update(identities)
            state["cursor"] = cursor
            if cursor < len(indices) and deadline is not None and time.perf_counter() >= deadline:
                return False

        self._document_reconciliation_count = state["count"]
        self._document = (
            current_doc._with_reconciled_model_candidates(state["changed_indices"], state["partial"])
            if state["count"] else source
        )
        self._pending_model_reconcile_state = None
        return True

    def _start_resource_preflight(self, *, admit: bool) -> None:
        self._state = SceneDocumentTransactionState.RESOURCE_PREFLIGHTING
        self._particle_texture_guids = ()
        has_renderer = bool(self._native_engine is not None and self._native_engine.has_renderer)
        prefer_published = bool(admit or has_renderer)
        self._start_asset_preloads(prefer_published=prefer_published, bounded=not admit and has_renderer)
        self._start_particle_preload()
        if (
            self._preload_schedule_cursor >= len(self._pending_preload_dependencies)
            and not self._asset_load_tickets
            and self._particle_preload is None
            and not self._particle_texture_guids
        ):
            self._finish_resource_preflight()

    def _start_particle_preload(self) -> None:
        guids = [guid for guid, kind in self._resource_dependencies if kind == "ParticleGraph"]
        if not guids or self._native_engine is None or not self._native_engine.has_renderer:
            return
        from infernux.application import Application

        from infernux.lib import AssetRegistry
        from infernux.particle.artifact import ParticleArtifactError, ParticleArtifactRegistry

        database = AssetRegistry.instance().get_asset_database()
        if Application.is_editor():
            sources = tuple((path, guid) for guid in guids if (path := database.get_path_from_guid(guid)))
            if sources:
                self._particle_preload = ParticleArtifactRegistry.begin_scene_preload(sources, database.project_root)
            return

        textures = set()
        for guid in guids:
            artifact = ParticleArtifactRegistry.get(guid=guid) or ParticleArtifactRegistry.load_runtime_reference(guid=guid)
            if artifact is None:
                raise ParticleArtifactError(f"Scene references a ParticleGraph without a cooked artifact: {guid}")
            _, declared_textures = ParticleArtifactRegistry.scene_render_dependencies(artifact)
            textures.update(declared_textures)
        self._particle_texture_guids = tuple(sorted(guid for guid in textures if database.get_path_from_guid(guid)))

    def _poll_particle_preload(self, *, admit: bool) -> bool:
        future = self._particle_preload
        if future is None:
            return True
        if not future.done():
            return False
        self._particle_preload = None
        from infernux.core.asset_load_reporting import report_asset_load_error
        from infernux.lib import AssetRegistry

        errors, shaders, textures = future.result()
        for path, reason in errors:
            report_asset_load_error(path, f"Particle artifact compile failed: {path}: {reason}")
        database = AssetRegistry.instance().get_asset_database()
        self._particle_texture_guids = tuple(guid for guid in textures if database.get_path_from_guid(guid))
        shader_dependencies = {
            (guid, "Shader")
            for shader in shaders
            if (path := database.find_shader_path_by_id(shader, "fragment"))
            and (guid := database.get_guid_from_path(path))
        }
        new_dependencies = shader_dependencies.difference(self._resource_dependencies)
        if new_dependencies:
            additions = tuple(sorted(new_dependencies))
            self._resource_dependencies += additions
            # This extends the immutable load plan; it does not supersede any
            # asset revision or the linked programs prepared from its materials.
            pending = self._pending_preload_dependencies[self._preload_schedule_cursor:]
            self._pending_preload_dependencies = additions + pending
            self._preload_schedule_cursor = 0
            has_renderer = bool(self._native_engine is not None and self._native_engine.has_renderer)
            self._schedule_pending_asset_preloads(bounded=not admit and has_renderer)
            return False
        return True

    def _finish_resource_preflight(self) -> None:
        self._phase_timings_ms["resources"] = (
            time.perf_counter() - self._resource_preflight_started
        ) * 1000.0
        self._resource_preflight_started = None
        self._state = SceneDocumentTransactionState.RESOURCES_READY

    def _poll_asset_preloads(self, *, admit: bool = False, publish_materials: bool = True) -> bool:
        """Publish completed worker payloads; return true once all are resident."""
        has_renderer = bool(self._native_engine is not None and self._native_engine.has_renderer)
        bounded = not admit and has_renderer
        if not self._schedule_pending_asset_preloads(bounded=bounded):
            return False
        all_ready = True
        if not publish_materials and not self._linked_shader_preload_started:
            all_ready = self._begin_linked_shader_preload(admit=admit)
        if self._asset_load_tickets:
            from infernux.lib import AssetLoadSuperseded, AssetRegistry, ResourceType

            registry = AssetRegistry.instance()
            if admit:
                try:
                    for ticket in self._asset_load_tickets:
                        if not ticket.complete:
                            ticket.wait()
                except AssetLoadSuperseded:
                    self._start_asset_preloads(prefer_published=admit)
                    return False
            deadline = None
            if bounded:
                deadline = time.perf_counter() + self._preflight_slice
            published = False
            shaders_ready = True
            for ticket in self._asset_load_tickets:
                if not publish_materials and ticket.resource_type == ResourceType.Material:
                    continue
                if ticket.committed:
                    if not registry.is_loaded(ticket.guid):
                        self._start_asset_preloads(prefer_published=admit)
                        return False
                    continue
                # Shader tickets precede materials. Independent resources can
                # publish while another worker is still decoding its payload.
                if ticket.resource_type == ResourceType.Material and not shaders_ready:
                    continue
                # An asset publishes atomically. Committed tickets preserve
                # progress when another publication needs the next frame.
                if published and deadline is not None and time.perf_counter() >= deadline:
                    return False
                try:
                    if ticket.complete and registry.try_commit_asset_load(ticket):
                        published = True
                    else:
                        all_ready = False
                        if ticket.resource_type == ResourceType.Shader:
                            shaders_ready = False
                except AssetLoadSuperseded:
                    self._start_asset_preloads(prefer_published=admit)
                    return False
                except Exception as exc:
                    if ticket.resource_type == ResourceType.Shader:
                        from infernux.core.asset_load_reporting import report_asset_load_error

                        # This revision has a terminal diagnostic. Other tickets can
                        # keep the transaction polling until their workers finish.
                        self._asset_load_tickets = [other for other in self._asset_load_tickets if other is not ticket]
                        path = registry.get_asset_database().get_path_from_guid(ticket.guid)
                        report_asset_load_error(path, f"Particle shader preload failed: {path}: {exc}")
                        continue
                    raise RuntimeError(
                        "asset preload commit failed for "
                        f"{ticket.resource_type}:{ticket.guid}: {exc}"
                    ) from exc
        return all_ready

    def _begin_linked_shader_preload(self, *, admit: bool) -> bool:
        # Compilation reads the prepared material payload. Audio, meshes and
        # unrelated asset publications can finish while the compiler runs.
        begin = getattr(self._native_engine, "begin_prepare_linked_shader_programs", None)
        if callable(begin):
            from infernux.lib import AssetLoadSuperseded, ResourceType

            material_guids = [guid for guid, kind in self._resource_dependencies if kind == "Material"]
            material_tickets = [
                ticket for ticket in self._asset_load_tickets
                if ticket.resource_type == ResourceType.Material and not ticket.committed
            ]
            try:
                for ticket in material_tickets:
                    if not ticket.complete:
                        if not admit:
                            return False
                        ticket.wait()
                self._linked_shader_ticket = (
                    begin(material_guids, material_tickets=material_tickets)
                    if material_tickets else begin(material_guids)
                )
            except AssetLoadSuperseded:
                self._start_asset_preloads(prefer_published=admit)
                return False
        self._linked_shader_preload_started = True
        return True

    def _poll_linked_shader_preload(self, *, bounded: bool = False) -> bool:
        ticket = self._linked_shader_ticket
        if ticket is not None:
            if not ticket.committed:
                commit = getattr(
                    self._native_engine, "try_commit_linked_shader_programs", None
                )
                if not callable(commit):
                    return False
                started = time.perf_counter()
                try:
                    if bounded:
                        # Each publication is atomic. Keep the existing time
                        # slice while returning to input between ready items.
                        deadline = time.perf_counter() + self._preflight_slice
                        while True:
                            committed = commit(ticket, 1)
                            if (committed or not ticket.complete or ticket.superseded
                                    or time.perf_counter() >= deadline):
                                break
                    else:
                        committed = commit(ticket)
                except TypeError:
                    committed = commit(ticket)
                finally:
                    elapsed = (time.perf_counter() - started) * 1000.0
                    timings = self._phase_timings_ms
                    timings["shader_publication"] = timings.get("shader_publication", 0.0) + elapsed
                    timings["shader_publication_max_poll"] = max(
                        timings.get("shader_publication_max_poll", 0.0), elapsed)
                if not committed:
                    if ticket.superseded:
                        # A source/import/reference changed during preparation.
                        # Discard that immutable result and prepare the current
                        # revision on the next poll, through the same main path.
                        self._start_asset_preloads(prefer_published=self._native_engine.has_renderer)
                    return False
                self._linked_shader_ticket = None
            else:
                self._linked_shader_ticket = None
        return True

    def _rollback_after_commit(self, cause: BaseException) -> None:
        self._state = SceneDocumentTransactionState.ROLLING_BACK
        if self._prepared_graph is not None:
            self._prepared_graph.discard()
            self._prepared_graph = None
        try:
            if self._commit_token is None or not self._commit_token.is_active:
                raise SceneDocumentTransactionError("retained native world is unavailable")
            if not self._commit_token.rollback():
                raise SceneDocumentTransactionError("retained native world rollback was rejected")
            self._commit_token = None
            self._rebuild_python_registries()
            self._native_committed = False
            self._rolled_back = True
        except Exception as rollback_exc:
            self._rollback_error = str(rollback_exc) or type(rollback_exc).__name__
            failure = SceneDocumentTransactionError(
                f"scene publish failed ({cause}); rollback also failed ({self._rollback_error})"
            )
            failure.__cause__ = rollback_exc
            self._fail(failure)
            return
        self._fail(cause)

    def start(self, *, preload_modules: tuple[str, ...] = ()) -> "SceneDocumentTransaction":
        self._require_owner_thread()
        if self._state is not SceneDocumentTransactionState.CREATED:
            raise RuntimeError(f"cannot start transaction in state {self.status}")
        self._preload_modules = iter(dict.fromkeys(preload_modules))
        if self._path is None:
            self._state = SceneDocumentTransactionState.DOCUMENT_READY
        else:
            self._ticket = _schedule_scene_document_read(resolved_path(self._path))
            self._state = SceneDocumentTransactionState.READING
        return self

    def _collect_document_dependencies(self) -> tuple[tuple[str, str], ...]:
        native_dependencies = getattr(self._document, "_resource_dependencies", None)
        dependencies = (
            native_dependencies() if callable(native_dependencies)
            else _collect_scene_resource_dependencies(self._document)
        )
        return tuple((str(guid), str(resource_type)) for guid, resource_type in dependencies)

    def poll(self, *, admit_assets: bool = False, wait_for_physics: bool = False) -> bool:
        """Advance at most one transaction phase; return whether it is terminal."""
        self._require_owner_thread()
        if self._state is SceneDocumentTransactionState.CREATED:
            raise RuntimeError("transaction must be started before polling")
        if self.is_complete:
            return True

        try:
            if self._model_meshes and not self._native_committed:
                from infernux.lib import AssetRegistry

                registry = AssetRegistry.instance()
                if any(
                    registry.get_asset_version(guid) != version or not registry.is_loaded(guid)
                    for guid, version, _ in self._model_meshes
                ):
                    self._discard_python_preflight()
                    self._document = self._model_source_document
                    self._resource_preflight_started = time.perf_counter()
                    self._start_model_preflight(admit=admit_assets)
                    return False

            if (self._state in (SceneDocumentTransactionState.PREFLIGHTING,
                                SceneDocumentTransactionState.READY_TO_COMMIT)
                    and self._python_preflight_revision is not None):
                from infernux.components.registry import get_component_registration_revision

                if self._python_preflight_revision != get_component_registration_revision():
                    self._discard_python_preflight()
                    self._state = SceneDocumentTransactionState.RESOURCES_READY
                    return False

            if self._state is SceneDocumentTransactionState.READING:
                assert self._ticket is not None
                if not self._ticket.is_complete:
                    return False
                if self._ticket.status == "cancelled":
                    self._state = SceneDocumentTransactionState.CANCELLED
                    return True
                if not self._ticket.is_ready:
                    self._fail(self._ticket.error or "scene document read failed")
                    return True
                take_snapshot = getattr(self._ticket, "_take_snapshot", None)
                document = take_snapshot() if callable(take_snapshot) else self._ticket._take_document()
                try:
                    self._file_state = self._ticket.file_state
                except AttributeError:
                    # Older precompiled Web hosts do not expose the optional
                    # file-state metadata.  Player scene loading does not use
                    # it; native/editor hosts remain strict about the ABI.
                    if os.environ.get("INFERNUX_WEB_RUNTIME") != "1" and os.sys.platform != "emscripten":
                        raise
                    self._file_state = None
                is_snapshot = callable(getattr(document, "_python_component_records", None))
                if not isinstance(document, dict) and not is_snapshot:
                    self._fail("native scene reader returned a non-object document")
                    return True
                self._document = document
                self._state = SceneDocumentTransactionState.DOCUMENT_READY
                return False

            if self._state is SceneDocumentTransactionState.DOCUMENT_READY:
                assert self._document is not None
                if self._path is not None and not self._physics_programs_started:
                    self.prepare_background_programs()
                    if self.is_complete:
                        return True
                if self._resource_preflight_started is None:
                    self._resource_preflight_started = time.perf_counter()
                    self._document_dependencies = self._collect_document_dependencies()
                database = self._asset_database
                if getattr(database, "refresh_pending", False) and any(
                    not database.get_path_from_guid(guid) for guid, _ in self._document_dependencies
                ):
                    # An unpublished catalog revision has no mapping yet. Do
                    # not filter its references out of the scene's load plan.
                    if not admit_assets:
                        return False
                    database.complete_pending_refresh()
                has_mesh_deps = any(kind == "Mesh" for _, kind in self._document_dependencies)
                has_model_candidates = False
                if has_mesh_deps:
                    model_check = getattr(self._document, "_has_model_reconciliation_candidates", None)
                    has_model_candidates = bool(model_check()) if callable(model_check) else isinstance(self._document, dict)
                if has_model_candidates:
                    self._model_source_document = self._document
                    self._start_model_preflight(admit=admit_assets)
                else:
                    self._resource_dependencies = self._document_dependencies
                    self._start_resource_preflight(admit=admit_assets)
                return False

            if self._state is SceneDocumentTransactionState.MESH_PREFLIGHTING:
                bounded_preflight = not admit_assets and bool(getattr(self._native_engine, "has_renderer", False))
                if not self._poll_asset_preloads(admit=admit_assets):
                    return False
                if not getattr(self, "_model_document_prepared", False):
                    started = time.perf_counter()
                    try:
                        ready = self._prepare_model_document(bounded=bounded_preflight)
                    finally:
                        elapsed = (time.perf_counter() - started) * 1000.0
                        timings = self._phase_timings_ms
                        timings["model_preflight"] = timings.get("model_preflight", 0.0) + elapsed
                        timings["model_preflight_max_poll"] = max(
                            timings.get("model_preflight_max_poll", 0.0), elapsed)
                    if not ready:
                        return False
                    self._model_document_prepared = True
                    if bounded_preflight:
                        return False
                if self._document_reconciliation_count:
                    doc_deps = getattr(self._document, "_resource_dependencies", None)
                    dependencies = (
                        tuple((str(guid), str(kind)) for guid, kind in doc_deps())
                        if callable(doc_deps)
                        else _collect_scene_resource_dependencies(self._document)
                    )
                else:
                    dependencies = self._document_dependencies
                self._resource_dependencies = tuple(
                    (str(guid), str(kind)) for guid, kind in dependencies if str(kind) != "Mesh"
                )
                self._start_resource_preflight(admit=admit_assets)
                return False

            if self._state is SceneDocumentTransactionState.RESOURCE_PREFLIGHTING:
                bounded_preflight = not admit_assets and bool(getattr(self._native_engine, "has_renderer", False))
                # Particle compilation can reveal shader inputs while the
                # other assets are still preparing. Admit those dependencies
                # now so they share the same preparation window.
                particles_ready = self._poll_particle_preload(admit=admit_assets)
                if (not self._poll_asset_preloads(admit=admit_assets, publish_materials=False)
                        or not self._poll_linked_shader_preload(bounded=bounded_preflight)
                        or not self._poll_asset_preloads(admit=admit_assets)):
                    return False
                textures_ready = (
                    not self._particle_texture_guids
                    or self._native_engine._prepare_scene_material_textures(self._particle_texture_guids, admit_assets)
                )
                if not particles_ready or not textures_ready:
                    return False
                queue_material_assets = getattr(self._native_engine, "_queue_scene_material_assets", None)
                if queue_material_assets is not None and self._native_engine.has_renderer:
                    material_guids = [
                        guid for guid, kind in self._resource_dependencies if kind == "Material"
                    ]
                    q_cursor = int(getattr(self, "_material_queue_cursor", 0))
                    if bounded_preflight and material_guids:
                        if q_cursor < len(material_guids):
                            deadline = time.perf_counter() + self._preflight_slice
                            while q_cursor < len(material_guids):
                                batch = material_guids[q_cursor : q_cursor + 16]
                                queue_material_assets(batch)
                                q_cursor += len(batch)
                                self._material_queue_cursor = q_cursor
                                if q_cursor < len(material_guids) and time.perf_counter() >= deadline:
                                    return False
                    elif q_cursor < len(material_guids):
                        queue_material_assets(material_guids[q_cursor:])
                        self._material_queue_cursor = len(material_guids)
                self._finish_resource_preflight()
                return False

            if self._state is SceneDocumentTransactionState.RESOURCES_READY:
                assert self._document is not None
                self._state = SceneDocumentTransactionState.PREFLIGHTING

            if self._state is SceneDocumentTransactionState.PREFLIGHTING:
                # Only a genuinely changed script schema needs the editor's
                # atomic publication boundary. An unchanged disk Scene uses
                # the same detached, bounded preparation as other loads.
                bounded = (not admit_assets and bool(getattr(self._native_engine, "has_renderer", False))
                           and not self._atomic_script_preflight)
                self._poll_python_preflight(bounded=bounded)
                return False

            if self._state is SceneDocumentTransactionState.READY_TO_COMMIT:
                from infernux.engine.component_restore import publish_prepared_scene_python_components

                assert self._document is not None
                assert self._prepared_graph is not None
                self._state = SceneDocumentTransactionState.COMMITTING
                if self._before_commit is not None:
                    phase_started = time.perf_counter()
                    self._before_commit()
                    self._phase_timings_ms["before_commit"] = (time.perf_counter() - phase_started) * 1000.0
                native_commit = getattr(
                    self._scene, "_commit_play_mode_snapshot_retaining_world", None
                )
                if callable(getattr(self._document, "_python_component_records", None)) and callable(
                    native_commit
                ):
                    phase_started = time.perf_counter()
                    self._commit_token = native_commit(self._document)
                else:
                    phase_started = time.perf_counter()
                    self._commit_token = self._scene._commit_document_retaining_world(self._document)
                self._phase_timings_ms["native_commit"] = (
                    time.perf_counter() - phase_started
                ) * 1000.0
                if self._commit_token is None:
                    self._fail("native scene document commit was rejected")
                    return True
                self._native_committed = True
                phase_started = time.perf_counter()
                object_id_remap = getattr(self._commit_token, "object_id_remap", None)
                if object_id_remap is None and os.environ.get("INFERNUX_WEB_RUNTIME") != "1" and os.sys.platform != "emscripten":
                    raise AttributeError("native scene commit token object_id_remap is unavailable")
                publish_prepared_scene_python_components(
                    self._scene,
                    self._prepared_graph,
                    clear_registries=self._clear_registries,
                    object_id_map=(dict(object_id_remap) if object_id_remap is not None else None),
                    component_id_map=(dict(self._commit_token.component_id_remap)
                                      if object_id_remap is not None else None),
                )
                # The replacement was registered while its prepared graph was
                # attached. Reattach the other resident Scenes without binding
                # the replacement a second time.
                self._reconcile_resident_python_registries()
                self._phase_timings_ms["python_publish"] = (
                    time.perf_counter() - phase_started
                ) * 1000.0
                self._prepared_graph = None
                if self._after_publish is not None:
                    phase_started = time.perf_counter()
                    self._after_publish()
                    self._phase_timings_ms["after_publish"] = (
                        time.perf_counter() - phase_started
                    ) * 1000.0

            if self._state in (SceneDocumentTransactionState.COMMITTING,
                               SceneDocumentTransactionState.GPU_PREPARING):
                if not wait_for_physics and not self._commit_token.try_prepare_physics():
                    self._state = SceneDocumentTransactionState.GPU_PREPARING
                    return False
                phase_started = time.perf_counter()
                from infernux.components.particle_system import ParticleSystem
                from infernux.components.ref_wrappers import retiring_scene_references

                ParticleSystem._begin_native_publication_batch()
                try:
                    with retiring_scene_references(self._scene.world_id):
                        self._commit_token.finalize()
                    ParticleSystem._end_native_publication_batch(commit=True)
                except Exception:
                    ParticleSystem._end_native_publication_batch(commit=False)
                    raise
                self._phase_timings_ms["finalize"] = (
                    time.perf_counter() - phase_started
                ) * 1000.0
                self._commit_token = None
                self._native_committed = False
                self._release_preloads()
                self._state = SceneDocumentTransactionState.COMPLETED
                return True

            raise RuntimeError(f"invalid transaction state {self.status}")
        except Exception as exc:
            failure_phase = self.status
            if self._native_committed:
                self._rollback_after_commit(exc)
            else:
                self._fail(exc)
            self._error = f"{failure_phase}: {self._error}"
            return True

    def cancel(self) -> bool:
        """Cancel an uncommitted scene or roll back retained physics preparation."""
        self._require_owner_thread()
        if self.is_complete or self._state is SceneDocumentTransactionState.COMMITTING:
            return False
        if self._state is SceneDocumentTransactionState.GPU_PREPARING:
            self._rollback_after_commit(SceneDocumentTransactionError("scene physics preparation cancelled"))
            if not self._rolled_back:
                return False
            self._failure_exception = None
            self._error = ""
            self._state = SceneDocumentTransactionState.CANCELLED
            return True
        if self._ticket is not None:
            self._ticket.cancel()
        self._discard_python_preflight()
        self._state = SceneDocumentTransactionState.CANCELLED
        self._release_preloads()
        return True

    def run_to_completion(
        self, *, raise_on_failure: bool = True, on_tick: Optional[Callable[[], None]] = None
    ) -> bool:
        """Run all phases synchronously on the owner thread."""
        self._require_owner_thread()
        if self._state is SceneDocumentTransactionState.CREATED:
            self.start()
        elif self._state in (SceneDocumentTransactionState.MESH_PREFLIGHTING,
                             SceneDocumentTransactionState.RESOURCE_PREFLIGHTING):
            # Synchronous admission takes over the existing tickets. Only
            # meshes still to be requested need the published-mesh preference.
            self._preload_prefer_published = True
        while not self.poll(admit_assets=True, wait_for_physics=True):
            inline_jobs = _pump_inline_jobs(64)
            if on_tick is not None:
                on_tick()
            if self._state in (SceneDocumentTransactionState.READING,
                               SceneDocumentTransactionState.MESH_PREFLIGHTING,
                               SceneDocumentTransactionState.RESOURCE_PREFLIGHTING) and inline_jobs == 0:
                time.sleep(0.001)
        if raise_on_failure and self._state is SceneDocumentTransactionState.FAILED:
            if self._failure_exception is not None:
                raise self._failure_exception
            raise SceneDocumentTransactionError(self._error)
        return self.succeeded
