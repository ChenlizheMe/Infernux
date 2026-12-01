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
        self._before_commit = before_commit
        self._after_publish = after_publish
        self._owner_thread_id = threading.get_ident()
        self._state = SceneDocumentTransactionState.CREATED
        self._ticket: Optional[_SceneDocumentReadTicket] = None
        self._file_state = None
        self._asset_load_tickets: list[Any] = []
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
        self._python_preflight = None
        self._python_preflight_revision = None
        self._commit_token = None
        self._native_committed = False
        self._rolled_back = False
        self._rollback_error = ""
        self._error = ""
        self._failure_exception: Optional[BaseException] = None
        self._phase_timings_ms: dict[str, float] = {}
        self._document_reconciliation_count = 0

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
            for game_object in scene.get_all_objects():
                for component in game_object.get_py_components() or []:
                    component._set_game_object(game_object)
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
            if scene is self._scene:
                continue
            for game_object in scene.get_all_objects():
                for component in game_object.get_py_components() or []:
                    component._set_game_object(game_object)
                    component._refresh_native_handle()

    def _start_asset_preloads(self, *, prefer_published: bool = False) -> None:
        from infernux.lib import AssetRegistry

        self._reset_linked_shader_preload()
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
        tickets: list[Any] = []
        # Material publication consumes shader defaults. Publish the already
        # prepared shader tickets before Material asks the registry for them.
        dependencies = sorted(self._resource_dependencies, key=lambda dep: dep[1] != "Shader")
        for guid, resource_type in dependencies:
            schedule = begin_load.get(resource_type)
            if schedule is not None and asset_database.get_path_from_guid(guid):
                if prefer_published and resource_type == "Mesh":
                    tickets.append(schedule(guid, prefer_published=True))
                else:
                    tickets.append(schedule(guid))
        self._asset_load_tickets = tickets

    def _release_preloads(self) -> None:
        self._close_python_preflight()
        self._asset_load_tickets.clear()
        self._particle_texture_guids = ()
        if self._particle_preload is not None:
            self._particle_preload.cancel()
            self._particle_preload = None
        self._model_meshes.clear()
        self._model_source_document = None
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
                    self._python_preflight = _iter_preflight_scene_python_components(
                        self._document, asset_database=self._asset_database,
                        prefer_loaded_types=self._prefer_loaded_types,
                        allow_missing_scripts=self._allow_missing_scripts,
                    )
                steps = 0
                while True:
                    try:
                        next(self._python_preflight)
                    except StopIteration as completed:
                        self._prepared_graph = completed.value
                        self._python_preflight = None
                        self._state = SceneDocumentTransactionState.READY_TO_COMMIT
                        break
                    steps += 1
                    if bounded and (steps >= 16 or time.perf_counter() - started >= 0.001):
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

    def _start_model_preflight(self, *, admit: bool) -> None:
        self._state = SceneDocumentTransactionState.MESH_PREFLIGHTING
        self._resource_dependencies = tuple(
            dependency for dependency in self._document_dependencies if dependency[1] == "Mesh"
        )
        prefer_published = bool(admit or (self._native_engine is not None and self._native_engine.has_renderer))
        self._start_asset_preloads(prefer_published=prefer_published)
        self._model_meshes.clear()
        self._reset_linked_shader_preload()

    def _prepare_model_document(self) -> None:
        from infernux.engine.model_instance_sync import (
            reconcile_scene_document_model_instances,
            reconcile_scene_document_model_source_graphs,
        )
        from infernux.lib import AssetRegistry

        registry = AssetRegistry.instance()
        self._model_meshes = [
            (guid, registry.get_asset_version(guid), mesh)
            for guid, _ in self._resource_dependencies
            if (mesh := registry.get_mesh(guid)) is not None
        ]
        # Keep the original input for a new plan if a later import publishes
        # before the scene commits. The pins keep the selected data resident.
        source = self._model_source_document
        to_dict = getattr(source, "_to_dict", None)
        document = to_dict() if callable(to_dict) else copy.deepcopy(source)
        self._document_reconciliation_count = (
            reconcile_scene_document_model_instances(document, self._asset_database)
            + reconcile_scene_document_model_source_graphs(document, self._asset_database)
        )
        self._document = source if callable(to_dict) and not self._document_reconciliation_count else document

    def _start_resource_preflight(self, *, admit: bool) -> None:
        self._state = SceneDocumentTransactionState.RESOURCE_PREFLIGHTING
        self._particle_texture_guids = ()
        prefer_published = bool(admit or (self._native_engine is not None and self._native_engine.has_renderer))
        self._start_asset_preloads(prefer_published=prefer_published)
        self._start_particle_preload()
        if not self._asset_load_tickets and self._particle_preload is None and not self._particle_texture_guids:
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
            self._resource_dependencies += tuple(sorted(new_dependencies))
            self._start_asset_preloads(prefer_published=admit)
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
            if any(not ticket.complete for ticket in self._asset_load_tickets):
                return False
            deadline = None
            if not admit and self._native_engine is not None and self._native_engine.has_renderer:
                deadline = time.perf_counter() + 0.001
            published = False
            for ticket in self._asset_load_tickets:
                if not publish_materials and ticket.resource_type == ResourceType.Material:
                    continue
                if ticket.committed:
                    if not registry.is_loaded(ticket.guid):
                        self._start_asset_preloads(prefer_published=admit)
                        return False
                    continue
                # An asset publishes atomically. Committed tickets preserve
                # progress when another publication needs the next frame.
                if published and deadline is not None and time.perf_counter() >= deadline:
                    return False
                try:
                    if not registry.try_commit_asset_load(ticket):
                        return False
                    published = True
                except AssetLoadSuperseded:
                    self._start_asset_preloads(prefer_published=admit)
                    return False
                except Exception as exc:
                    if ticket.resource_type == ResourceType.Shader:
                        from infernux.core.asset_load_reporting import report_asset_load_error

                        path = registry.get_asset_database().get_path_from_guid(ticket.guid)
                        report_asset_load_error(path, f"Particle shader preload failed: {path}: {exc}")
                        continue
                    raise RuntimeError(
                        "asset preload commit failed for "
                        f"{ticket.resource_type}:{ticket.guid}: {exc}"
                    ) from exc
        return True

    def _poll_linked_shader_preload(self) -> bool:
        if not self._linked_shader_preload_started:
            self._linked_shader_preload_started = True
            begin = getattr(
                self._native_engine, "begin_prepare_linked_shader_programs", None
            )
            if callable(begin):
                from infernux.lib import AssetLoadSuperseded, ResourceType

                material_guids = [
                    guid
                    for guid, resource_type in self._resource_dependencies
                    if resource_type == "Material"
                ]
                material_tickets = [
                    ticket for ticket in self._asset_load_tickets
                    if ticket.resource_type == ResourceType.Material and not ticket.committed
                ]
                try:
                    self._linked_shader_ticket = (
                        begin(material_guids, material_tickets=material_tickets)
                        if material_tickets else begin(material_guids)
                    )
                except AssetLoadSuperseded:
                    self._start_asset_preloads(prefer_published=self._native_engine.has_renderer)
                    return False

        ticket = self._linked_shader_ticket
        if ticket is not None:
            if not ticket.committed:
                commit = getattr(
                    self._native_engine, "try_commit_linked_shader_programs", None
                )
                if not callable(commit) or not commit(ticket):
                    if ticket.superseded:
                        # A source/import/reference changed during preparation.
                        # Discard that immutable result and prepare the current
                        # revision on the next poll, through the same main path.
                        self._start_asset_preloads(prefer_published=self._native_engine.has_renderer)
                    return False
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

    def start(self) -> "SceneDocumentTransaction":
        self._require_owner_thread()
        if self._state is not SceneDocumentTransactionState.CREATED:
            raise RuntimeError(f"cannot start transaction in state {self.status}")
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
                if not self._poll_asset_preloads(admit=admit_assets):
                    return False
                self._prepare_model_document()
                dependencies = (
                    _collect_scene_resource_dependencies(self._document)
                    if self._document_reconciliation_count else self._document_dependencies
                )
                self._resource_dependencies = tuple(
                    (str(guid), str(kind)) for guid, kind in dependencies if str(kind) != "Mesh"
                )
                self._start_resource_preflight(admit=admit_assets)
                return False

            if self._state is SceneDocumentTransactionState.RESOURCE_PREFLIGHTING:
                if (not self._poll_asset_preloads(admit=admit_assets, publish_materials=False)
                        or not self._poll_linked_shader_preload()
                        or not self._poll_asset_preloads(admit=admit_assets)):
                    return False
                particles_ready = self._poll_particle_preload(admit=admit_assets)
                textures_ready = (
                    not self._particle_texture_guids
                    or self._native_engine._prepare_scene_material_textures(self._particle_texture_guids, admit_assets)
                )
                if not particles_ready or not textures_ready:
                    return False
                queue_material_assets = getattr(self._native_engine, "_queue_scene_material_assets", None)
                if queue_material_assets is not None and self._native_engine.has_renderer:
                    queue_material_assets([
                        guid for guid, kind in self._resource_dependencies if kind == "Material"
                    ])
                self._finish_resource_preflight()
                return False

            if self._state is SceneDocumentTransactionState.RESOURCES_READY:
                assert self._document is not None
                self._state = SceneDocumentTransactionState.PREFLIGHTING

            if self._state is SceneDocumentTransactionState.PREFLIGHTING:
                # The editor disk-script wrapper temporarily publishes schema
                # and commits it within one safe point. Keep that path atomic.
                bounded = (not admit_assets and bool(getattr(self._native_engine, "has_renderer", False))
                           and not (getattr(self, "_publish_disk_scripts", False) and self._path is not None))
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
            try:
                self._start_asset_preloads(prefer_published=True)
            except Exception as exc:
                self._fail(exc)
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
