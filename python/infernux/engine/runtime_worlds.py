"""Python state accompanying actual native RuntimeWorld identities.

The scene transaction owns creation. This module owns no clock, GPU host,
device, scene collection or alternate simulation loop.
"""
from __future__ import annotations

import builtins
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import time
import types
from collections import ChainMap
from collections.abc import Mapping
from dataclasses import dataclass

from infernux.application import Application


@dataclass(frozen=True)
class RuntimeSceneSource:
    name: str
    snapshot: object
    was_active: bool
    scene: object


def capture_runtime_sources():
    from infernux.lib import SceneManager
    manager = SceneManager.instance()
    active = manager.get_active_scene()
    return tuple(RuntimeSceneSource(scene.name, scene._capture_play_mode_snapshot(), scene is active, scene)
                 for scene in (manager.get_scene_at(index) for index in range(manager.scene_count)))


def current_world_runtime():
    engine = Application._current_engine()
    if engine is None:
        return None
    from infernux.lib import SceneManager
    manager = SceneManager.instance()
    identity = int(manager._current_runtime_world_id)
    # Native queries return zero when the caller has no World scope.
    if identity == 0 or identity == int(manager._authoring_runtime_world_id):
        return None
    return engine._world_runtimes[identity]


def component_world_id(component):
    native = getattr(component, '_cpp_component', None)
    # Resolve on the native side. Caching a world here would go stale when
    # moving an object between scenes or replacing its owner during reload.
    return native._runtime_world_id if native is not None else 0


def source_module_name(name):
    module = sys.modules.get(name)
    marker = getattr(module, '__infernux_source_name__', None)
    if marker is not None:
        return marker
    return name


def runtime_module_name(path, default):
    domain = current_world_runtime()
    return domain.modules.prefix + '.' + default if domain is not None else default


class HostModuleView(Mapping):
    """Shared interpreter modules, excluding source and foreign runtime realms."""

    def __init__(self, owner):
        self.owner = owner

    def __getitem__(self, name):
        module = sys.modules[name]
        if name == self.owner.prefix or name.startswith(self.owner.prefix + '.'):
            return module
        if name.startswith('_infernux_runtime_') or self.owner._path(name) is not None:
            raise KeyError(name)
        source = getattr(module, '__file__', None)
        if source and any(Path(source).resolve().is_relative_to(root) for root in self.owner.roots):
            raise KeyError(name)
        return module

    def __iter__(self):
        for name in tuple(sys.modules):
            try:
                self[name]
            except KeyError:
                continue
            yield name

    def __len__(self):
        return sum(1 for _name in self)


class ProjectModules:
    """Persistent private project import table, including helper dependency cycles."""

    def __init__(self, identity, serializable_catalog):
        from .project_context import get_project_script_roots
        self.identity = int(identity)
        self.serializable_catalog = serializable_catalog
        self.prefix = f'_infernux_runtime_{identity}'
        self.roots = tuple(Path(root).resolve() for root in get_project_script_roots())
        player_root = os.environ.get('_INFERNUX_PLAYER_VFS_PROJECT_ROOT')
        self._player_dirs = ({} if player_root and self.roots and
                             all(root.parent == Path(player_root) for root in self.roots) else None)
        self._player_host_imports = set()
        self.modules = {}
        self.specifications = {}
        self.published = []
        package = types.ModuleType(self.prefix)
        package.__path__ = []
        sys.modules[self.prefix] = package
        self.published.append(self.prefix)
        self.sys = types.ModuleType('sys')
        self.sys.__dict__.update(vars(sys))
        self.sys.modules = ChainMap(self.modules, HostModuleView(self))
        self.importlib = types.ModuleType('importlib')
        self.importlib.__dict__.update(vars(importlib))
        self.importlib.import_module = self.import_module

    def _directory(self, path):
        # Staged Player packages live in a generation-specific, immutable tree.
        # Scan each directory once rather than stat every suffix for every import.
        if path not in self._player_dirs:
            try:
                with os.scandir(path) as entries:
                    self._player_dirs[path] = {Path(e.name): e.is_dir() for e in entries
                                               if e.is_dir() or e.is_file()}
            except (FileNotFoundError, NotADirectoryError):
                self._player_dirs[path] = {}
            from .platform_player_bootstrap import mounted_script_files
            for name in mounted_script_files(path):
                self._player_dirs[path][Path(name)] = False
        return self._player_dirs[path]

    def _is_directory(self, path):
        if self._player_dirs is not None and path.parent in self._player_dirs:
            return self._player_dirs[path.parent].get(Path(path.name), False)
        return path.is_dir()

    def _path(self, name):
        # Packages/infernux is a vendor directory. The engine is shared across
        # Worlds, and installed scripts use their own package namespace.
        if name.partition('.')[0] == 'infernux':
            return None
        if name in self.specifications:
            return self.specifications[name]
        if name in self._player_host_imports:
            return None
        parts = name.split('.')
        relative = Path(*parts)
        roots = [(root, relative) for root in self.roots]
        for count in range(len(parts) - 1, 0, -1):
            parent = self.specifications.get('.'.join(parts[:count]))
            if parent is not None:
                root = parent if self._is_directory(parent) else parent.parent
                anchored = (root, Path(*parts[count:]))
                if not roots or root / anchored[1] != roots[0][0] / relative:
                    roots.insert(0, anchored)
                break
        for root, relative in roots:
            namespace = root / relative
            cached = self._player_dirs is not None and any(root.is_relative_to(p) for p in self.roots)
            if cached:
                directory = self._directory(namespace.parent)
                folder = directory.get(Path(namespace.name))
            else:
                folder = namespace.is_dir()
            if folder:
                for extension in ('.py', '.pyc'):
                    init = Path('__init__' + extension)
                    package = namespace / init
                    exists = self._directory(namespace).get(init) is False if cached else package.is_file()
                    if exists:
                        return package
            for extension in ('.py', '.pyc'):
                path = namespace.with_suffix(extension)
                exists = directory.get(Path(path.name)) is False if cached else path.is_file()
                if exists:
                    return path
            if folder:
                return namespace
        if name == 'random':
            return Path(importlib.util.find_spec(name).origin)
        # Only unqualified names search the immutable Player roots exclusively.
        # A submodule can also come from a mod directory registered by load_file.
        if self._player_dirs is not None and len(parts) == 1:
            self._player_host_imports.add(name)
        return None

    def load_file(self, name, path):
        path = Path(path).resolve()
        self.specifications[name] = path
        parent = name.rpartition('.')[0]
        directory = path.parent
        if path.stem == '__init__':
            directory = directory.parent
        while parent:
            package = next((directory / ('__init__' + extension) for extension in ('.py', '.pyc')
                            if (directory / ('__init__' + extension)).is_file()), directory)
            self.specifications.setdefault(parent, package)
            parent = parent.rpartition('.')[0]
            directory = directory.parent
        return self.load(name)

    def load(self, name, *, resolved=None):
        published = sys.modules.get(self.prefix + '.' + name)
        if published is not None:
            self.modules[name] = published
            return published
        if name in self.modules:
            return self.modules[name]
        path = resolved if resolved is not None else self._path(name)
        if path is None:
            return importlib.import_module(name)
        parent, _, child = name.rpartition('.')
        if parent:
            self.load(parent)
        qualified = self.prefix + '.' + name
        if self._is_directory(path):
            module = types.ModuleType(qualified)
            module.__package__ = qualified
            module.__path__ = [str(path)]
            module.__file__ = None
            code = None
            accepted_code = None
        else:
            package = path.stem == '__init__'
            spec = importlib.util.spec_from_file_location(qualified, str(path),
                submodule_search_locations=[str(path.parent)] if package else None)
            if spec is None or spec.loader is None:
                raise ImportError(f'cannot load project module: {path}')
            module = importlib.util.module_from_spec(spec)
            # The normal first-import/stage authority owns compilation and acceptance.
            # An existing accepted value never reads a changed disk file or its pyc.
            from .project_context import script_path_key
            from .script_source import prepare_module_code
            source_key = script_path_key(str(path))
            accepted_code = prepare_module_code(name, str(path), source_key=source_key)
            code = accepted_code.code
        module.__infernux_source_name__ = name
        module.__infernux_serializable_catalog__ = self.serializable_catalog
        self.modules[name] = module
        sys.modules[qualified] = module
        self.published.append(qualified)
        if parent:
            setattr(self.modules[parent], child, module)
        namespace = dict(vars(builtins))
        namespace['__import__'] = self._import
        module.__dict__['__builtins__'] = namespace
        try:
            if code is not None:
                from infernux.components.value_ownership import value_world
                with value_world(self.identity):
                    accepted_code.execute(vars(module))
                if any(path.is_relative_to(root) for root in self.roots):
                    from infernux.components.script_loader import _bind_reload_source_owner
                    # Mounted Player bytecode cannot be re-authored in this
                    # generation. Still retire its callbacks with the World.
                    if self._player_dirs is None or path.suffix != '.pyc':
                        from infernux.components.script_loader import (
                            _class_literal_defaults, _declared_class_literals, _remember_module_literals,
                        )
                        from .script_closure_reload import remember_closure_code
                        _class_literal_defaults.update(_declared_class_literals((module,)))
                        _remember_module_literals(module)
                        remember_closure_code(module, code)
                    _bind_reload_source_owner(str(path), qualified, module, source_key=source_key)
                if accepted_code is not None:
                    from .script_source import publish_module_code
                    module.__infernux_accepted_code__ = accepted_code
                    publish_module_code(str(path), accepted_code, source_key=source_key)
        except BaseException:
            del self.modules[name]
            sys.modules.pop(qualified, None)
            raise
        return module

    def import_module(self, name, package=None):
        if name.startswith('.'):
            package = self._canonical(package)
            name = importlib.util.resolve_name(name, package)
        return self.load(self._canonical(name))

    def _canonical(self, name):
        prefix = self.prefix + '.'
        return name[len(prefix):] if name.startswith(prefix) else name

    def _import(self, name, globals=None, locals=None, fromlist=(), level=0):
        if level:
            package = self._canonical(globals['__package__'])
            name = importlib.util.resolve_name('.' * level + name, package)
        else:
            name = self._canonical(name)
        if name == 'sys':
            return self.sys
        if name == 'importlib' or name.startswith('importlib.'):
            if name == 'importlib':
                return self.importlib
            module = importlib.import_module(name)
            root_child = name.split('.')[1]
            setattr(self.importlib, root_child, getattr(importlib, root_child))
            return module if fromlist else self.importlib
        # The world owns an accepted module until reload or retirement. Resolving
        # its source again probes every script root on each local import.
        resolved = None if name in self.modules else self._path(name)
        if resolved is None and name not in self.modules:
            return builtins.__import__(name, globals, locals, fromlist, 0)
        module = self.load(name, resolved=resolved)
        if fromlist:
            for child in fromlist:
                if child != '*' and not hasattr(module, child):
                    child_name = name + '.' + child
                    source = self._path(child_name)
                    if source is not None:
                        self.load(child_name, resolved=source)
            return module
        return self.load(name.split('.')[0])

    def close(self):
        from infernux.components.script_loader import _retire_reload_source_owner

        for name in tuple(sys.modules):
            if name == self.prefix or name.startswith(self.prefix + '.'):
                module = sys.modules.pop(name, None)
                source = vars(module).get('__file__') if module is not None else None
                if source:
                    _retire_reload_source_owner(source, module_name=name)
        self.modules.clear()
        self.specifications.clear()
        self._player_host_imports.clear()
        if self._player_dirs is not None:
            self._player_dirs.clear()
        self.published.clear()


def _prepare_world_components(identity, records):
    """Let the frame owner schedule large restores without leaking a World scope."""
    from infernux.lib import _Infernux
    from infernux.components.value_ownership import value_world

    try:
        while True:
            deadline = time.perf_counter() + .002
            with _Infernux._RuntimeWorldScope(identity), value_world(identity):
                try:
                    while True:
                        next(records)
                        if time.perf_counter() >= deadline:
                            break
                except StopIteration as done:
                    return done.value
            yield
    finally:
        # A cancelled cursor still owns all of its partially restored proxies.
        with _Infernux._RuntimeWorldScope(identity), value_world(identity):
            records.close()


class WorldRuntime:
    def __init__(self, identity):
        from infernux.components._component_lifecycle import RuntimeExecutionScheduler
        from .runtime_change_journal import RuntimeChangeJournal
        from infernux.components.registry import _author_type_registrations
        from infernux.components.serializable_object import _SHARED_SERIALIZABLE_REGISTRY
        self.identity = int(identity)
        self.initializing = True
        self.physics_plans = {}
        self.prepared_component_activation = ()
        self.physics_preparations = {}
        self.type_registrations = {key: value for key, value in _author_type_registrations.items()
                                   if not value.project_script}
        self.script_registrations = {}
        self.serializable_types = ChainMap({}, _SHARED_SERIALIZABLE_REGISTRY)
        self.journal = RuntimeChangeJournal()
        from infernux.scene import RuntimeSceneLoadState
        self.scene_loads = RuntimeSceneLoadState()
        self.data_assets = {}
        self.nn_random = None
        from .runtime_dispatch import initial_runtime_world_epoch
        self.epoch = initial_runtime_world_epoch(
            registration.component_type for registration in self.type_registrations.values()
            if registration.component_type is not None)
        from infernux.runtime_services import _author_update_callbacks
        self.updates = {phase: () for phase in _author_update_callbacks}
        from infernux.execution import ExecutionScope
        self.scope = ExecutionScope()
        self.scope._world_id = self.identity
        self.scheduler = RuntimeExecutionScheduler(name=f'world:{identity}', change_journal=self.journal,
                                                   native_bridge=True, world_id=self.identity,
                                                   runtime_updates=self.updates)
        self.modules = ProjectModules(self.identity, self.serializable_types.maps[0])

    def _note_physics_preparation(self, component, ticket):
        first = not self.physics_preparations
        self.physics_preparations[id(component)] = ticket
        if first:
            from infernux.lib import SceneManager
            SceneManager.instance()._set_runtime_physics_preparation_pending(self.identity, True)

    def _clear_physics_preparation(self, component, ticket):
        key = id(component)
        if key in self.physics_preparations and self.physics_preparations[key] is ticket:
            del self.physics_preparations[key]
            if not self.physics_preparations:
                from infernux.lib import SceneManager
                SceneManager.instance()._set_runtime_physics_preparation_pending(self.identity, False)

    def close(self):
        self.begin_retirement()
        from infernux.components._cds_bridge import retire_runtime_realm
        retire_runtime_realm(self.modules.prefix, self.epoch.descriptors)
        self.scheduler.unbind_native_bridge()
        self.scheduler.clear()
        self.modules.close()
        self.type_registrations.clear()
        self.script_registrations.clear()
        self.serializable_types.maps[0].clear()
        self.data_assets.clear()
        self.nn_random = None
        self.updates.clear()
        from .runtime_dispatch import RuntimeRevisionEpoch
        self.epoch = RuntimeRevisionEpoch(0, {})

    def begin_retirement(self):
        from infernux.physics.participant import _retire_component_physics
        self.scheduler._set_world_preparation_listener(None)
        for plan in tuple(self.physics_plans.values()):
            if plan._component is not None:
                _retire_component_physics(plan._component)
        self.physics_plans.clear()
        self.prepared_component_activation = ()
        if self.physics_preparations:
            self.physics_preparations.clear()
            from infernux.lib import SceneManager
            SceneManager.instance()._set_runtime_physics_preparation_pending(self.identity, False)
        self.initializing = False
        transaction = self.scene_loads._active_scene_transaction
        if transaction is not None and not transaction.is_complete:
            transaction.cancel()
        service = self.scene_loads._runtime_scene_service
        if service is not None:
            service.cancel_pending_load()
        self.scope.close()
        for registrations in tuple(self.updates.values()):
            for registration in registrations:
                registration.close()


class RuntimeWorldInitializationCancelled(Exception):
    """A lifecycle callback cancelled initialization without a preparation failure."""


class RuntimeWorldSession:
    """One immutable initial template; native owns identity, order and membership."""

    def __init__(self, engine, snapshots, *, scene_service=None, player_startup_records=None):
        from collections import deque
        from infernux.lib import SceneManager
        self.engine = engine
        self.snapshots = tuple(RuntimeSceneSource(item.name, item.snapshot, item.was_active, item.scene)
                               for item in snapshots)
        persistent = SceneManager.instance().get_runtime_persistent_scene()
        self.persistent_source = (RuntimeSceneSource(persistent.name, persistent._capture_play_mode_snapshot(),
                                                     False, persistent) if persistent is not None else None)
        self.sources = self.snapshots + ((self.persistent_source,) if self.persistent_source else ())
        # Template descriptors are gathered once for the entire Play, never from
        # live worlds. Each materialization still creates its own Python realm.
        self.descriptors = tuple(item.snapshot._python_only_descriptors() for item in self.sources)
        self.scene_service = scene_service
        self._player_startup_records = player_startup_records
        self._preparations = deque()
        self._component_activations = deque()
        self._held_scene_loads = {}
        self._early_scene_load_opportunity = None
        self._cpu_work_modules = {}
        # Authored Scene identity -> Play Mode runtime identity for every cloned
        # object and component. The Editor keeps its selection across the Play
        # boundary by translating through these tables.
        self.object_id_remap = {}
        self.component_id_remap = {}
        self._prefer_component_preparation = False
        self._early_clone_opportunity = None
        self.initial_handle = None
        self.closed = False
        if engine._runtime_world_session is not None:
            raise RuntimeError('an initial-world template is already installed')
        self.identity = int(SceneManager.instance()._begin_runtime_world_management_session())
        engine._runtime_world_session = self
        # The owner charges preparation quanta to its existing host allowance.
        # Callbacks never keep a closed session alive.
        import weakref
        reference = weakref.ref(self)
        from infernux.lib import _Infernux

        def describe():
            session = reference()
            return session._describe_preparations() if session is not None else _Infernux._FrameWorkFacts()

        def advance(gpu, token):
            session = reference()
            return session._advance_preparation(gpu, token) if session is not None else False

        self._source = engine._frame_work.add_source(None, describe, advance)

    def reserve(self):
        from infernux.lib import SceneManager
        if self.closed:
            raise RuntimeError('the Play session is closing')
        return SceneManager.instance()._reserve_runtime_world()

    def create(self, count=1):
        """Reserve the initial total before the first publication can call Awake."""
        if type(count) is not int or count < 1:
            raise ValueError('initial world count must be a positive integer')
        handles = tuple(self.reserve() for _ in range(count))
        self.initial_handle = handles[0]
        # Every world uses the same budgeted source/generator, including the first.
        for index, handle in enumerate(handles):
            self._preparations.append((handle, self._prepare(handle, start_play=bool(index))))
        self.pump()
        return int(self.initial_handle.id)

    def initialization_current(self, handle, *, started=False):
        """Check the captured owner after a user lifecycle callback returns."""
        if (self.closed or self.engine._runtime_world_session is not self
                or handle.state != 'ready' or handle.destroy_requested
                or self.engine._runtime_is_closing()):
            return False
        if started:
            from infernux.lib import SceneManager, _Infernux
            with _Infernux._RuntimeWorldScope(int(handle.id)):
                return SceneManager.instance().is_playing()
        return True

    def cancel_initialization(self, handle):
        from infernux.lib import SceneManager
        if handle.state not in {'preparing', 'ready', 'retiring'}:
            return
        handle.error = 'RuntimeWorld initialization was cancelled'
        handle.retirement_outcome = 'cancelled'
        if handle.state in {'preparing', 'ready'}:
            SceneManager.instance()._begin_runtime_world_retirement(handle.id)

    def request_create(self, handles):
        """Register an accepted batch in order, without materializing its graphs."""
        for handle in handles:
            if self.closed or handle.destroy_requested:
                self._cancel_reservation(handle, 'Play session closed' if self.closed else 'creation cancelled')
            else:
                self._preparations.append((handle, self._prepare(handle, start_play=True)))
        self.pump()

    def _cancel_reservation(self, handle, reason):
        from infernux.lib import SceneManager
        if handle.state == 'preparing':
            SceneManager.instance()._cancel_reserved_runtime_world(handle, 'cancelled', reason)

    def _prepare(self, handle, *, start_play):
        from infernux.lib import Physics, SceneManager, _Infernux
        from infernux.engine.component_restore import (
            _iter_prepare_python_component_records, _SnapshotNativeTypes, _SnapshotObjectIds, PreparedPythonComponentGraph,
            publish_prepared_scene_python_components,
        )
        manager = SceneManager.instance()
        identity = int(handle.id)
        tokens = []
        prepared = None
        materialized = False
        try:
            if self.closed or handle.destroy_requested:
                self._cancel_reservation(handle, 'creation cancelled')
                return
            manager._begin_reserved_runtime_world(handle)
            materialized = True
            domain = WorldRuntime(identity)
            self.engine._world_runtimes[identity] = domain
            from infernux.runtime_services import _invalidate_external_update_snapshot
            _invalidate_external_update_snapshot(self.engine)
            yield
            with _Infernux._RuntimeWorldScope(identity):
                snapshots = tuple(source.snapshot for source in self.sources)
                descriptors = [descriptor for scene_descriptors in self.descriptors for descriptor in scene_descriptors]
                records = _iter_prepare_python_component_records(
                    _SnapshotObjectIds(*snapshots), _SnapshotNativeTypes(*snapshots), descriptors,
                    self.engine.get_asset_database(), allow_missing_scripts=False)
            prepared = yield from _prepare_world_components(identity, records)
            yield
            scenes = []
            object_map, component_map = {}, {}
            for item in self.sources:
                with _Infernux._RuntimeWorldScope(identity):
                    scene = (manager._create_preparing_persistent_scene() if item is self.persistent_source
                             else manager.create_scene(item.name))
                    token = scene._commit_play_mode_snapshot_retaining_world(item.snapshot, new_instance_ids=True)
                    if token is None:
                        raise RuntimeError(f'cannot clone Scene {item.name}')
                    tokens.append(token)
                    scene_objects = token.object_id_remap
                    scene_components = token.component_id_remap
                    object_map.update(scene_objects)
                    component_map.update(scene_components)
                    self.object_id_remap.update(scene_objects)
                    self.component_id_remap.update(scene_components)
                    scenes.append(scene)
                    if item.was_active:
                        manager.set_active_scene(scene)
                yield
            with _Infernux._RuntimeWorldScope(identity):
                manager._remap_preparing_world_references(identity, component_map)
            yield
            attached = []
            cursor = 0
            for scene, descriptors in zip(scenes, self.descriptors):
                with _Infernux._RuntimeWorldScope(identity):
                    count = len(descriptors)
                    graph = PreparedPythonComponentGraph(prepared.components[cursor:cursor + count])
                    cursor += count
                    attached.extend(publish_prepared_scene_python_components(scene, graph,
                        clear_registries=False, object_id_map=object_map, component_id_map=component_map,
                        defer_lifecycle=True))
                yield
            with _Infernux._RuntimeWorldScope(identity):
                prepared.consume()
            # No yield retains a native scope. No partially attached graph is
            # publicly accessible; all proxies exist before deserialization hooks.
            for _target, instance, _native in attached:
                with _Infernux._RuntimeWorldScope(identity):
                    instance._call_on_after_deserialize()
                yield
            from infernux.physics.participant import _build_component_physics
            for _target, component, _native in attached:
                with _Infernux._RuntimeWorldScope(identity):
                    _build_component_physics(component)
                yield
            while True:
                with _Infernux._RuntimeWorldScope(identity):
                    ready = Physics._participants_ready()
                if ready and not domain.physics_preparations:
                    break
                if self.closed or handle.destroy_requested:
                    raise GeneratorExit
                yield False
            domain.prepared_component_activation = tuple(attached)
            with _Infernux._RuntimeWorldScope(identity):
                if self.scene_service is not None:
                    domain.scene_loads._runtime_scene_service = self.scene_service.clone_for_runtime(
                        {int(item.scene.world_id): scene for item, scene in zip(self.sources, scenes)})
                for token in tokens:
                    token.finalize()
                tokens.clear()
                domain.scheduler.bind_native_bridge(manager)
            if self._player_startup_records:
                from infernux.engine.startup_warmup import PlayerStartupWarmup

                # Model preparation can need the GPU even when it has no
                # project AOT kernel entry. Hooks inherit their world's owner.
                warmup = PlayerStartupWarmup(self._player_startup_records, scope=f"player-world-{identity}")
                try:
                    while True:
                        with _Infernux._RuntimeWorldScope(identity):
                            if warmup.pump():
                                break
                        yield False
                finally:
                    warmup.close()
            yield
            # Publication, Awake, and initial Start form one existing synchronous
            # lifecycle quantum. Commands issued inside them are always posted.
            if self.closed or handle.destroy_requested:
                raise GeneratorExit
            paused = self._is_paused()
            with _Infernux._RuntimeWorldScope(identity):
                if start_play:
                    self._release_component_activation(identity)
                if not manager._publish_runtime_world(identity):
                    handle.error = 'RuntimeWorld publication was cancelled'
                    handle.retirement_outcome = 'cancelled'
                    manager._begin_runtime_world_retirement(identity)
                    return
                if not self.initialization_current(handle):
                    self.cancel_initialization(handle)
                    return
                self.engine._track_runtime_world_scheduler(domain.scheduler)
                if start_play:
                    manager.play()
                    if not self.initialization_current(handle, started=True):
                        self.cancel_initialization(handle)
                        return
                    if paused:
                        manager.pause()
                    if self._player_startup_records is None:
                        from infernux.components.component import InxComponent
                        from infernux.engine.startup_warmup import run_component_warmups
                        from infernux.engine.project_context import get_project_root
                        run_component_warmups(
                            (component for values in InxComponent._active_instances.values() for component in values
                             if component_world_id(component) == identity),
                            scope='runtime-world', project_path=get_project_root(),
                            can_continue=lambda: self.initialization_current(handle, started=True))
                        if not self.initialization_current(handle, started=True):
                            self.cancel_initialization(handle)
                            return
            if handle.pending_primary:
                self.apply_primary(handle)
            if start_play:
                self.finish_initialization(identity)
        except BaseException as error:
            if materialized:
                with _Infernux._RuntimeWorldScope(identity):
                    for token in reversed(tokens):
                        token.rollback()
                    if prepared is not None:
                        prepared.discard()
                handle.error = ('creation cancelled' if isinstance(error, GeneratorExit) else str(error))
                handle.retirement_outcome = 'cancelled' if isinstance(error, GeneratorExit) else 'failed'
                manager._begin_runtime_world_retirement(identity)
            else:
                manager._cancel_reserved_runtime_world(handle, 'failed', str(error))
            if not isinstance(error, GeneratorExit):
                from infernux.debug import Debug
                Debug.log_error(f'World {identity} preparation failed: {handle.error}')
            if isinstance(error, GeneratorExit):
                raise

    def _is_paused(self):
        player = self.engine._player_runtime
        if player is not None:
            return player.is_paused
        manager = self.engine._play_mode_manager
        return manager is not None and manager.is_paused

    def finish_initialization(self, identity):
        """Prepare this world's assets after its own Start callbacks have finished."""
        self.engine._prepare_world_render_assets(identity)
        self.engine._world_runtimes[identity].initializing = False

    def apply_primary(self, handle):
        from infernux.lib import SceneManager
        if self.closed or handle.destroy_requested:
            return
        if handle.state == 'ready':
            SceneManager.instance()._set_primary_runtime_world(handle.id)

    def can_retire_world(self, handle):
        if handle.state == 'failed':
            from infernux.lib import SceneManager
            # A simulation failure retains its published graph. A failed
            # preparation can already be a terminal handle without a graph.
            return handle.id in SceneManager.instance()._runtime_world_ids
        return handle.state in {'preparing', 'ready'}

    def destroy(self, handle):
        from infernux.lib import SceneManager
        if self.closed or not self.can_retire_world(handle):
            return
        for candidate, preparation in tuple(self._preparations):
            if candidate.id == handle.id:
                self._preparations.remove((candidate, preparation))
                # Closing a suspended generator rolls back that world's staging
                # tokens and transitions it to retirement without touching peers.
                if handle.id in self.engine._world_runtimes:
                    preparation.close()
                else:
                    self._cancel_reservation(handle, 'creation cancelled')
                return
        if handle.state == 'preparing':
            self._cancel_reservation(handle, 'creation cancelled')
        else:
            SceneManager.instance()._begin_runtime_world_retirement(handle.id)

    def _describe_preparations(self):
        from infernux.lib import _Infernux
        work = self.engine._frame_work
        if not self._preparations and not self._component_activations:
            pending = not self.closed and bool(self._held_scene_loads)
            candidate = (_Infernux._FrameWorkCandidate(next(iter(self._held_scene_loads)), 0, True, False)
                         if pending and work.late else _Infernux._FrameWorkCandidate())
            return _Infernux._FrameWorkFacts(host=candidate, pending=pending)
        pending = not self.closed
        component_first = bool(self._component_activations) and (not self._preparations or self._prefer_component_preparation)
        identity = (self._component_activations[0][0] if component_first else
                    self._preparations[0][0].id if self._preparations else 0)
        # Give a clone one budgeted quantum before rendering can spend the late
        # allowance. Further preparation keeps its regular late service turn.
        early_clone = (bool(self._preparations) and not component_first and not work.late
                       and self._early_clone_opportunity != work.opportunity)
        candidate = (_Infernux._FrameWorkCandidate(identity, 0, True, early_clone)
                     if pending else _Infernux._FrameWorkCandidate())
        return _Infernux._FrameWorkFacts(host=candidate, pending=pending)

    def _advance_preparation(self, gpu, token):
        from infernux.engine.runtime_dispatch import assert_runtime_owner_thread, _assert_world_dispatch_safe_point
        assert_runtime_owner_thread()
        work = self.engine._frame_work
        if (self.closed or gpu or not work.active or not work.accepting
                or work.remaining(background=True) <= 0):
            return False
        if not self._preparations and not self._component_activations:
            if not work.late or token not in self._held_scene_loads:
                return False
            process_load = self._held_scene_loads.pop(token)
            domain = self.engine._world_runtimes.get(token)
            if domain is not None and domain.scene_loads._active_scene_hold_for_activation:
                from infernux.lib import _Infernux
                scheduler = domain.scheduler
                if scheduler._native_frame is not None or getattr(scheduler, '_active_frames', ()):
                    return True
                _assert_world_dispatch_safe_point(domain)
                domain.scene_loads._held_scene_last_service = work.opportunity
                with _Infernux._RuntimeWorldScope(token):
                    process_load()
            return True
        component_first = bool(self._component_activations) and (not self._preparations or self._prefer_component_preparation)
        self._prefer_component_preparation = not component_first
        if component_first:
            if not self._component_activations or self._component_activations[0][0] != token:
                return False
            identity, preparation = self._component_activations.popleft()
            domain = self.engine._world_runtimes.get(identity)
            from infernux.lib import SceneManager, _Infernux
            handle = SceneManager.instance()._get_runtime_world_handle(identity)
            if domain is None or handle is None or handle.state not in {'preparing', 'ready'}:
                preparation.cancel()
                return True
            with _Infernux._RuntimeWorldScope(identity):
                if preparation.requires_dispatch_safe_point:
                    _assert_world_dispatch_safe_point(domain)
                result = preparation.advance()
                if result is not True:
                    self._component_activations.append((identity, preparation))
                    return result is None
            return True
        if not self._preparations or self._preparations[0][0].id != token:
            return False
        handle, preparation = self._preparations[0]
        domain = self.engine._world_runtimes.get(int(handle.id))
        if domain is not None:
            _assert_world_dispatch_safe_point(domain)
        self._preparations.popleft()
        if not work.late:
            self._early_clone_opportunity = work.opportunity
        if handle.destroy_requested:
            if handle.id in self.engine._world_runtimes:
                preparation.close()
            else:
                self._cancel_reservation(handle, 'creation cancelled')
            return True
        # FrameWorkOwner accounts this complete synchronous quantum, then
        # chooses a peer source before it can choose our next world again.
        try:
            progress = next(preparation)
        except StopIteration:
            return True
        self._preparations.append((handle, preparation))
        return progress is not False

    def _release_component_activation(self, identity):
        from infernux.lib import _Infernux
        from infernux.physics.participant import _activate_components
        domain = self.engine._world_runtimes[int(identity)]
        with _Infernux._RuntimeWorldScope(int(identity)):
            _activate_components(domain.prepared_component_activation, activate=False)
        domain.prepared_component_activation = ()

    def release_initial_components(self):
        # Readiness is complete; release flags in the same quantum as first Play.
        self._release_component_activation(self.initial_handle.id)

    def defer_component_activation(self, identity, attached, *, build=False, rebuild=False):
        from infernux.physics.participant import _ComponentPreparation
        preparation = _ComponentPreparation(int(identity), attached, build=build, rebuild=rebuild)
        self._component_activations.append((int(identity), preparation))
        self.pump()

    def defer_participant_observation(self, identity, lease):
        # Reuse the finite preparation queue and its original Host source.
        from infernux.physics.participant import _ParticipantObservation
        self._component_activations.append((int(identity), _ParticipantObservation(lease)))
        self.pump()

    def defer_held_scene_load(self, identity, process_load):
        # Held transactions only prepare. Activation and graph mutation stay
        # at the pre-frame boundary, including when an earlier poll went late.
        identity = int(identity)
        state = self.engine._world_runtimes[identity].scene_loads
        opportunity = self.engine._frame_work.opportunity
        last_service = state._held_scene_last_service
        if last_service is None:
            state._held_scene_last_service = opportunity
        elif opportunity - last_service >= 8 and self._early_scene_load_opportunity != opportunity:
            # A renderer that spends all its late allowance can otherwise
            # starve a held transaction. Allow one preparation slice per host.
            from infernux.lib import _Infernux
            self._early_scene_load_opportunity = opportunity
            state._held_scene_last_service = opportunity
            self._held_scene_loads.pop(identity, None)
            with _Infernux._RuntimeWorldScope(identity):
                process_load()
            return
        self._held_scene_loads[identity] = process_load
        self.pump()

    def pump(self):
        """Advertise ready preparation to the existing Host work driver."""
        from infernux.engine.runtime_dispatch import assert_runtime_owner_thread
        assert_runtime_owner_thread()
        if not self.closed and (self._preparations or self._component_activations or self._held_scene_loads):
            self.engine._frame_work.wake(self._source)

    def close(self, *, defer_retirement=False):
        from infernux.lib import SceneManager
        if self.closed:
            return
        self.closed = True
        phases = {}
        phase_started = time.perf_counter()
        self.engine._frame_work.remove_source(self._source)
        manager = SceneManager.instance()
        for handle, preparation in self._preparations:
            if handle.id in self.engine._world_runtimes:
                preparation.close()
            else:
                self._cancel_reservation(handle, 'Play session closed')
        self._preparations.clear()
        for _identity, preparation in self._component_activations:
            preparation.cancel()
        self._component_activations.clear()
        self._held_scene_loads.clear()
        self._cpu_work_modules.clear()
        phases['cancel_preparations'] = (time.perf_counter() - phase_started) * 1000.0
        phase_started = time.perf_counter()
        published = set(manager._runtime_world_ids)
        for handle in manager._managed_runtime_world_handles:
            if handle.state == 'preparing':
                self._cancel_reservation(handle, 'Play session closed')
            elif handle.id in published:
                manager._begin_runtime_world_retirement(handle.id)
        phases['begin_world_retirement'] = (time.perf_counter() - phase_started) * 1000.0
        if not defer_retirement:
            phase_started = time.perf_counter()
            manager._collect_retired_runtime_worlds()
            phases['collect_retired_worlds'] = (time.perf_counter() - phase_started) * 1000.0
        manager._end_runtime_world_management_session()
        if self.engine._runtime_world_session is self:
            self.engine._runtime_world_session = None
        self.snapshots = self.sources = self.descriptors = ()
        self.persistent_source = self.scene_service = None
        return phases

class WorldScriptPublication:
    """Compose existing per-owner reload transactions under one source publication."""

    def __init__(self, transactions, *, deletion=False):
        self.transactions = tuple(transactions)
        self.deletion = deletion
        self.committed = False
        self.rolled_back = False
        self._result = 0 if deletion else {}

    @property
    def had_live_targets(self):
        return any(transaction.had_live_targets for _identity, transaction in self.transactions)

    @property
    def recovered_count(self):
        return sum(getattr(transaction, 'recovered_count', 0) for _identity, transaction in self.transactions)

    def commit(self):
        from contextlib import nullcontext
        from infernux.lib import _Infernux
        from infernux.engine.runtime_dispatch import assert_runtime_dispatch_safe_point
        if self.rolled_back:
            raise RuntimeError('script publication has been rolled back')
        if self.committed:
            return self._result
        # No owner's publication has started while a dispatch frame is pinned.
        # A rejected admission leaves this same batch available for retry.
        assert_runtime_dispatch_safe_point()
        try:
            for identity, transaction in self.transactions:
                scope = _Infernux._RuntimeWorldScope(identity) if identity is not None else nullcontext()
                with scope:
                    result = transaction.commit()
                    if self.deletion:
                        self._result += result
                    else:
                        self._result.update(result)
            self.committed = True
            return self._result
        except BaseException:
            self.rollback()
            raise

    def rollback(self):
        from contextlib import nullcontext
        from infernux.lib import _Infernux
        if self.rolled_back:
            return
        errors = []
        for identity, transaction in reversed(self.transactions):
            try:
                scope = _Infernux._RuntimeWorldScope(identity) if identity is not None else nullcontext()
                with scope:
                    transaction.rollback()
            except Exception as error:
                errors.append(error)
        self.committed = False
        self.rolled_back = True
        if errors:
            raise RuntimeError('failed to roll back World script publication') from errors[0]

    def finalize(self):
        from contextlib import nullcontext
        from infernux.lib import _Infernux
        for identity, transaction in self.transactions:
            scope = _Infernux._RuntimeWorldScope(identity) if identity is not None else nullcontext()
            with scope:
                finalize = getattr(transaction, 'finalize', None)
                if finalize is not None:
                    finalize()
