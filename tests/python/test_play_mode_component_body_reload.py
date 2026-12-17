from __future__ import annotations

import os
import sys
import textwrap
import importlib
from types import SimpleNamespace

import pytest

from infernux.components.component_identity import bind_asset_script_guid
from infernux.components._cds_bridge import _CDS_FLOAT32
from infernux.components.registry import (
    get_type,
    get_type_by_identity,
    publish_component_script_types,
    restore_component_script_registry,
    snapshot_component_script_registry,
)
from infernux.components.script_loader import (
    _clear_script_error,
    get_script_error_by_path,
    get_script_error_revision,
    load_all_components_from_file,
    set_script_error,
)
from infernux.components.fields import get_serialized_fields
import infernux.components.script_loader as script_loader
from infernux.engine.play_mode import PlayModeManager, PlayModeState
from infernux.engine.play_mode import ScriptReloadBatchInput
from infernux.engine.project_context import (
    get_project_root,
    get_script_module_name,
    set_project_root,
)


class _NativeDispatchProbe:
    def __init__(self) -> None:
        self.handle = object()
        # This identity-only probe is deliberately not attached to a Scene.
        # A native component reports that state through its owner property.
        self.game_object = None
        self.enabled = True


class _ScriptObject:
    def __init__(self, components) -> None:
        self.id = 1
        self._components = list(components)

    def get_py_components(self):
        return tuple(self._components)

    def replace_py_component(self, old_component, new_component):
        index = self._components.index(old_component)
        self._components[index] = new_component
        return new_component


class _AtomicScriptObject(_ScriptObject):
    def __init__(self, object_id, components, *, fail=False):
        super().__init__(components)
        self.id = object_id
        self.fail = fail

    def replace_py_component(self, old_component, new_component):
        if self.fail:
            raise RuntimeError("simulated replacement failure")
        try:
            index = self._components.index(old_component)
        except ValueError:
            return None
        self._components[index] = new_component
        return new_component


class _MultiScriptScene:
    def __init__(self, objects):
        self._objects = tuple(objects)

    def get_all_objects(self):
        return self._objects

    def find_by_id(self, object_id):
        return next((obj for obj in self._objects if obj.id == object_id), None)


class _ScriptScene:
    def __init__(self, components) -> None:
        self._objects = (_ScriptObject(components),)

    def get_all_objects(self):
        return self._objects

    def find_by_id(self, object_id):
        return next((obj for obj in self._objects if obj.id == object_id), None)


class _ScriptSceneManager:
    # The live class/native mirror under test belongs to the real author realm;
    # PLAYING/PAUSED here select reload policy, not a fabricated runtime graph.
    _runtime_world_ids = ()

    def __init__(self, scene) -> None:
        self._scene = scene

    @property
    def _authoring_runtime_world_id(self):
        from infernux.lib import SceneManager
        return SceneManager.instance()._authoring_runtime_world_id

    def get_active_scene(self):
        return self._scene


class _ScriptAssetDatabase:
    def __init__(self, path: str, guid: str) -> None:
        self._path = path
        self._guid = guid

    def get_guid_from_path(self, path: str) -> str:
        assert path == self._path
        return self._guid


def _author_reload_transaction(batch):
    """Inspect the real staged transaction inside this author-only publication."""
    from infernux.lib import SceneManager
    (identity, transaction), = batch.transaction.transactions
    assert identity == SceneManager.instance()._authoring_runtime_world_id
    return transaction


class _ScriptBatchAssetDatabase:
    def __init__(self, entries) -> None:
        self._entries = {
            os.path.normcase(os.path.abspath(path)): guid
            for path, guid in entries.items()
        }

    def get_guid_from_path(self, path: str) -> str:
        return self._entries.get(os.path.normcase(os.path.abspath(path)), "")


@pytest.fixture
def component_script(tmp_path):
    previous_root = get_project_root()
    project = tmp_path / "Project"
    assets = project / "Assets"
    assets.mkdir(parents=True)
    set_project_root(str(project))
    cleanups = []

    def create(
        name: str,
        source: str,
        guid: str = "",
        *,
        expect_components: bool = True,
    ):
        path = assets / name
        snapshot = snapshot_component_script_registry(str(path))
        module_name = get_script_module_name(str(path))
        assert module_name
        previous_module = sys.modules.get(module_name)
        path.write_text(textwrap.dedent(source), encoding="utf-8")
        classes = tuple(load_all_components_from_file(str(path), register=False))
        if expect_components:
            assert classes
            assert all(component_type.__module__ == module_name for component_type in classes)
            for component_type in classes:
                bind_asset_script_guid(component_type, guid)
            publish_component_script_types(str(path), classes)
        cleanups.append((str(path), snapshot, module_name, previous_module))
        return path, classes

    yield create

    for path, snapshot, module_name, previous_module in reversed(cleanups):
        _clear_script_error(path)
        restore_component_script_registry(path, snapshot)
        if previous_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous_module
    set_project_root(previous_root)


def _play_manager(monkeypatch, path, guid, components):
    manager = PlayModeManager()
    manager._state = PlayModeState.PLAYING
    manager.set_asset_database(_ScriptAssetDatabase(str(path.resolve()), guid))
    scene = _ScriptScene(components)
    monkeypatch.setattr(
        manager,
        "_get_scene_manager",
        lambda: _ScriptSceneManager(scene),
    )
    return manager


def _play_batch_manager(monkeypatch, entries, components):
    manager = PlayModeManager()
    manager._state = PlayModeState.PLAYING
    manager.set_asset_database(_ScriptBatchAssetDatabase(entries))
    scene = _ScriptScene(components)
    monkeypatch.setattr(
        manager,
        "_get_scene_manager",
        lambda: _ScriptSceneManager(scene),
    )
    return manager


def _edit_multi_object_manager(monkeypatch, path, guid, objects):
    manager = PlayModeManager()
    manager._state = PlayModeState.EDIT
    manager.set_asset_database(_ScriptAssetDatabase(str(path.resolve()), guid))
    scene = _MultiScriptScene(objects)
    monkeypatch.setattr(
        manager,
        "_get_scene_manager",
        lambda: _ScriptSceneManager(scene),
    )
    return manager, scene


def _overwrite_preserving_pyc_fingerprint(path, source: str) -> None:
    previous = path.stat()
    encoded = textwrap.dedent(source).encode("utf-8")
    assert len(encoded) <= previous.st_size
    encoded += b" " * (previous.st_size - len(encoded))
    path.write_bytes(encoded)
    os.utime(
        path,
        ns=(previous.st_atime_ns, previous.st_mtime_ns),
    )


def test_candidate_rebinding_preserves_container_type_factory_aliases_and_cycles():
    from collections import defaultdict
    from infernux.components.script_loader import ScriptReloadRejected, _replace_candidate_type_value

    class Candidate:
        pass

    class Live:
        pass

    original = defaultdict(list)
    shared = [Candidate]
    original.update(first=shared, alias=shared, cycle=original)
    replaced = _replace_candidate_type_value(original, {Candidate: Live}, {})
    assert isinstance(replaced, defaultdict) and replaced.default_factory is list
    assert replaced is not original and replaced["cycle"] is replaced
    assert replaced["first"] is replaced["alias"]
    assert replaced["first"] == [Live]
    assert original["cycle"] is original and original["first"] == [Candidate]
    neutral = {"items": [1]}
    assert _replace_candidate_type_value(neutral, {Candidate: Live}, {}) is neutral

    class SharedCopy(list):
        def __copy__(self):
            return self

    class WrongTypeCopy(dict):
        def __copy__(self):
            return dict(self)

    for container in (SharedCopy([Candidate]), WrongTypeCopy(candidate=Candidate)):
        with pytest.raises(ScriptReloadRejected, match="preserve its type and be independent"):
            _replace_candidate_type_value(container, {Candidate: Live}, {})


def test_body_patch_updates_dunder_methods_without_replacing_live_slot_descriptors():
    from infernux.components import InxComponent
    from infernux.components.script_loader import ScriptReloadRejected, patch_component_class_body

    class Live(InxComponent):
        _uses_component_data_store = False
        __slots__ = ("__cache__",)

        def __repr__(self):
            return self.__cache__ + ":before"

    class Candidate(InxComponent):
        _uses_component_data_store = False
        __slots__ = ("__cache__",)

        def __repr__(self):
            return self.__cache__ + ":after"

    component = Live()
    component.__cache__ = "preserved"
    slot = Live.__dict__["__cache__"]
    assert "__repr__" in patch_component_class_body(Live, Candidate)
    assert Live.__dict__["__cache__"] is slot
    assert repr(component) == "preserved:after"

    class ChangedLayout(InxComponent):
        _uses_component_data_store = False
        __slots__ = ("__different__",)

    with pytest.raises(ScriptReloadRejected, match="type structure.*restart required"):
        patch_component_class_body(Live, ChangedLayout)
    assert Live.__dict__["__cache__"] is slot
    assert repr(component) == "preserved:after"


@pytest.mark.parametrize("edit_mode", [False, True])
@pytest.mark.parametrize("rollback", [False, True])
@pytest.mark.parametrize("playing", [False, True])
def test_reload_publishes_edit_mode_flag_to_live_native_mirror(
    component_script, monkeypatch, scene, edit_mode, rollback, playing,
):
    from infernux.components._component_lifecycle import RuntimeExecutionScheduler
    from infernux.engine.candidate_import import CandidateImportTransaction

    source = '''
        import infernux as inx
        DECORATOR
        class EditModeReloadProbe(inx.InxComponent):
            marker: int = inx.serialized_field(default=41)
            def update(self, delta_time):
                self.marker += 1
    '''
    before = not edit_mode
    guid = f"edit-mode-reload-{edit_mode}-{rollback}-{playing}"
    path, (component_type,) = component_script(
        "EditModeReloadProbe.py",
        source.replace("DECORATOR", "@inx.execute_in_edit_mode" if before else ""),
        guid,
    )
    component = component_type()
    component._script_guid = guid
    owner = scene.create_game_object("EditModeReloadOwner")
    owner.add_py_component(component)
    component.marker = 73
    component_id = component.component_id
    native = component._cpp_component
    scheduler = RuntimeExecutionScheduler(name="edit-mode-reload")
    scheduler.register_component(component)
    manager = _play_manager(monkeypatch, path, guid, (component,))
    if not playing:
        manager._state = PlayModeState.EDIT
    path.write_text(textwrap.dedent(source.replace(
        "DECORATOR", "@inx.execute_in_edit_mode" if edit_mode else "",
    )), encoding="utf-8")

    with monkeypatch.context() as patch:
        if rollback:
            def reject(_transaction):
                raise RuntimeError("edit-mode module publication rejected")
            patch.setattr(CandidateImportTransaction, "commit", reject)
        result = manager.reload_components_from_script_result(str(path))
    assert result.success is not rollback, result.error
    if rollback:
        assert "edit-mode module publication rejected" in result.error
    expected = before if rollback else edit_mode
    assert component_type._execute_in_edit_mode_ is expected
    assert component._execute_in_edit_mode is expected
    assert component.component_id == component_id
    assert component._cpp_component is native
    assert component.marker == 73

    # The native refresh must republish its cached gate, rather than relying
    # only on a Python assignment made by the reload transaction.
    component._execute_in_edit_mode = None
    native.refresh_python_lifecycle_dispatch()
    assert component._execute_in_edit_mode is expected
    scheduler.begin_native_frame()
    try:
        scheduler.execute_native_editor_update(0.016)
    finally:
        scheduler.end_native_frame()
    assert component.marker == 73 + int(expected)


@pytest.mark.parametrize("edit_mode", [False, True])
@pytest.mark.parametrize("rollback", [False, True])
def test_direct_body_patch_updates_edit_mode_gate_and_rolls_it_back(
    component_script, monkeypatch, scene, edit_mode, rollback,
):
    from infernux.engine.runtime_dispatch import RuntimeDispatchPublication, current_runtime_epoch

    source = '''
        import infernux as inx
        DECORATOR
        class DirectEditModeProbe(inx.InxComponent):
            def update(self, delta_time): pass
    '''
    before = not edit_mode
    _, (component_type,) = component_script(
        "DirectEditModeProbe.py",
        source.replace("DECORATOR", "@inx.execute_in_edit_mode" if before else ""),
        "direct-edit-mode-target-guid",
    )
    _, (candidate_type,) = component_script(
        "DirectEditModeCandidate.py",
        source.replace("DECORATOR", "@inx.execute_in_edit_mode" if edit_mode else ""),
        "direct-edit-mode-candidate-guid",
    )
    component = component_type()
    scene.create_game_object("DirectEditModeOwner").add_py_component(component)
    native = component._cpp_component
    before_epoch = current_runtime_epoch()
    with monkeypatch.context() as patch:
        if rollback:
            def reject(_publication):
                raise RuntimeError("direct edit-mode publication rejected")
            patch.setattr(RuntimeDispatchPublication, "commit", reject)
            with pytest.raises(RuntimeError, match="direct edit-mode publication rejected"):
                script_loader.patch_component_class_body(component_type, candidate_type)
        else:
            script_loader.patch_component_class_body(component_type, candidate_type)
    expected = before if rollback else edit_mode
    assert component_type._execute_in_edit_mode_ is expected
    assert component._execute_in_edit_mode is expected
    if rollback:
        assert current_runtime_epoch() is before_epoch
    component._execute_in_edit_mode = None
    native.refresh_python_lifecycle_dispatch()
    assert component._execute_in_edit_mode is expected


@pytest.mark.parametrize("uses_cds", [False, True])
@pytest.mark.parametrize("body_edit", [False, True])
@pytest.mark.parametrize("reject_publication", [False, True])
def test_reload_rebinds_unchanged_field_types_to_published_declarations(
    component_script, monkeypatch, uses_cds, body_edit, reject_publication,
):
    source = '''
        from enum import Enum
        import infernux as inx

        class Mode(Enum):
            IDLE = 0
            CHASE = 1

        class Stats(inx.SerializableObject):
            health: int = inx.serialized_field(default=100)

        class TypedReloadProbe(inx.InxComponent):
            _uses_component_data_store = USES_CDS
            counter: int = inx.serialized_field(default=7)
            mode: Mode = inx.serialized_field(default=Mode.IDLE)
            modes: list[Mode] = inx.serialized_field(default=[])
            stats: Stats = inx.serialized_field(default_factory=Stats)
            members: list[Stats] = inx.serialized_field(default=[])

            def declarations(self):
                return Mode, Stats, "old"
    '''.replace("USES_CDS", str(uses_cds))
    guid = "unchanged-runtime-field-bindings-guid"
    path, (owner,) = component_script("TypedReloadProbe.py", source, guid)
    first, second = owner(), owner()
    old_mode, old_stats, _ = first.declarations()
    first.mode = old_mode.CHASE
    first.counter = 17
    first.modes = [old_mode.CHASE, old_mode.IDLE]
    first.stats.health = 88
    first.members = [old_stats(health=7), old_stats(health=9)]
    manager = _play_manager(monkeypatch, path, guid, (first, second))
    path.write_text(textwrap.dedent(source.replace('"old"', '"new"') if body_edit else source), encoding="utf-8")

    if reject_publication:
        from infernux.engine.candidate_import import CandidateImportTransaction
        from infernux.engine.runtime_dispatch import current_runtime_epoch

        original_values = (first.mode, first.modes, first.stats, first.members)
        original_slot = first._cds_slot
        original_class_id = first._cds_class_id
        original_module = sys.modules[owner.__module__]
        original_epoch = current_runtime_epoch()

        def reject(_transaction):
            raise RuntimeError("simulated module publication failure")

        with monkeypatch.context() as patch:
            patch.setattr(CandidateImportTransaction, "commit", reject)
            rejected = manager.reload_components_from_script_result(str(path))
        assert not rejected.success and "simulated module publication failure" in rejected.error
        assert current_runtime_epoch() is original_epoch
        assert first.declarations() == (old_mode, old_stats, "old")
        assert first.counter == 17 and second.counter == 7
        assert all(value is original for value, original in zip(
            (first.mode, first.modes, first.stats, first.members), original_values,
        ))
        assert first._cds_slot == original_slot and first._cds_class_id == original_class_id
        assert sys.modules[owner.__module__] is original_module
        assert get_serialized_fields(owner)["mode"].enum_type is old_mode
        assert get_serialized_fields(owner)["stats"].serializable_class is old_stats

    outcome = manager.reload_components_from_script_result(str(path))
    assert outcome.success and outcome.had_live_targets, outcome
    mode, stats, label = first.declarations()
    assert mode is not old_mode and stats is not old_stats
    assert label == ("new" if body_edit else "old")
    assert type(first) is owner and type(second) is owner
    assert first.counter == 17 and second.counter == 7
    assert type(first.mode) is mode and first.mode is mode.CHASE
    assert all(type(value) is mode for value in first.modes)
    assert [value.name for value in first.modes] == ["CHASE", "IDLE"]
    assert type(first.stats) is stats and first.stats.health == 88
    assert all(type(value) is stats for value in first.members)
    assert [value.health for value in first.members] == [7, 9]
    assert type(second.mode) is mode and second.mode is mode.IDLE
    assert type(second.stats) is stats and second.stats.health == 100
    assert second.modes == second.members == []
    assert first.modes is not second.modes and first.stats is not second.stats
    metadata = get_serialized_fields(owner)
    assert metadata["mode"].enum_type is metadata["modes"].enum_type is mode
    assert metadata["stats"].serializable_class is metadata["members"].element_class is stats


def test_play_body_reload_preserves_identity_state_and_uses_new_body(
    component_script,
    monkeypatch,
):
    guid = "play-body-identity-guid"
    path, (component_type,) = component_script(
        "BodyReloadProbe.py",
        """
        from infernux.components import InxComponent

        class BodyReloadProbe(InxComponent):
            _uses_component_data_store = False
            value: int = 1

            def awake(self):
                self.awake_count = getattr(self, "awake_count", 0) + 1

            def start(self):
                self.start_count = getattr(self, "start_count", 0) + 1

            def update(self, delta_time):
                self.phase = ("old", delta_time)

            def helper(self):
                return "old-helper"

            @property
            def label(self):
                return "old-property"

            @staticmethod
            def static_label():
                return "old-static"

            @classmethod
            def class_label(cls):
                return "old-class:" + cls.__name__
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    component.value = 41
    component.runtime_note = {"keep": True}
    component._call_awake()
    component._call_start()
    native = _NativeDispatchProbe()
    component._cpp_component = native
    component._native_handle = native.handle
    original_component_id = component.component_id
    original_handle = component._native_handle
    holder = SimpleNamespace(component=component)
    manager = _play_manager(monkeypatch, path, guid, (component,))

    _overwrite_preserving_pyc_fingerprint(path, """
        from infernux.components import InxComponent

        class BodyReloadProbe(InxComponent):
            _uses_component_data_store = False
            value: int = 1

            def awake(self):
                self.awake_count = getattr(self, "awake_count", 0) + 1

            def start(self):
                self.start_count = getattr(self, "start_count", 0) + 1

            def update(self, delta_time):
                self.phase = ("new", delta_time)

            def helper(self):
                return "new-helper"

            @property
            def label(self):
                return "new-property"

            @staticmethod
            def static_label():
                return "new-static"

            @classmethod
            def class_label(cls):
                return "new-class:" + cls.__name__
    """)

    assert manager.reload_components_from_script_result(str(path)).reloaded_count == 1
    assert holder.component is component
    assert type(component) is component_type
    assert component.component_id == original_component_id
    assert component._cpp_component is native
    assert component._native_handle is original_handle
    assert component.value == 41
    assert component.runtime_note == {"keep": True}
    assert component.awake_count == 1
    assert component.start_count == 1
    assert component._awake_called is True
    assert component._has_started is True

    from infernux.components._component_lifecycle import RuntimeExecutionScheduler
    scheduler = RuntimeExecutionScheduler(world_id=0)
    owner = manager._get_scene_manager().get_active_scene().get_all_objects()[0]
    monkeypatch.setattr(component, "_game_object", owner)
    scheduler.register_component(component)
    try:
        scheduler.execute_phase("update", 0.25)
    finally:
        scheduler.unregister_component(component)
    assert component.phase == ("new", 0.25)
    assert component.helper() == "new-helper"
    assert component.label == "new-property"
    assert component.static_label() == "new-static"
    assert component.class_label() == "new-class:BodyReloadProbe"


def test_schema_reload_preserves_live_cds_values_and_uses_new_field_default(
    component_script,
    monkeypatch,
):
    """Schema publication must not turn authored values into range minima."""
    guid = "schema-value-preservation-guid"
    path, (component_type,) = component_script(
        "SchemaValuePreservationProbe.py",
        """
        from infernux.components import InxComponent, serialized_field

        class SchemaValuePreservationProbe(InxComponent):
            engine_force: float = serialized_field(
                default=6200.0, range=(0.0, 10000.0)
            )
            cruise_speed: float = serialized_field(
                default=12.5, range=(2.0, 40.0)
            )
            buoyancy_per_point: float = serialized_field(
                default=3100.0, range=(500.0, 8000.0)
            )
            playback: float = serialized_field(
                default=0.78, range=(0.0, 2.0)
            )
            controls_enabled: bool = serialized_field(default=True)

            def marker(self):
                return "old"
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    component.engine_force = 7111.0
    component.cruise_speed = 18.25
    component.buoyancy_per_point = 4321.0
    component.playback = 0.78
    saved_playback = component.playback
    assert saved_playback == pytest.approx(0.78)
    assert component_type.playback._cds_type_code == _CDS_FLOAT32
    component.controls_enabled = False
    manager = _play_manager(monkeypatch, path, guid, (component,))

    candidate = textwrap.dedent(
        """
        from infernux.components import InxComponent, serialized_field

        class SchemaValuePreservationProbe(InxComponent):
            engine_force: float = serialized_field(
                default=6200.0, range=(0.0, 10000.0)
            )
            cruise_speed: float = serialized_field(
                default=12.5, range=(2.0, 40.0)
            )
            buoyancy_per_point: float = serialized_field(
                default=3100.0, range=(500.0, 8000.0)
            )
            playback: float = serialized_field(
                default=0.78, range=(0.0, 2.0)
            )
            controls_enabled: bool = serialized_field(default=True)
            new_tuning: float = serialized_field(
                default=7.5, range=(3.0, 20.0)
            )

            def marker(self):
                return "new"
        """
    ).encode("utf-8")
    path.write_bytes(candidate)

    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(path), guid, candidate),
    ))
    outcome = manager.commit_script_reload_batch(batch)
    manager.finalize_script_reload_batch(batch)

    assert outcome.success is True
    assert component.marker() == "new"
    assert component.engine_force == 7111.0
    assert component.cruise_speed == 18.25
    assert component.buoyancy_per_point == 4321.0
    assert component.playback == saved_playback
    assert component.controls_enabled is False
    assert component.new_tuning == 7.5


@pytest.mark.parametrize("rollback", [False, True])
@pytest.mark.parametrize("existing_layout", [False, True])
def test_inherited_field_schema_reload_keeps_declarations_and_native_values(
    component_script, monkeypatch, rollback, existing_layout,
):
    from infernux.batch import batch_read
    from infernux import lib
    from infernux.components._cds_bridge import get_class_info, publish_class
    from infernux.components._component_registration import candidate_component_registration_scope

    base_path, (base_type,) = component_script(
        "InheritedStorageBase.py",
        """
        from infernux.components import InxComponent
        class InheritedStorageBase(InxComponent):
            speed: float = 2.0
        """,
        "inherited-storage-base-guid",
    )
    base_module = get_script_module_name(str(base_path))
    source = (
        f"from {base_module} import InheritedStorageBase\n"
        "class InheritedStorageChild(InheritedStorageBase):\n"
        "    count: int = 3\n"
    )
    guid = f"inherited-storage-child-{rollback}-{existing_layout}-guid"
    path, (child_type,) = component_script("InheritedStorageChild.py", source, guid)
    parent, child = base_type(), child_type()
    parent.speed, child.speed = 11.0, 23.0
    child._script_guid = guid
    previous_layout = previous_slot = None
    if existing_layout:
        # An earlier owner can still hold this layout in the same process.
        # A new migration must not write candidate values into its live slots.
        with candidate_component_registration_scope():
            known_type = type(child_type.__name__, (base_type,), {
                "__module__": child_type.__module__,
                "__annotations__": {"count": int, "tuning": float},
                "count": 3, "tuning": 7.5,
            })
        bind_asset_script_guid(known_type, guid, register=False)
        previous_layout = publish_class(known_type)
        previous_slot = lib._cds_alloc(previous_layout)
        previous_field = known_type.speed._cds_field_id
        assert known_type.speed._cds_type_code == _CDS_FLOAT32
        lib._cds_set(previous_layout, previous_field, previous_slot, _CDS_FLOAT32, 71.0)
    manager = _play_manager(monkeypatch, path, guid, (child,))
    candidate = (source + "    tuning: float = 7.5\n").encode("utf-8")
    path.write_bytes(candidate)
    batch = None
    closed = False
    try:
        batch = manager.prepare_script_reload_batch((
            ScriptReloadBatchInput(str(path), guid, candidate),
        ))
        assert child.speed == batch_read([child], "speed")[0] == 23.0
        outcome = manager.commit_script_reload_batch(batch)
        assert outcome.success
        assert child.speed == batch_read([child], "speed")[0] == 23.0
        assert child.tuning == 7.5
        assert parent.speed == batch_read([parent], "speed")[0] == 11.0
        assert set(child_type._serialized_fields_) == {"count", "tuning"}
        assert set(get_class_info(child_type)[1]) == {"speed", "count", "tuning"}
        if existing_layout:
            assert child._cds_class_id != previous_layout
            assert lib._cds_get(previous_layout, previous_field, previous_slot, _CDS_FLOAT32) == 71.0
        if rollback:
            manager.rollback_script_reload_batch(batch)
            closed = True
            assert set(child_type._serialized_fields_) == {"count"}
            assert not hasattr(child, "tuning")
        else:
            manager.finalize_script_reload_batch(batch)
            closed = True
        assert child.speed == batch_read([child], "speed")[0] == 23.0
        assert parent.speed == batch_read([parent], "speed")[0] == 11.0
        if existing_layout:
            assert lib._cds_get(previous_layout, previous_field, previous_slot, _CDS_FLOAT32) == 71.0
    finally:
        if batch is not None and not closed:
            manager.rollback_script_reload_batch(batch)
        parent._call_on_destroy()
        child._call_on_destroy()
        if previous_slot is not None:
            lib._cds_free(previous_layout, previous_slot)


@pytest.mark.parametrize("rollback", [False, True])
def test_stable_field_id_rename_reloads_native_slots_and_can_rollback(
    component_script, monkeypatch, rollback,
):
    from infernux import lib
    from infernux.batch import batch_read
    from infernux.components.fields import get_field_schema
    from infernux.engine.runtime_dispatch import current_runtime_epoch, ensure_runtime_dispatch_types

    source = (
        "from infernux.components import InxComponent, serialized_field\n"
        "class IdentityReload(InxComponent):\n"
        "    speed = serialized_field(2.0, field_id='movement')\n"
    )
    guid = f"identity-reload-{rollback}-guid"
    path, (component_type,) = component_script("IdentityReload.py", source, guid)
    component = component_type()
    component._script_guid = guid
    component.speed = 8.0
    original_schema = get_field_schema(component_type, "speed")
    original_id, original_slot = component._cds_class_id, component._cds_slot
    field_index = component_type.speed._cds_field_id
    manager = _play_manager(monkeypatch, path, guid, (component,))
    saved_play_fields = manager._serialize_py_component(component)
    ensure_runtime_dispatch_types((component_type,))
    previous_epoch = current_runtime_epoch()
    candidate = source.replace("speed =", "velocity =").encode("utf-8")
    path.write_bytes(candidate)
    batch = None
    closed = False
    try:
        batch = manager.prepare_script_reload_batch((
            ScriptReloadBatchInput(str(path), guid, candidate),
        ))
        assert component.speed == 8.0
        assert not hasattr(component_type, "velocity")
        outcome = manager.commit_script_reload_batch(batch)
        assert outcome.success, outcome.error
        assert component.velocity == batch_read([component], "velocity")[0] == 8.0
        component.velocity = 99.0
        manager._apply_py_component_state(component, saved_play_fields)
        assert component.velocity == batch_read([component], "velocity")[0] == 8.0
        assert not hasattr(component_type, "speed")
        assert get_field_schema(component_type, "velocity").attributes["field_id"] == "movement"
        assert original_schema.property_path.endswith(".speed")
        assert previous_epoch.descriptor_for(component_type) is not None
        assert lib._cds_get(original_id, field_index, original_slot, _CDS_FLOAT32) == 8.0
        if rollback:
            manager.rollback_script_reload_batch(batch)
            closed = True
            assert component._cds_class_id == original_id
            assert component._cds_slot == original_slot
            assert component.speed == batch_read([component], "speed")[0] == 8.0
            assert not hasattr(component_type, "velocity")
            assert get_field_schema(component_type, "speed").attributes["field_id"] == "movement"
        else:
            manager.finalize_script_reload_batch(batch)
            closed = True
            component.velocity = 9.0
            assert batch_read([component], "velocity")[0] == 9.0
            assert lib._cds_get(original_id, field_index, original_slot, _CDS_FLOAT32) == 8.0
    finally:
        if batch is not None and not closed:
            manager.rollback_script_reload_batch(batch)
        component._call_on_destroy()


def test_undo_after_schema_name_swap_follows_stable_field_ids(component_script, monkeypatch, scene):
    from infernux.engine.undo import ComponentFieldDeltaCommand, SetPropertyCommand

    source = (
        "from infernux.components import InxComponent, serialized_field\n"
        "class SwapUndoProbe(InxComponent):\n"
        "    speed = serialized_field(2.0, field_id='movement')\n"
        "    delay = serialized_field(4.0, field_id='timing')\n"
    )
    guid = "field-name-swap-undo"
    path, (component_type,) = component_script("SwapUndoProbe.py", source, guid)
    component = scene.create_game_object("Swap Undo Probe").add_component(component_type)
    movement = SetPropertyCommand(component, "speed", 2.0, 8.0)
    timing = ComponentFieldDeltaCommand(component, "delay", 4.0, 16.0, field_kind="python_field")
    movement.execute()
    timing.execute()
    candidate = source.replace("    speed =", "    marker =").replace("    delay =", "    speed =")
    candidate = candidate.replace("    marker =", "    delay =").encode("utf-8")
    path.write_bytes(candidate)
    manager = _play_manager(monkeypatch, path, guid, (component,))
    batch = manager.prepare_script_reload_batch((ScriptReloadBatchInput(str(path), guid, candidate),))
    outcome = manager.commit_script_reload_batch(batch)
    assert outcome.success, outcome.error
    manager.finalize_script_reload_batch(batch)

    assert (component.speed, component.delay) == (16.0, 8.0)
    timing.undo()
    assert (component.speed, component.delay) == (4.0, 8.0)
    movement.undo()
    assert (component.speed, component.delay) == (4.0, 2.0)
    movement.redo()
    timing.redo()
    assert (component.speed, component.delay) == (16.0, 8.0)


def test_epoch_moves_overlapping_column_renames_from_one_generation():
    from infernux.engine.reload.epoch_transaction import (
        EpochReloadTransaction, clear_column_gpu_authoritative,
        get_gpu_authoritative_column, mark_column_gpu_authoritative,
    )

    class Columns:
        pass

    speed, delay = object(), object()
    mark_column_gpu_authoritative(Columns, "speed", speed)
    mark_column_gpu_authoritative(Columns, "delay", delay)
    try:
        tx = EpochReloadTransaction()
        tx.stage_field_renames(Columns, {"speed": "delay", "delay": "speed"})
        tx.commit()
        assert get_gpu_authoritative_column(Columns, "speed") is delay
        assert get_gpu_authoritative_column(Columns, "delay") is speed
        tx.rollback()
        assert get_gpu_authoritative_column(Columns, "speed") is speed
        assert get_gpu_authoritative_column(Columns, "delay") is delay
    finally:
        clear_column_gpu_authoritative(Columns)


@pytest.mark.parametrize("rollback", [False, True])
def test_range_reload_publishes_normalized_native_values_atomically(
    component_script, monkeypatch, rollback,
):
    from infernux import lib
    from infernux.batch import batch_read
    from infernux.components.fields import get_field_schema
    from infernux.engine.runtime_dispatch import current_runtime_epoch, ensure_runtime_dispatch_types

    source = (
        "from infernux.components import InxComponent, serialized_field\n"
        "class RangeReload(InxComponent):\n"
        "    value: float = serialized_field(default=2.0, range=(0.0, 10.0))\n"
    )
    guid = f"range-reload-{rollback}-guid"
    path, (component_type,) = component_script("RangeReload.py", source, guid)
    component = component_type()
    component._script_guid = guid
    component.value = 8.0
    original_schema = get_field_schema(component_type, "value")
    assert original_schema.attributes["range"] == (0.0, 10.0)
    original_id, original_slot = component._cds_class_id, component._cds_slot
    field_id = component_type.value._cds_field_id
    manager = _play_manager(monkeypatch, path, guid, (component,))
    ensure_runtime_dispatch_types((component_type,))
    previous_epoch = current_runtime_epoch()
    assert previous_epoch.descriptor_for(component_type) is not None
    candidate = source.replace("10.0", "5.0").encode("utf-8")
    path.write_bytes(candidate)
    batch = None
    closed = False
    try:
        batch = manager.prepare_script_reload_batch((
            ScriptReloadBatchInput(str(path), guid, candidate),
        ))
        assert component.value == 8.0
        outcome = manager.commit_script_reload_batch(batch)
        assert outcome.success, outcome.error
        assert component.value == batch_read([component], "value")[0] == 5.0
        assert get_field_schema(component_type, "value").attributes["range"] == (0.0, 5.0)
        assert original_schema.attributes["range"] == (0.0, 10.0)
        assert component._cds_class_id != original_id
        assert lib._cds_get(original_id, field_id, original_slot, _CDS_FLOAT32) == 8.0
        if rollback:
            manager.rollback_script_reload_batch(batch)
            closed = True
            assert component._cds_class_id == original_id
            assert component._cds_slot == original_slot
            assert component.value == batch_read([component], "value")[0] == 8.0
            assert get_field_schema(component_type, "value").attributes["range"] == (0.0, 10.0)
        else:
            manager.finalize_script_reload_batch(batch)
            closed = True
            # Even an unchanged numeric shape gets a private generation when
            # its constraints change. The previous epoch still owns its data.
            assert previous_epoch.descriptor_for(component_type) is not None
            assert lib._cds_get(original_id, field_id, original_slot, _CDS_FLOAT32) == 8.0
            component.value = 9.0
            assert component.value == batch_read([component], "value")[0] == 5.0
    finally:
        if batch is not None and not closed:
            manager.rollback_script_reload_batch(batch)
        component._call_on_destroy()


def test_repeated_schema_edits_can_return_to_an_earlier_numeric_layout(
    component_script, monkeypatch,
):
    from infernux.batch import batch_read

    source = (
        "from infernux.components import InxComponent\n"
        "class RepeatedLayout(InxComponent):\n"
        "    value: float = 2.0\n"
    )
    guid = "repeated-live-layout-guid"
    path, (component_type,) = component_script("RepeatedLayout.py", source, guid)
    component = component_type()
    component._script_guid = guid
    component.value = 19.0
    manager = _play_manager(monkeypatch, path, guid, (component,))
    try:
        for index in range(8):
            expanded = index % 2 == 0
            candidate = (source + ("    extra: int = 5\n" if expanded else "")).encode("utf-8")
            path.write_bytes(candidate)
            batch = manager.prepare_script_reload_batch((
                ScriptReloadBatchInput(str(path), guid, candidate),
            ))
            closed = False
            try:
                outcome = manager.commit_script_reload_batch(batch)
                assert outcome.success, outcome.error
                assert type(component) is component_type
                assert component.value == batch_read([component], "value")[0] == 19.0 + index
                assert hasattr(component, "extra") == expanded
                if expanded:
                    assert component.extra == 5
                manager.finalize_script_reload_batch(batch)
                closed = True
            finally:
                if not closed:
                    manager.rollback_script_reload_batch(batch)
            component.value += 1.0
    finally:
        component._call_on_destroy()


def test_schema_reload_preserves_live_python_descriptor_values_without_cds(
    component_script,
    monkeypatch,
):
    guid = "schema-python-value-preservation-guid"
    path, (component_type,) = component_script(
        "SchemaPythonValuePreservationProbe.py",
        """
        from infernux.components import InxComponent, serialized_field

        class SchemaPythonValuePreservationProbe(InxComponent):
            _uses_component_data_store = False
            intensity: float = serialized_field(
                default=6.5, range=(1.0, 20.0)
            )

            def marker(self):
                return "old"
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    component.intensity = 13.25
    manager = _play_manager(monkeypatch, path, guid, (component,))

    candidate = textwrap.dedent(
        """
        from infernux.components import InxComponent, serialized_field

        class SchemaPythonValuePreservationProbe(InxComponent):
            _uses_component_data_store = False
            intensity: float = serialized_field(
                default=6.5, range=(1.0, 20.0)
            )
            new_intensity: float = serialized_field(
                default=8.25, range=(4.0, 20.0)
            )

            def marker(self):
                return "new"
        """
    ).encode("utf-8")
    path.write_bytes(candidate)

    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(path), guid, candidate),
    ))
    outcome = manager.commit_script_reload_batch(batch)
    manager.finalize_script_reload_batch(batch)

    assert outcome.success is True
    assert component.marker() == "new"
    assert component.intensity == 13.25
    assert component.new_intensity == 8.25


def test_schema_reload_refreshes_serialized_metadata_after_add_and_remove(
    component_script,
    monkeypatch,
):
    guid = "schema-metadata-refresh-guid"
    path, (component_type,) = component_script(
        "SchemaMetadataRefreshProbe.py",
        """
        from infernux.components import InxComponent

        class SchemaMetadataRefreshProbe(InxComponent):
            retained: int = 1
            removed: float = 2.0
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    manager = _play_manager(monkeypatch, path, guid, (component,))

    assert tuple(get_serialized_fields(component_type)) == ("retained", "removed")

    added_source = textwrap.dedent(
        """
        from infernux.components import InxComponent

        class SchemaMetadataRefreshProbe(InxComponent):
            retained: int = 1
            added: bool = True
        """
    ).encode("utf-8")
    path.write_bytes(added_source)
    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(path), guid, added_source),
    ))
    assert manager.commit_script_reload_batch(batch).success is True
    manager.finalize_script_reload_batch(batch)

    assert tuple(get_serialized_fields(component_type)) == ("retained", "added")
    assert "removed" not in component_type.__dict__

    removed_source = textwrap.dedent(
        """
        from infernux.components import InxComponent

        class SchemaMetadataRefreshProbe(InxComponent):
            retained: int = 1
        """
    ).encode("utf-8")
    path.write_bytes(removed_source)
    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(path), guid, removed_source),
    ))
    assert manager.commit_script_reload_batch(batch).success is True
    manager.finalize_script_reload_batch(batch)

    assert tuple(get_serialized_fields(component_type)) == ("retained",)
    assert "added" not in component_type.__dict__


def test_play_body_reload_supports_multiple_types(component_script, monkeypatch):
    guid = "play-body-multiple-guid"
    path, classes = component_script(
        "MultipleBodyReload.py",
        """
        from infernux.components import InxComponent

        class MultiReloadAlpha(InxComponent):
            _uses_component_data_store = False
            value: int = 1
            def helper(self): return "alpha-old"

        class MultiReloadBeta(InxComponent):
            _uses_component_data_store = False
            value: int = 2
            def helper(self): return "beta-old"
        """,
        guid,
    )
    by_name = {component_type.__name__: component_type for component_type in classes}
    alpha = by_name["MultiReloadAlpha"]()
    beta = by_name["MultiReloadBeta"]()
    for component in (alpha, beta):
        component._script_guid = guid
    manager = _play_manager(monkeypatch, path, guid, (alpha, beta))

    _overwrite_preserving_pyc_fingerprint(path, """
        from infernux.components import InxComponent

        class MultiReloadAlpha(InxComponent):
            _uses_component_data_store = False
            value: int = 1
            def helper(self): return "alpha-new"

        class MultiReloadBeta(InxComponent):
            _uses_component_data_store = False
            value: int = 2
            def helper(self): return "beta-new"
    """)

    assert manager.reload_components_from_script_result(str(path)).reloaded_count == 2
    assert alpha.helper() == "alpha-new"
    assert beta.helper() == "beta-new"


def test_batch_body_reload_commits_two_scripts_without_recreating_lifecycle_state(
    component_script,
    monkeypatch,
):
    first_guid = "batch-first-guid"
    second_guid = "batch-second-guid"
    first_path, (first_type,) = component_script(
        "BatchFirst.py",
        """
        from infernux.components import InxComponent

        class BatchFirst(InxComponent):
            _uses_component_data_store = False
            def awake(self):
                self.awake_count = getattr(self, "awake_count", 0) + 1
            def start(self):
                self.start_count = getattr(self, "start_count", 0) + 1
            def helper(self): return "first-old"
        """,
        first_guid,
    )
    second_path, (second_type,) = component_script(
        "BatchSecond.py",
        """
        from infernux.components import InxComponent

        class BatchSecond(InxComponent):
            _uses_component_data_store = False
            def awake(self):
                self.awake_count = getattr(self, "awake_count", 0) + 1
            def start(self):
                self.start_count = getattr(self, "start_count", 0) + 1
            def helper(self): return "second-old"
        """,
        second_guid,
    )
    first = first_type()
    second = second_type()
    for component, guid in ((first, first_guid), (second, second_guid)):
        component._script_guid = guid
        component._call_awake()
        component._call_start()
    first_native = _NativeDispatchProbe()
    second_native = _NativeDispatchProbe()
    first._cpp_component = first_native
    second._cpp_component = second_native
    first_id, second_id = first.component_id, second.component_id
    first_module_name = get_script_module_name(str(first_path))
    second_module_name = get_script_module_name(str(second_path))
    first_module = sys.modules[first_module_name]
    second_module = sys.modules[second_module_name]
    manager = _play_batch_manager(
        monkeypatch,
        {str(first_path): first_guid, str(second_path): second_guid},
        (first, second),
    )

    first_source = textwrap.dedent("""
        from infernux.components import InxComponent
        class BatchFirst(InxComponent):
            _uses_component_data_store = False
            def awake(self):
                self.awake_count = getattr(self, "awake_count", 0) + 1
            def start(self):
                self.start_count = getattr(self, "start_count", 0) + 1
            def helper(self): return "first-new"
    """).encode("utf-8")
    second_source = textwrap.dedent("""
        from infernux.components import InxComponent
        class BatchSecond(InxComponent):
            _uses_component_data_store = False
            def awake(self):
                self.awake_count = getattr(self, "awake_count", 0) + 1
            def start(self):
                self.start_count = getattr(self, "start_count", 0) + 1
            def helper(self): return "second-new"
    """).encode("utf-8")
    first_path.write_bytes(first_source)
    second_path.write_bytes(second_source)

    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(first_path), first_guid, first_source),
        ScriptReloadBatchInput(str(second_path), second_guid, second_source),
    ))
    assert [member.had_live_targets for member in batch.members] == [True, True]
    assert first.helper() == "first-old"
    assert second.helper() == "second-old"

    outcome = manager.commit_script_reload_batch(batch)
    assert outcome.success is True
    assert outcome.had_live_targets is True
    assert outcome.reloaded_count == 2
    assert first.helper() == "first-new"
    assert second.helper() == "second-new"
    assert type(first) is first_type
    assert type(second) is second_type
    assert (first.component_id, second.component_id) == (first_id, second_id)
    assert (first.awake_count, first.start_count) == (1, 1)
    assert (second.awake_count, second.start_count) == (1, 1)
    assert sys.modules[first_module_name] is not first_module
    assert sys.modules[second_module_name] is not second_module


def test_batch_staging_failure_restores_everything_before_live_mutation(
    component_script,
    monkeypatch,
):
    first_guid = "batch-stage-first-guid"
    second_guid = "batch-stage-second-guid"
    first_path, (first_type,) = component_script(
        "BatchStageFirst.py",
        """
        from infernux.components import InxComponent
        class BatchStageFirst(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "first-old"
        """,
        first_guid,
    )
    second_path, (second_type,) = component_script(
        "BatchStageSecond.py",
        """
        from infernux.components import InxComponent
        class BatchStageSecond(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "second-old"
        """,
        second_guid,
    )
    first = first_type()
    second = second_type()
    first._script_guid = first_guid
    second._script_guid = second_guid
    first_module_name = get_script_module_name(str(first_path))
    second_module_name = get_script_module_name(str(second_path))
    first_module = sys.modules[first_module_name]
    second_module = sys.modules[second_module_name]
    manager = _play_batch_manager(
        monkeypatch,
        {str(first_path): first_guid, str(second_path): second_guid},
        (first, second),
    )
    first_source = (
        b"from infernux.components import InxComponent\n"
        b"class BatchStageFirst(InxComponent):\n"
        b"    _uses_component_data_store = False\n"
        b"    def helper(self): return 'first-new'\n"
    )
    broken_source = b"class BrokenCandidate(\n"
    with pytest.raises(Exception):
        manager.prepare_script_reload_batch((
            ScriptReloadBatchInput(str(first_path), first_guid, first_source),
            ScriptReloadBatchInput(str(second_path), second_guid, broken_source),
        ))

    assert first.helper() == "first-old"
    assert second.helper() == "second-old"
    assert type(first) is first_type
    assert type(second) is second_type
    assert sys.modules[first_module_name] is first_module
    assert sys.modules[second_module_name] is second_module


def test_batch_commit_failure_rolls_back_all_class_bodies_dispatch_and_modules(
    component_script,
    monkeypatch,
):
    first_guid = "batch-commit-first-guid"
    second_guid = "batch-commit-second-guid"
    first_path, (first_type,) = component_script(
        "BatchCommitFirst.py",
        """
        from infernux.components import InxComponent
        class BatchCommitFirst(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "first-old"
        """,
        first_guid,
    )
    second_path, (second_type,) = component_script(
        "BatchCommitSecond.py",
        """
        from infernux.components import InxComponent
        class BatchCommitSecond(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "second-old"
        """,
        second_guid,
    )
    first = first_type()
    second = second_type()
    first._script_guid = first_guid
    second._script_guid = second_guid
    first_native = _NativeDispatchProbe()
    second_native = _NativeDispatchProbe()
    first._cpp_component = first_native
    second._cpp_component = second_native
    old_first_module = sys.modules[get_script_module_name(str(first_path))]
    old_second_module = sys.modules[get_script_module_name(str(second_path))]
    manager = _play_batch_manager(
        monkeypatch,
        {str(first_path): first_guid, str(second_path): second_guid},
        (first, second),
    )
    first_source = textwrap.dedent("""
        from infernux.components import InxComponent
        class BatchCommitFirst(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "first-new"
    """).encode("utf-8")
    second_source = textwrap.dedent("""
        from infernux.components import InxComponent
        class BatchCommitSecond(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "second-new"
    """).encode("utf-8")
    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(first_path), first_guid, first_source),
        ScriptReloadBatchInput(str(second_path), second_guid, second_source),
    ))
    real_apply = script_loader._apply_component_body_patch_plans

    def apply_then_fail(plans):
        real_apply(plans)
        raise RuntimeError("simulated owner publish failure")

    monkeypatch.setattr(script_loader, "_apply_component_body_patch_plans", apply_then_fail)
    outcome = manager.commit_script_reload_batch(batch)
    assert outcome.success is False
    assert batch.rolled_back is True
    assert first.helper() == "first-old"
    assert second.helper() == "second-old"
    assert sys.modules[get_script_module_name(str(first_path))] is old_first_module
    assert sys.modules[get_script_module_name(str(second_path))] is old_second_module


def test_explicit_batch_rollback_restores_successfully_published_bodies(
    component_script,
    monkeypatch,
):
    first_guid = "batch-explicit-first-guid"
    second_guid = "batch-explicit-second-guid"
    first_path, (first_type,) = component_script(
        "BatchExplicitFirst.py",
        """
        from infernux.components import InxComponent
        class BatchExplicitFirst(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "first-old"
        """,
        first_guid,
    )
    second_path, (second_type,) = component_script(
        "BatchExplicitSecond.py",
        """
        from infernux.components import InxComponent
        class BatchExplicitSecond(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "second-old"
        """,
        second_guid,
    )
    first = first_type()
    second = second_type()
    first._script_guid = first_guid
    second._script_guid = second_guid
    manager = _play_batch_manager(
        monkeypatch,
        {str(first_path): first_guid, str(second_path): second_guid},
        (first, second),
    )
    first_source = b"from infernux.components import InxComponent\nclass BatchExplicitFirst(InxComponent):\n    _uses_component_data_store = False\n    def helper(self): return 'first-new'\n"
    second_source = b"from infernux.components import InxComponent\nclass BatchExplicitSecond(InxComponent):\n    _uses_component_data_store = False\n    def helper(self): return 'second-new'\n"
    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(first_path), first_guid, first_source),
        ScriptReloadBatchInput(str(second_path), second_guid, second_source),
    ))
    assert manager.commit_script_reload_batch(batch).success is True
    assert first.helper() == "first-new"
    assert second.helper() == "second-new"

    manager.rollback_script_reload_batch(batch)
    assert first.helper() == "first-old"
    assert second.helper() == "second-old"
    assert type(first) is first_type
    assert type(second) is second_type


def test_batch_rollback_does_not_remove_unrelated_module_imported_after_staging(
    component_script,
    monkeypatch,
    tmp_path,
):
    guid = "batch-module-scope-guid"
    path, (component_type,) = component_script(
        "BatchModuleScope.py",
        """
        from infernux.components import InxComponent
        class BatchModuleScope(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "old"
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    manager = _play_manager(monkeypatch, path, guid, (component,))
    candidate = b"from infernux.components import InxComponent\nclass BatchModuleScope(InxComponent):\n    _uses_component_data_store = False\n    def helper(self): return 'new'\n"
    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(path), guid, candidate),
    ))

    module_name = "unrelated_module_after_staging"
    module_path = tmp_path / f"{module_name}.py"
    module_path.write_text("value = 17\n", encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    sys.modules.pop(module_name, None)
    try:
        unrelated = importlib.import_module(module_name)
        manager.rollback_script_reload_batch(batch)
        assert sys.modules[module_name] is unrelated
        assert unrelated.value == 17
    finally:
        sys.modules.pop(module_name, None)
        sys.path.remove(str(tmp_path))


def test_batch_reloads_helper_before_live_component_atomically(
    component_script,
    monkeypatch,
):
    live_guid = "batch-live-target-guid"
    helper_path, _ = component_script(
        "helper.py",
        """
        VALUE = "old"
        """,
        expect_components=False,
    )
    live_path, (live_type,) = component_script(
        "BatchLiveTarget.py",
        """
        import helper
        from infernux.components import InxComponent
        class BatchLiveTarget(InxComponent):
            _uses_component_data_store = False
            def helper_value(self): return helper.VALUE
        """,
        live_guid,
    )
    live = live_type()
    live._script_guid = live_guid
    manager = _play_batch_manager(
        monkeypatch,
        {str(helper_path): "", str(live_path): live_guid},
        (live,),
    )
    assert live.helper_value() == "old"
    helper_source = b"VALUE = 'new'\n"
    live_source = (
        b"import helper\n"
        b"from infernux.components import InxComponent\n"
        b"class BatchLiveTarget(InxComponent):\n"
        b"    _uses_component_data_store = False\n"
        b"    def helper_value(self): return helper.VALUE\n"
    )

    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(helper_path), "", helper_source),
        ScriptReloadBatchInput(str(live_path), live_guid, live_source),
    ))
    assert [(member.had_live_targets, member.target_count) for member in batch.members] == [
        (False, 0),
        (True, 1),
    ]
    assert live.helper_value() == "old"
    outcome = manager.commit_script_reload_batch(batch)
    assert outcome.success is True
    assert live.helper_value() == "new"
    assert sys.modules[get_script_module_name(str(helper_path))].VALUE == "new"


def test_helper_candidate_top_level_failure_rolls_back_the_whole_batch(
    component_script,
    monkeypatch,
):
    live_guid = "batch-helper-failure-live-guid"
    helper_path, _ = component_script(
        "failure_helper.py",
        """
        VALUE = "old"
        """,
        expect_components=False,
    )
    live_path, (live_type,) = component_script(
        "BatchHelperFailureLive.py",
        """
        import failure_helper
        from infernux.components import InxComponent
        class BatchHelperFailureLive(InxComponent):
            _uses_component_data_store = False
            def helper_value(self): return failure_helper.VALUE
        """,
        live_guid,
    )
    live = live_type()
    live._script_guid = live_guid
    helper_module_name = get_script_module_name(str(helper_path))
    live_module_name = get_script_module_name(str(live_path))
    old_helper_module = sys.modules[helper_module_name]
    old_live_module = sys.modules[live_module_name]
    manager = _play_batch_manager(
        monkeypatch,
        {str(helper_path): "", str(live_path): live_guid},
        (live,),
    )
    with pytest.raises(Exception):
        manager.prepare_script_reload_batch((
            ScriptReloadBatchInput(
                str(helper_path),
                "",
                b"VALUE = 'new'\nraise RuntimeError('helper import failed')\n",
            ),
            ScriptReloadBatchInput(
                str(live_path),
                live_guid,
                b"import failure_helper\n"
                b"from infernux.components import InxComponent\n"
                b"class BatchHelperFailureLive(InxComponent):\n"
                b"    _uses_component_data_store = False\n"
                b"    def helper_value(self): return failure_helper.VALUE\n",
            ),
        ))

    assert live.helper_value() == "old"
    assert sys.modules[helper_module_name] is old_helper_module
    assert sys.modules[live_module_name] is old_live_module


def test_scc_batch_reuses_recursively_loaded_candidate_modules(
    component_script,
    monkeypatch,
):
    first_guid = "scc-first-guid"
    second_guid = "scc-second-guid"
    first_path, (first_type,) = component_script(
        "scc_a.py",
        """
        from infernux.components import InxComponent
        class SccA(InxComponent):
            _uses_component_data_store = False
            def behavior(self): return "A-old"
        """,
        first_guid,
    )
    second_path, (second_type,) = component_script(
        "scc_b.py",
        """
        from infernux.components import InxComponent
        class SccB(InxComponent):
            _uses_component_data_store = False
            def behavior(self): return "B-old"
        """,
        second_guid,
    )
    first = first_type()
    second = second_type()
    first._script_guid = first_guid
    second._script_guid = second_guid
    manager = _play_batch_manager(
        monkeypatch,
        {str(first_path): first_guid, str(second_path): second_guid},
        (first, second),
    )
    first_source = textwrap.dedent("""
        VALUE = "A-new"
        import scc_b
        from infernux.components import InxComponent
        class SccA(InxComponent):
            _uses_component_data_store = False
            def behavior(self): return VALUE + "/" + scc_b.VALUE
            def peer_module(self): return scc_b
    """).encode("utf-8")
    second_source = textwrap.dedent("""
        VALUE = "B-new"
        import scc_a
        from infernux.components import InxComponent
        class SccB(InxComponent):
            _uses_component_data_store = False
            def behavior(self): return VALUE + "/" + scc_a.VALUE
            def peer_module(self): return scc_a
    """).encode("utf-8")
    first_path.write_bytes(first_source)
    second_path.write_bytes(second_source)

    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(first_path), first_guid, first_source),
        ScriptReloadBatchInput(str(second_path), second_guid, second_source),
    ))
    assert first.behavior() == "A-old"
    assert second.behavior() == "B-old"
    assert manager.commit_script_reload_batch(batch).success is True

    first_module = sys.modules[get_script_module_name(str(first_path))]
    second_module = sys.modules[get_script_module_name(str(second_path))]
    assert first.behavior() == "A-new/B-new"
    assert second.behavior() == "B-new/A-new"
    assert first.peer_module() is second_module
    assert second.peer_module() is first_module
    assert first_module.SccA is first_type
    assert second_module.SccB is second_type


def test_scc_second_member_validation_failure_restores_both_old_modules(
    component_script,
    monkeypatch,
):
    first_guid = "scc-failure-first-guid"
    second_guid = "scc-failure-second-guid"
    first_path, (first_type,) = component_script(
        "scc_failure_a.py",
        """
        from infernux.components import InxComponent
        class SccFailureA(InxComponent):
            _uses_component_data_store = False
            def behavior(self): return "A-old"
        """,
        first_guid,
    )
    second_path, (second_type,) = component_script(
        "scc_failure_b.py",
        """
        from infernux.components import InxComponent
        class SccFailureB(InxComponent):
            _uses_component_data_store = False
            value: float = 1.0
            def behavior(self): return "B-old"
        """,
        second_guid,
    )
    first = first_type()
    second = second_type()
    first._script_guid = first_guid
    second._script_guid = second_guid
    first_module_name = get_script_module_name(str(first_path))
    second_module_name = get_script_module_name(str(second_path))
    old_first_module = sys.modules[first_module_name]
    old_second_module = sys.modules[second_module_name]
    manager = _play_batch_manager(
        monkeypatch,
        {str(first_path): first_guid, str(second_path): second_guid},
        (first, second),
    )
    first_source = textwrap.dedent("""
        VALUE = "A-new"
        import scc_failure_b
        from infernux.components import InxComponent
        class SccFailureA(InxComponent):
            _uses_component_data_store = False
            def behavior(self): return VALUE + "/" + scc_failure_b.VALUE
    """).encode("utf-8")
    second_source = textwrap.dedent("""
        VALUE = "B-new"
        import scc_failure_a
        from infernux.components import InxComponent
        class SccFailureB(InxComponent):
            _uses_component_data_store = False
            value: int = 1
            def behavior(self): return VALUE + "/" + scc_failure_a.VALUE
    """).encode("utf-8")
    first_path.write_bytes(first_source)
    second_path.write_bytes(second_source)

    with pytest.raises(Exception):
        manager.prepare_script_reload_batch((
            ScriptReloadBatchInput(str(first_path), first_guid, first_source),
            ScriptReloadBatchInput(str(second_path), second_guid, second_source),
        ))

    assert first.behavior() == "A-old"
    assert second.behavior() == "B-old"
    assert sys.modules[first_module_name] is old_first_module
    assert sys.modules[second_module_name] is old_second_module


def test_staging_and_commit_leave_diagnostics_for_outer_collector_cleanup(
    component_script,
    monkeypatch,
):
    guid = "diagnostic-success-guid"
    path, (component_type,) = component_script(
        "DiagnosticSuccess.py",
        """
        from infernux.components import InxComponent
        class DiagnosticSuccess(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "old"
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    manager = _play_manager(monkeypatch, path, guid, (component,))
    old_diagnostic = "previous durable diagnostic"
    set_script_error(str(path), old_diagnostic)
    old_revision = get_script_error_revision()
    candidate = (
        b"from infernux.components import InxComponent\n"
        b"class DiagnosticSuccess(InxComponent):\n"
        b"    _uses_component_data_store = False\n"
        b"    def helper(self): return 'new'\n"
    )

    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(path), guid, candidate),
    ))
    assert get_script_error_by_path(str(path)) == old_diagnostic
    assert get_script_error_revision() == old_revision
    assert manager.commit_script_reload_batch(batch).success is True
    assert component.helper() == "new"
    assert get_script_error_by_path(str(path)) == old_diagnostic
    assert get_script_error_revision() == old_revision

    # Model the outer collector clearing diagnostics after its own commit. If
    # a later graph publication fails, the live transaction must restore them.
    _clear_script_error(str(path))
    assert get_script_error_by_path(str(path)) is None
    manager.rollback_script_reload_batch(batch)
    assert component.helper() == "old"
    assert get_script_error_by_path(str(path)) == old_diagnostic
    assert get_script_error_revision() == old_revision


def test_schema_failure_restores_diagnostic_contents_and_revision(
    component_script,
    monkeypatch,
):
    guid = "diagnostic-failure-guid"
    path, (component_type,) = component_script(
        "DiagnosticFailure.py",
        """
        from infernux.components import InxComponent
        class DiagnosticFailure(InxComponent):
            _uses_component_data_store = False
            value: float = 1.0
            def helper(self): return "old"
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    manager = _play_manager(monkeypatch, path, guid, (component,))
    old_diagnostic = "diagnostic before rejected candidate"
    set_script_error(str(path), old_diagnostic)
    old_revision = get_script_error_revision()
    incompatible = (
        b"from infernux.components import InxComponent\n"
        b"class DiagnosticFailure(InxComponent):\n"
        b"    _uses_component_data_store = False\n"
        b"    value: int = 1\n"
        b"    def helper(self): return 'new'\n"
    )

    with pytest.raises(Exception):
        manager.prepare_script_reload_batch((
            ScriptReloadBatchInput(str(path), guid, incompatible),
        ))

    assert component.helper() == "old"
    assert get_script_error_by_path(str(path)) == old_diagnostic
    assert get_script_error_revision() == old_revision


@pytest.mark.parametrize("state", (PlayModeState.EDIT, PlayModeState.PLAYING))
def test_reload_result_uses_frontend_code_in_edit_and_play_without_recompile(
    component_script,
    monkeypatch,
    state,
):
    guid = f"frontend-code-{state.name.lower()}-guid"
    path, (component_type,) = component_script(
        f"FrontendCode{state.name.title()}Probe.py",
        """
        from infernux.components import InxComponent
        class FrontendCodeProbe(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "old"
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    manager = _play_manager(monkeypatch, path, guid, (component,))
    manager._state = state

    candidate = textwrap.dedent(
        """
        from infernux.components import InxComponent
        class FrontendCodeProbe(InxComponent):
            _uses_component_data_store = False
            def helper(self): return "new"
        """
    ).encode("utf-8")
    path.write_bytes(candidate)
    frontend_code = compile(candidate, str(path), "exec", dont_inherit=True)

    def unexpected_compile(*_args, **_kwargs):
        raise AssertionError("owner publish must execute the worker CodeType")

    monkeypatch.setattr(script_loader, "compile", unexpected_compile, raising=False)
    outcome = manager.reload_components_from_script_result(
        str(path),
        source=candidate,
        code=frontend_code,
    )

    assert outcome.success is True
    if state is PlayModeState.PLAYING:
        assert component.helper() == "new"
    else:
        live = manager._get_scene_manager().get_active_scene().get_all_objects()[0]
        assert live.get_py_components()[0].helper() == "new"


def test_multi_type_rename_reloads_all_types_atomically(
    component_script,
    monkeypatch,
    scene,
):
    guid = "play-body-atomic-guid"
    path, classes = component_script(
        "AtomicBodyReload.py",
        """
        from infernux.components import InxComponent

        class AtomicReloadAlpha(InxComponent):
            _uses_component_data_store = False
            value: int = 1
            def helper(self): return "alpha-old"

        class AtomicReloadBeta(InxComponent):
            _uses_component_data_store = False
            value: int = 2
            def helper(self): return "beta-old"
        """,
        guid,
    )
    by_name = {component_type.__name__: component_type for component_type in classes}
    alpha = by_name["AtomicReloadAlpha"]()
    beta = by_name["AtomicReloadBeta"]()
    owner = scene.create_game_object("MultiTypeRenameOwner")
    owner.add_py_component(alpha)
    owner.add_py_component(beta)
    for component in (alpha, beta):
        component._script_guid = guid
    manager = _play_manager(monkeypatch, path, guid, (alpha, beta))

    path.write_text(textwrap.dedent("""
        from infernux.components import InxComponent

        class AtomicReloadAlpha(InxComponent):
            _uses_component_data_store = False
            value: int = 1
            def helper(self): return "alpha-new"

        class AtomicReloadBetaRenamed(InxComponent):
            _uses_component_data_store = False
            value: int = 2
            def helper(self): return "beta-new"
    """), encoding="utf-8")

    outcome = manager.reload_components_from_script_result(str(path))
    assert outcome.success is True
    assert outcome.reloaded_count == 2
    assert alpha.helper() == "alpha-new"
    assert beta.helper() == "beta-new"
    assert beta.type_name == "AtomicReloadBetaRenamed"
    assert beta._cpp_component.type_name == "AtomicReloadBetaRenamed"
    assert "AtomicReloadBetaRenamed" in str(scene.serialize_document())


def test_play_batch_without_live_instances_publishes_candidate_registry_and_rolls_back(
    component_script,
    monkeypatch,
):
    guid = "play-no-live-registry-guid"
    path, (old_type,) = component_script(
        "NoLiveRegistryProbe.py",
        """
        from infernux.components import InxComponent
        class NoLiveRegistryProbe(InxComponent):
            _uses_component_data_store = False
            def marker(self): return "old"
        """,
        guid,
    )
    assert get_type("NoLiveRegistryProbe") is old_type
    manager = _play_batch_manager(monkeypatch, {str(path): guid}, ())
    candidate_source = (
        b"from infernux.components import InxComponent\n"
        b"class NoLiveRegistryProbe(InxComponent):\n"
        b"    _uses_component_data_store = False\n"
        b"    def marker(self): return 'candidate'\n"
    )

    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(path), guid, candidate_source),
    ))
    outcome = manager.commit_script_reload_batch(batch)
    assert outcome.success is True
    candidate_type = get_type("NoLiveRegistryProbe")
    assert candidate_type is not old_type
    assert candidate_type().marker() == "candidate"
    assert get_type_by_identity(
        "NoLiveRegistryProbe", guid, candidate_type._get_type_guid()
    ) is candidate_type

    manager.rollback_script_reload_batch(batch)
    assert get_type("NoLiveRegistryProbe") is old_type
    assert old_type().marker() == "old"


def test_edit_reload_keeps_stable_instances_and_retries_after_body_publish_failure(
    component_script,
    monkeypatch,
):
    guid = "edit-atomic-replacement-guid"
    path, (old_type,) = component_script(
        "EditAtomicReplacementProbe.py",
        """
        from infernux.components import InxComponent
        class EditAtomicReplacementProbe(InxComponent):
            _uses_component_data_store = False
            value: int = 7
            def marker(self): return "old"
        """,
        guid,
    )
    first = old_type()
    second = old_type()
    first._script_guid = guid
    second._script_guid = guid
    first_object = _AtomicScriptObject(101, (first,))
    second_object = _AtomicScriptObject(102, (second,))
    manager, scene = _edit_multi_object_manager(
        monkeypatch,
        path,
        guid,
        (first_object, second_object),
    )
    candidate_source = (
        b"from infernux.components import InxComponent\n"
        b"class EditAtomicReplacementProbe(InxComponent):\n"
        b"    _uses_component_data_store = False\n"
        b"    value: int = 7\n"
        b"    def marker(self): return 'candidate'\n"
    )
    path.write_bytes(candidate_source)

    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(path), guid, candidate_source),
    ))
    assert first_object.get_py_components()[0] is first
    assert second_object.get_py_components()[0] is second
    assert first.marker() == "old"
    assert second.marker() == "old"

    real_apply = script_loader._apply_component_body_patch_plans

    def apply_then_fail(plans):
        real_apply(plans)
        raise RuntimeError("simulated Edit body publication failure")

    monkeypatch.setattr(script_loader, "_apply_component_body_patch_plans", apply_then_fail)

    failed = manager.commit_script_reload_batch(batch)
    assert failed.success is False
    assert "simulated Edit body publication failure" in failed.error
    assert batch.rolled_back is True
    assert first_object.get_py_components()[0] is first
    assert second_object.get_py_components()[0] is second
    assert get_type("EditAtomicReplacementProbe") is old_type
    assert first.marker() == "old"
    assert second.marker() == "old"

    # The failed LKG transaction must be retryable after the external failure
    # is removed; no half-published registry or module is allowed to remain.
    monkeypatch.setattr(script_loader, "_apply_component_body_patch_plans", real_apply)
    retry = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(path), guid, candidate_source),
    ))
    outcome = manager.commit_script_reload_batch(retry)
    assert outcome.success is True
    assert outcome.reloaded_count == 1
    manager.finalize_script_reload_batch(retry)
    assert _author_reload_transaction(retry).finalized is True
    assert first_object.get_py_components()[0] is first
    assert second_object.get_py_components()[0] is second
    assert type(first) is old_type
    assert type(second) is old_type
    assert all(
        component.marker() == "candidate"
        for obj in scene.get_all_objects()
        for component in obj.get_py_components()
    )


def test_edit_reload_publishes_component_free_helper_and_dependent_atomically(
    component_script,
    monkeypatch,
):
    """A real Assets helper must not be rejected as an empty component script."""
    helper_path, helper_classes = component_script(
        "runtime_r13_helper.py",
        "VALUE = 1\n",
        "runtime-r13-helper-guid",
        expect_components=False,
    )
    probe_path, (probe_type,) = component_script(
        "runtime_r13_probe.py",
        """
        from infernux.components import InxComponent
        from runtime_r13_helper import VALUE

        class RuntimeR13Probe(InxComponent):
            _uses_component_data_store = False
            value: int = VALUE

            def marker(self):
                import runtime_r13_helper
                return runtime_r13_helper.VALUE
        """,
        "runtime-r13-probe-guid",
    )
    component = probe_type()
    component._script_guid = "runtime-r13-probe-guid"
    scene_object = _AtomicScriptObject(901, (component,))
    manager = PlayModeManager()
    manager._state = PlayModeState.EDIT
    manager.set_asset_database(
        _ScriptBatchAssetDatabase(
            {
                str(helper_path.resolve()): "runtime-r13-helper-guid",
                str(probe_path.resolve()): "runtime-r13-probe-guid",
            }
        )
    )
    scene = _MultiScriptScene((scene_object,))
    monkeypatch.setattr(
        manager,
        "_get_scene_manager",
        lambda: _ScriptSceneManager(scene),
    )

    helper_source = b"VALUE = 2\n"
    probe_source = (
        b"from infernux.components import InxComponent\n"
        b"from runtime_r13_helper import VALUE\n"
        b"class RuntimeR13Probe(InxComponent):\n"
        b"    _uses_component_data_store = False\n"
        b"    value: int = VALUE\n"
        b"    def marker(self):\n"
        b"        import runtime_r13_helper\n"
        b"        return runtime_r13_helper.VALUE\n"
    )
    batch = manager.prepare_script_reload_batch(
        (
            ScriptReloadBatchInput(
                str(helper_path), "runtime-r13-helper-guid", helper_source
            ),
            ScriptReloadBatchInput(
                str(probe_path), "runtime-r13-probe-guid", probe_source
            ),
        )
    )
    assert sys.modules["runtime_r13_helper"].VALUE == 1
    assert scene_object.get_py_components()[0] is component
    assert component.marker() == 1
    outcome = manager.commit_script_reload_batch(batch)
    assert outcome.success is True
    assert outcome.reloaded_count == 1
    manager.finalize_script_reload_batch(batch)
    assert _author_reload_transaction(batch).finalized is True
    assert scene_object.get_py_components()[0] is component
    assert type(component) is probe_type
    assert component.marker() == 2

    # A failed helper candidate is rejected before the dependent component is
    # replaced, and the already-published component remains the LKG instance.
    broken_helper = b"def broken(:\n"
    with pytest.raises(Exception):
        manager.prepare_script_reload_batch(
            (
                ScriptReloadBatchInput(
                    str(helper_path), "runtime-r13-helper-guid", broken_helper
                ),
                ScriptReloadBatchInput(
                    str(probe_path), "runtime-r13-probe-guid", probe_source
                ),
            )
        )
    assert scene_object.get_py_components()[0].marker() == 2


@pytest.mark.parametrize(
    "broken_source",
    (
        "class BrokenReload(\n",
        """
        from infernux.components import InxComponent
        class ReloadFailureProbe(InxComponent):
            _uses_component_data_store = False
            value: int = 1
            def helper(self): return "candidate"
        raise RuntimeError("candidate import failed")
        """,
    ),
)
def test_syntax_and_import_failure_keep_lkg_and_registry(
    component_script,
    monkeypatch,
    broken_source,
):
    guid = "play-body-lkg-guid"
    path, (component_type,) = component_script(
        "ReloadFailureProbe.py",
        """
        from infernux.components import InxComponent
        class ReloadFailureProbe(InxComponent):
            _uses_component_data_store = False
            value: int = 1
            def helper(self): return "last-known-good"
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    manager = _play_manager(monkeypatch, path, guid, (component,))
    path.write_text(textwrap.dedent(broken_source), encoding="utf-8")

    assert manager.reload_components_from_script_result(str(path)).reloaded_count == 0
    assert component.helper() == "last-known-good"
    assert get_type_by_identity(
        component_type.__name__,
        guid,
        component_type._get_type_guid(),
    ) is component_type


@pytest.mark.parametrize(
    "candidate_source, expected_success",
    (
        ("""
        from infernux.components import InxComponent
        class ReplacementBase(InxComponent):
            _uses_component_data_store = False
        class RejectionProbe(ReplacementBase):
            _uses_component_data_store = False
            value: int = 1
            def helper(self): return "new"
        """, False),
        ("""
        from infernux.components import InxComponent
        class RenamedRejectionProbe(InxComponent):
            _uses_component_data_store = False
            value: int = 1
            def helper(self): return "new"
        """, True),
    ),
)
def test_schema_base_change_is_rejected_but_type_rename_reloads(
    component_script,
    monkeypatch,
    candidate_source,
    expected_success,
):
    guid = "play-body-rejection-guid"
    path, (component_type,) = component_script(
        "RejectionProbe.py",
        """
        from infernux.components import InxComponent
        class RejectionProbe(InxComponent):
            _uses_component_data_store = False
            value: int = 1
            def helper(self): return "old"
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    manager = _play_manager(monkeypatch, path, guid, (component,))
    path.write_text(textwrap.dedent(candidate_source), encoding="utf-8")

    outcome = manager.reload_components_from_script_result(str(path))
    assert outcome.success is expected_success
    assert outcome.had_live_targets is True
    assert outcome.reloaded_count == (1 if expected_success else 0)
    assert type(component) is component_type
    assert component.helper() == ("new" if expected_success else "old")


@pytest.mark.parametrize("rollback", [False, True])
def test_play_class_rename_restores_snapshot_from_published_type_without_reading_source(
    component_script, monkeypatch, scene, rollback,
):
    from infernux.engine.component_restore import create_component_instance
    from infernux.components.component_identity import component_type_guid
    from infernux.engine.game_builder import GameBuilder
    from infernux.components.ref_wrappers import ComponentRef
    import copy

    guid = f"play-rename-stop-{rollback}-guid"
    path, (component_type,) = component_script(
        "SnapshotRenameProbe.py",
        """
        import infernux as inx
        class SnapshotRenameProbe(inx.InxComponent):
            speed: float = inx.serialized_field(default=2.0)
            def helper(self): return "old"
        """,
        guid,
    )
    component = component_type()
    component._script_guid = guid
    owner = scene.create_game_object("RenameSnapshotOwner")
    owner.add_py_component(component)
    reference = ComponentRef(component)
    reference_hash = hash(reference)
    assert reference.resolve() is component
    component.speed = 7.5
    old_guid = component_type._get_type_guid()
    old_slot = component._cds_slot
    old_class_id = component._cds_class_id
    manager = _play_manager(monkeypatch, path, guid, (component,))
    batch = manager.prepare_script_reload_batch((ScriptReloadBatchInput(
        file_path=str(path), script_guid=guid,
        source=textwrap.dedent("""
            import infernux as inx
            class RenamedSnapshotProbe(inx.InxComponent):
                speed: float = inx.serialized_field(default=2.0)
                def helper(self): return "new"
        """),
    ),))
    restored = None
    try:
        assert manager.commit_script_reload_batch(batch).success
        assert type(component) is component_type
        assert component_type.__name__ == "RenamedSnapshotProbe"
        assert component_type.__qualname__ == "RenamedSnapshotProbe"
        canonical_guid = component_type_guid(guid, "RenamedSnapshotProbe")
        assert component_type._get_type_guid() == canonical_guid
        assert (component._cds_slot, component._cds_class_id) != (old_slot, old_class_id)
        assert component.speed == 7.5
        assert component.helper() == "new"
        assert component.type_name == "RenamedSnapshotProbe"
        assert component._cpp_component.type_name == "RenamedSnapshotProbe"
        # References must resolve by their persistent ID after the display
        # name changes, including uncached values restored from a document.
        assert copy.deepcopy(reference).resolve() is component
        reference_document = reference._serialize()
        assert reference_document["component_type"] == "RenamedSnapshotProbe"
        assert reference.display_name == "RenamedSnapshotProbe (RenameSnapshotOwner)"
        reconstructed = ComponentRef._from_dict(reference_document)
        assert reconstructed.resolve() is component
        assert reconstructed == reference and hash(reconstructed) == reference_hash
        assert hash(reference) == reference_hash
        assert "RenamedSnapshotProbe" in str(scene.serialize_document())
        assert canonical_guid in str(scene.serialize_document())
        assert sys.modules[component_type.__module__].RenamedSnapshotProbe is component_type
        from infernux.engine.player_script_catalog import (
            runtime_component_type_records, cook_runtime_component_semantics,
        )
        records = runtime_component_type_records(
            _author_reload_transaction(batch).requests[0].source,
            script_guid=guid, runtime_path="Assets/SnapshotRenameProbe.pyc",
        )
        cook_runtime_component_semantics(records)
        assert records[0]["type_guid"] == canonical_guid
        if rollback:
            manager.rollback_script_reload_batch(batch)
            assert component_type.__name__ == "SnapshotRenameProbe"
            assert component_type.__qualname__ == "SnapshotRenameProbe"
            assert component.helper() == "old"
            assert component_type._get_type_guid() == old_guid
            assert component.speed == 7.5
            assert component.type_name == "SnapshotRenameProbe"
            assert component._cpp_component.type_name == "SnapshotRenameProbe"
            assert copy.deepcopy(reference).resolve() is component
            assert reference._serialize()["component_type"] == "SnapshotRenameProbe"
            assert reference.display_name == "SnapshotRenameProbe (RenameSnapshotOwner)"
            assert reconstructed.resolve() is component
            assert reconstructed.component_type == "SnapshotRenameProbe"
            assert reconstructed == reference and hash(reconstructed) == reference_hash
            assert hash(reference) == reference_hash
            assert "RenamedSnapshotProbe" not in str(scene.serialize_document())
        else:
            manager.finalize_script_reload_batch(batch)

        # Stop must restore authored fields against the published revision,
        # even when a subsequent, unpublished save is invalid.
        path.write_text("raise AssertionError('unpublished source executed')\n", encoding="utf-8")
        database = SimpleNamespace(get_path_from_guid=lambda value: str(path))
        restored, _ = create_component_instance(
            guid, old_guid, "SnapshotRenameProbe", database, prefer_loaded_type=True,
        )
        assert type(restored) is component_type
        assert type(restored).__name__ == (
            "SnapshotRenameProbe" if rollback else "RenamedSnapshotProbe"
        )
        assert restored.helper() == ("old" if rollback else "new")
    finally:
        transaction = _author_reload_transaction(batch)
        if not transaction.finalized and not transaction.rolled_back:
            manager.rollback_script_reload_batch(batch)
        if restored is not None:
            restored._call_on_destroy()
        owner.remove_py_component(component)


def test_script_delete_batch_is_transactional_in_edit_and_play(
    component_script,
    monkeypatch,
):
    from infernux.engine.play_mode import PlayModeManager, PlayModeState

    guid = "delete-batch-guid"
    path, (component_type,) = component_script(
        "DeleteBatchProbe.py",
        """
        from infernux.components import InxComponent
        class DeleteBatchProbe(InxComponent):
            _uses_component_data_store = False
            value: int = 7
        """,
        guid,
    )

    first = component_type()
    first._script_guid = guid
    second = component_type()
    second._script_guid = guid

    class _Object:
        def __init__(self, object_id, component, fail=False):
            self.id = object_id
            self._components = [component]
            self.fail = fail

        def get_py_components(self):
            return tuple(self._components)

        def replace_py_component(self, old, new):
            if self.fail:
                raise RuntimeError("delete replacement failed")
            self._components[self._components.index(old)] = new
            return new

    first_obj = _Object(501, first)

    class _Scene:
        def __init__(self, objects):
            self.objects = tuple(objects)

        def get_all_objects(self):
            return self.objects

        def find_by_id(self, object_id):
            return next((obj for obj in self.objects if obj.id == object_id), None)

    class _SceneManager(_ScriptSceneManager):
        def __init__(self, scene):
            self.scene = scene

        def get_active_scene(self):
            return self.scene

    manager = PlayModeManager()
    manager._state = PlayModeState.EDIT
    scene = _Scene((first_obj,))
    monkeypatch.setattr(manager, "_get_scene_manager", lambda: _SceneManager(scene))
    batch = manager.prepare_script_delete_batch(guid, str(path))
    assert manager.commit_script_delete_batch(batch) == 1
    from infernux.components.missing_script import MissingScript
    assert isinstance(first_obj.get_py_components()[0], MissingScript)

    # The same owner API is used in Play/Pause, and a failure after one
    # replacement restores the first object's old component as well.
    manager._state = PlayModeState.PLAYING
    first_obj = _Object(501, first)
    failing_obj = _Object(502, second, fail=True)
    scene = _Scene((first_obj, failing_obj))
    monkeypatch.setattr(manager, "_get_scene_manager", lambda: _SceneManager(scene))
    batch = manager.prepare_script_delete_batch(guid, str(path))
    with pytest.raises(RuntimeError, match="delete replacement failed"):
        manager.commit_script_delete_batch(batch)
    assert first_obj.get_py_components() == (first,)
    assert failing_obj.get_py_components() == (second,)


def test_failed_saved_script_stops_callbacks_and_repairs_component_in_place(component_script, scene):
    from infernux.components.missing_script import MissingScript
    from infernux.engine.resources_manager import ResourceChangeHandler
    from infernux.runtime_services import register_update

    guid = "repair-saved-script-guid"
    source = textwrap.dedent("""
        import infernux as inx

        class SavedScriptProbe(inx.InxComponent):
            value: int = inx.serialized_field(default=7)

            def tick(self, delta):
                return "first"
    """)
    path, (component_type,) = component_script("SavedScriptProbe.py", source, guid)
    database = _ScriptBatchAssetDatabase({str(path): guid})
    handler = ResourceChangeHandler(SimpleNamespace(get_asset_database=lambda: database))
    manager = PlayModeManager()
    owner = scene.create_game_object("Saved script owner")
    component = component_type()
    owner.add_py_component(component)
    component_id = component.component_id
    component.value = 41
    registration = register_update(component.tick)
    try:
        assert registration.enabled
        path.write_text(source.replace('return "first"', 'return "second"'), encoding="utf-8")
        handler._check_script(str(path))
        handler.process_pending_reloads(force=True)
        assert component.tick(0.0) == "second"
        assert registration.enabled

        path.write_text("def invalid(:\n", encoding="utf-8")
        handler._check_script(str(path))
        handler.process_pending_reloads(force=True)
        (missing,) = owner.get_py_components()
        assert isinstance(missing, MissingScript)
        assert missing.component_id == component_id
        assert missing._preserved_fields["value"] == 41
        assert not registration.enabled
        assert component_type.__module__ not in sys.modules

        path.write_text(source.replace('return "first"', 'return "repaired"'), encoding="utf-8")
        handler._check_script(str(path))
        handler.process_pending_reloads(force=True)
        (restored,) = owner.get_py_components()
        assert not isinstance(restored, MissingScript)
        assert restored.component_id == component_id
        assert restored.value == 41
        assert restored.tick(0.0) == "repaired"
        assert not get_script_error_by_path(str(path))
    finally:
        registration.close()
        handler.cleanup()


@pytest.mark.parametrize("initialization", ["awake", "on_enable"])
def test_repaired_initialization_rebinds_the_native_component(component_script, scene, initialization):
    guid = "repair-initialization-guid"
    source = textwrap.dedent(f'''
        import infernux as inx

        class FailedInitialization(inx.InxComponent):
            _execute_in_edit_mode_ = True
            value: int = inx.serialized_field(default=7)

            def {initialization}(self):
                raise RuntimeError("expected initialization failure")
    ''')
    path, (component_type,) = component_script("FailedInitialization.py", source, guid)
    owner = scene.create_game_object("Failed initialization")
    component = owner.add_py_component(component_type())
    component_id = component.component_id
    component.value = 41
    assert not component.enabled
    component.enabled = True
    assert not component.enabled

    repaired = source.replace('raise RuntimeError("expected initialization failure")', "self.ready = True")
    path.write_text(repaired, encoding="utf-8")
    manager = PlayModeManager()
    batch = manager.prepare_script_reload_batch((ScriptReloadBatchInput(str(path), script_guid=guid),))
    outcome = manager.commit_script_reload_batch(batch)
    assert outcome.success, outcome.error
    manager.finalize_script_reload_batch(batch)

    (restored,) = owner.get_py_components()
    assert restored is not component
    assert restored.component_id == component_id and restored.value == 41
    assert restored.enabled and restored.ready


def test_batch_rebinds_cross_module_candidate_types_to_stable_live_identity(
    component_script,
    monkeypatch,
):
    peer_guid = "stable-cross-module-peer-guid"
    peer_path, (peer_type,) = component_script(
        "stable_cross_module_peer.py",
        """
        from infernux.components import InxComponent

        class StableCrossModulePeer(InxComponent):
            _uses_component_data_store = False
            def marker(self): return "peer-old"
        """,
        peer_guid,
    )
    owner_guid = "stable-cross-module-owner-guid"
    owner_path, (owner_type,) = component_script(
        "stable_cross_module_owner.py",
        """
        from infernux.components import InxComponent
        from stable_cross_module_peer import StableCrossModulePeer

        def _captured_peer_method():
            captured = StableCrossModulePeer
            def captured_type(self): return captured
            return captured_type

        class StableCrossModuleOwner(InxComponent):
            _uses_component_data_store = False
            def imported_type(self): return StableCrossModulePeer
            def default_type(self, expected=StableCrossModulePeer): return expected
            @staticmethod
            def static_type(expected=StableCrossModulePeer): return expected
            captured_type = _captured_peer_method()
            def marker(self): return "owner-old"
        """,
        owner_guid,
    )
    peer = peer_type()
    owner = owner_type()
    peer._script_guid = peer_guid
    owner._script_guid = owner_guid
    manager = _play_batch_manager(
        monkeypatch,
        {str(owner_path): owner_guid, str(peer_path): peer_guid},
        (owner, peer),
    )
    owner_source = textwrap.dedent("""
        from infernux.components import InxComponent
        from stable_cross_module_peer import StableCrossModulePeer

        def _captured_peer_method():
            captured = StableCrossModulePeer
            def captured_type(self): return captured
            return captured_type

        class StableCrossModuleOwner(InxComponent):
            _uses_component_data_store = False
            def imported_type(self): return StableCrossModulePeer
            def default_type(self, expected=StableCrossModulePeer): return expected
            @staticmethod
            def static_type(expected=StableCrossModulePeer): return expected
            captured_type = _captured_peer_method()
            def marker(self): return "owner-new"
    """).encode("utf-8")
    peer_source = textwrap.dedent("""
        from infernux.components import InxComponent

        class StableCrossModulePeer(InxComponent):
            _uses_component_data_store = False
            def marker(self): return "peer-new"
    """).encode("utf-8")
    owner_path.write_bytes(owner_source)
    peer_path.write_bytes(peer_source)

    batch = manager.prepare_script_reload_batch((
        ScriptReloadBatchInput(str(owner_path), owner_guid, owner_source),
        ScriptReloadBatchInput(str(peer_path), peer_guid, peer_source),
    ))
    assert manager.commit_script_reload_batch(batch).success is True

    owner_module = sys.modules[get_script_module_name(str(owner_path))]
    assert owner.marker() == "owner-new"
    assert peer.marker() == "peer-new"
    assert owner_module.StableCrossModulePeer is peer_type
    assert owner.imported_type() is peer_type
    assert owner.default_type() is peer_type
    assert owner.static_type() is peer_type
    assert owner.captured_type() is peer_type
    assert isinstance(peer, owner.imported_type())
    assert type(owner) is owner_type
    assert type(peer) is peer_type
