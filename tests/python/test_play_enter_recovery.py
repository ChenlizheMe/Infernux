"""Failed Play preparation restores authored Scenes before reopening authoring."""
from contextlib import contextmanager
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from infernux.core.assets import AssetManager
from infernux.core.material import Material
from infernux.engine import project_context, startup_warmup
from infernux.engine.deferred_task import DeferredTaskRunner
from infernux.engine.interaction import EditorInteractionCore
from infernux.engine.play_mode import PlayModeManager, PlayModeState
from infernux.engine.scene_manager import SceneFileManager
from infernux.engine.undo import UndoManager
from infernux.lib import SceneManager, _Infernux
from infernux.renderstack.render_effect import RenderEffect


@pytest.fixture
def authoring_project(engine, scene, tmp_path, monkeypatch, play_host):
    from infernux.components import script_loader

    monkeypatch.setattr(script_loader, "_script_errors", {})
    monkeypatch.setattr(script_loader, "_script_error_revision", 0)
    database = engine.get_asset_database()
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    monkeypatch.setattr(SceneFileManager, "_instance", None)
    monkeypatch.setattr(UndoManager, "_instance", None)
    runner = DeferredTaskRunner()
    monkeypatch.setattr(DeferredTaskRunner, "_instance", runner)
    previous_root = project_context.get_project_root()
    project_context.set_project_root(database.project_root)
    core = EditorInteractionCore()
    UndoManager(core.action_journal)
    files = SceneFileManager()
    files.set_asset_database(database)
    core.project_assets.configure(database.project_root, database)
    obj = scene.create_game_object("AuthorEnterWitness")
    object_id = obj.id
    folder = Path(database.assets_root) / (tmp_path.name + "_authoring")
    folder.mkdir()
    path = folder / "Enter.scene"
    path.write_text(scene.serialize_asset(), encoding="utf-8")
    assert database.import_asset(str(path)).succeeded
    files.register_loaded_scene(scene, str(path))
    assert files.activate_loaded_scene(scene)
    manager = PlayModeManager()
    manager.set_asset_database(database)
    manager._native_engine = engine
    play_host._play_mode_manager = manager
    native = SceneManager.instance()
    try:
        yield SimpleNamespace(manager=manager, runner=runner, files=files, scene=scene,
                              native=native, host=play_host, obj=obj, object_id=object_id, path=path,
                              runtime_domains=[],
                              original_bytes=path.read_bytes())
    finally:
        runner.cancel()
        native.stop()
        if manager._runtime_world_session is not None:
            manager._runtime_world_session.close()
            manager._runtime_world_session = None
        Material._suppress_auto_save = False
        RenderEffect._suppress_auto_save = False
        engine.set_play_mode_rendering(False)
        core.shutdown()
        project_context.set_project_root(previous_root)


def assert_authoring_restored(state):
    assert state.manager.is_edit_mode and not state.native.is_playing()
    assert not state.runner.is_busy
    assert not Material._suppress_auto_save and not RenderEffect._suppress_auto_save
    assert AssetManager._runtime_data_asset_cache() is None
    assert state.host._runtime_world_session is None
    assert not state.native._runtime_world_ids
    # Stop must unpublish every World immediately. Graphical disposal is
    # budgeted and can finish different Worlds on separate owner turns.
    deadline = time.monotonic() + 10.0
    while state.host._world_runtimes:
        assert time.monotonic() < deadline, tuple(state.host._world_runtimes)
        state.host.tick(0.0)
    assert not state.native._runtime_world_ids
    assert all(not domain.data_assets for domain in state.runtime_domains)
    assert state.native.get_scene_by_world_id(state.scene.world_id) is state.scene
    assert state.scene.find_by_id(state.object_id) is state.obj
    assert state.obj.name == "AuthorEnterWitness"
    assert state.path.read_bytes() == state.original_bytes


def complete_transition(state):
    deadline = time.monotonic() + 30
    while state.runner.is_busy:
        assert time.monotonic() < deadline, "Play transition did not complete"
        state.runner.tick()
        # A graphical Stop restores Edit before its budgeted retirement service
        # turn. Follow the normal frame even when the deferred task just ended.
        state.host.tick(0.0)


def remember_runtime_domains(state):
    for domain in state.host._world_runtimes.values():
        if all(domain is not known for known in state.runtime_domains):
            state.runtime_domains.append(domain)


@contextmanager
def playing_clone(state):
    assert state.manager.enter_play_mode()
    try:
        complete_transition(state)
        assert state.manager.is_playing
        identity, = state.native._runtime_world_ids
        with _Infernux._RuntimeWorldScope(identity):
            scene = state.native.get_scene(state.scene.name)
            assert scene is not None and scene is not state.scene
            yield scene
    finally:
        if state.manager.is_playing:
            assert state.manager.exit_play_mode()
            complete_transition(state)
            assert_authoring_restored(state)


def test_graphical_play_prepares_clone_on_first_deferred_turn(authoring_project):
    state = authoring_project
    assert state.manager.enter_play_mode()
    state.runner.tick()
    assert state.manager._runtime_world_session is not None
    assert state.manager.is_entering or state.manager.is_playing
    complete_transition(state)
    assert state.manager.is_playing


def test_play_prepares_render_assets_once_per_world(authoring_project, monkeypatch):
    state = authoring_project
    prepared = []
    monkeypatch.setattr(state.host, "_prepare_world_render_assets", prepared.append)
    state.manager.initial_world_count = 2
    assert state.manager.enter_play_mode()
    state.runner.tick()

    # Advance the world scheduler while the editor transition is suspended.
    deadline = time.monotonic() + 10
    while len(state.native._runtime_world_ids) < 2:
        assert time.monotonic() < deadline
        state.host.tick(0.0)
    complete_transition(state)
    assert state.manager.is_playing
    assert sorted(prepared) == sorted(state.native._runtime_world_ids)
    assert state.manager.exit_play_mode()
    complete_transition(state)
    assert_authoring_restored(state)


def mutate_runtime_clone(state):
    """Failure may leave runtime changes, while the retained author graph stays intact."""
    remember_runtime_domains(state)
    identities = state.native._runtime_world_ids
    assert identities
    identity = int(identities[0])
    with _Infernux._RuntimeWorldScope(identity):
        runtime_scene = state.native.get_scene(state.scene.name)
        assert runtime_scene is not None and runtime_scene is not state.scene
        runtime_obj = runtime_scene.find("AuthorEnterWitness")
        assert runtime_obj is not None and runtime_obj is not state.obj
        runtime_obj.name = "PartialRuntimeMutation"


@pytest.mark.parametrize("phase", [
    "snapshot", "sprite", "isolation", "enter_notification", "domain", "domain_rejected",
    "project_warmup", "native_before", "native_after", "component_warmup", "play_notification",
])
def test_failed_enter_restores_authoring_and_can_enter_again(authoring_project, monkeypatch, phase):
    state = authoring_project
    from infernux.components.builtin.sprite_renderer import SpriteRenderer
    from infernux.debug import Debug, DebugConsole

    Debug.clear_console()

    def fail(*args, **kwargs):
        if phase in ("snapshot", "sprite", "enter_notification", "isolation", "domain"):
            # These boundaries precede graph materialization; never mutate authoring.
            remember_runtime_domains(state)
            assert not state.native._runtime_world_ids
        else:
            mutate_runtime_clone(state)
        raise RuntimeError(f"injected {phase} failure")

    with monkeypatch.context() as fault:
        if phase == "snapshot":
            state.manager.register_runtime_hidden_object(state.obj)
            fault.setattr(state.manager, "_save_scene_state", fail)
        elif phase == "sprite":
            initialize = SpriteRenderer.init_all_in_scene

            def initialize_once(scene):
                fault.setattr(SpriteRenderer, "init_all_in_scene", initialize)
                fail()

            fault.setattr(SpriteRenderer, "init_all_in_scene", initialize_once)
        elif phase == "isolation":
            from infernux.engine import component_restore

            def isolated_domain_then_fail(*args, **kwargs):
                from infernux.engine.runtime_worlds import current_world_runtime

                domain = current_world_runtime()
                assert domain is not None
                assert state.host._world_runtimes[domain.identity] is domain
                assert AssetManager._runtime_data_asset_cache() is domain.data_assets
                domain.data_assets["recovery-witness"] = object()
                fail()

            # The real realm exists before the runtime component graph is prepared.
            fault.setattr(component_restore, "_iter_prepare_python_component_records", isolated_domain_then_fail)
        elif phase in ("enter_notification", "play_notification"):
            notify = state.manager._notify_state_change

            def notify_then_fail(old, new):
                notify(old, new)
                if new.name == ("ENTERING" if phase == "enter_notification" else "PLAYING"):
                    fail()

            fault.setattr(state.manager, "_notify_state_change", notify_then_fail)
        elif phase in ("domain", "domain_rejected"):
            prepare = state.manager._prepare_loaded_scenes_for_play

            def prepare_then_fail():
                prepare()
                if phase == "domain_rejected":
                    assert not state.native._runtime_world_ids
                    return False
                fail()

            fault.setattr(state.manager, "_prepare_loaded_scenes_for_play", prepare_then_fail)
        elif phase == "project_warmup":
            fault.setattr(startup_warmup, "run_project_script_warmups", fail)
        elif phase == "component_warmup":
            fault.setattr(startup_warmup, "run_component_warmups", fail)
        else:
            class NativeStartFault:
                def __getattr__(self, name):
                    return getattr(state.native, name)

                def play(self):
                    if phase == "native_after":
                        state.native.play()
                    fail()

            fault.setattr(state.manager, "_get_scene_manager", lambda: NativeStartFault())
        assert state.manager.enter_play_mode()
        complete_transition(state)
        errors = DebugConsole.instance().get_filtered_entries(show_logs=False, show_warnings=False)
        expected = ("Play scripting-domain preparation was rejected" if phase == "domain_rejected"
                    else f"injected {phase} failure")
        assert any(expected in entry.message for entry in errors), "The failed preparation must be reported"
        assert state.manager.is_edit_mode, errors
        assert_authoring_restored(state)
        if phase == "snapshot":
            assert state.manager.is_runtime_hidden_object_id(state.obj.id)

    assert state.manager.enter_play_mode()
    complete_transition(state)
    assert state.manager.is_playing and state.native.is_playing()
    assert state.manager.exit_play_mode()
    complete_transition(state)
    assert_authoring_restored(state)


def test_enter_publishes_playing_only_after_native_start(authoring_project):
    state = authoring_project
    observed = []

    def observe(event):
        observed.append((event.new_state.name, state.native.is_playing()))
        if event.new_state.name == "ENTERING":
            assert not state.manager.is_edit_mode
            assert not state.files.save_current_scene()

    state.manager.add_state_change_listener(observe)
    assert state.manager.enter_play_mode()
    complete_transition(state)
    assert observed == [("ENTERING", False), ("PLAYING", True)]


@pytest.mark.parametrize("role", ["editor", "player", "headless"])
def test_play_progress_uses_the_editor_status_bar(authoring_project, monkeypatch, role):
    from infernux import application
    from infernux.engine.ui import busy_progress
    from infernux.engine.ui.engine_status import EngineStatus

    events = []
    set_status = EngineStatus.set

    def track_status(message, value=-1.0, *args, **kwargs):
        if kwargs.get("source") == "play_transition":
            events.append((value, message))
        return set_status(message, value, *args, **kwargs)

    monkeypatch.setattr(EngineStatus, "set", staticmethod(track_status))
    monkeypatch.setattr(busy_progress, "BusyProgress", lambda: pytest.fail("Play spawned a progress process"))
    state = authoring_project

    def capture_preparation():
        events.append("prepare")
        raise RuntimeError("Stop at the progress presentation boundary")

    monkeypatch.setattr(state.manager, "_save_scene_state", capture_preparation)
    # Restore the role before play_host unbinds the editor. Restoring it
    # afterwards would leave the next test in an editor without an asset database.
    with monkeypatch.context() as runtime:
        runtime.setattr(application, "_runtime_kind", role)
        assert state.manager.enter_play_mode()
        complete_transition(state)
    assert state.manager.is_edit_mode and not state.native.is_playing()
    if role == "editor":
        assert isinstance(events[0], tuple) and events[-1] == "prepare"
    else:
        assert events == ["prepare"]


@pytest.mark.parametrize("restore_failure", ["rejected", "raised", "notification"])
def test_failed_enter_with_failed_rollback_retains_snapshot(authoring_project, monkeypatch, restore_failure):
    state = authoring_project

    def fail(**kwargs):
        raise RuntimeError("injected warmup failure")

    with monkeypatch.context() as fault:
        fault.setattr(startup_warmup, "run_project_script_warmups", fail)
        def reject_restore(*args):
            if restore_failure == "raised":
                raise RuntimeError("injected authoring recovery failure")
            return False

        if restore_failure == "notification":
            notify = state.manager._notify_state_change

            def reject_edit(old, new):
                if new is PlayModeState.EDIT:
                    raise RuntimeError("injected authoring notification failure")
                notify(old, new)

            fault.setattr(state.manager, "_notify_state_change", reject_edit)
        else:
            fault.setattr(state.manager, "_restore_loaded_scenes_after_play", reject_restore)
        assert state.manager.enter_play_mode()
        complete_transition(state)
        assert state.manager.state is PlayModeState.RECOVERY_REQUIRED
        assert not state.native.is_playing() and not state.runner.is_busy
        assert state.manager._scene_backups
        assert Material._suppress_auto_save and RenderEffect._suppress_auto_save
        assert not state.files.save_current_scene()
        assert state.path.read_bytes() == state.original_bytes
    assert state.manager.exit_play_mode()
    complete_transition(state)
    assert_authoring_restored(state)


def test_not_ready_warmup_is_not_a_failed_play(authoring_project, monkeypatch):
    state = authoring_project
    calls = []

    class NotReady:
        def _infernux_startup_warmup(self):
            calls.append(True)
            return False

    warmup = startup_warmup.run_component_warmups

    def invoke_actual_hook(*args, **kwargs):
        return warmup([NotReady()], scope="editor-play", project_path=kwargs["project_path"])

    monkeypatch.setattr(startup_warmup, "run_component_warmups", invoke_actual_hook)
    assert state.manager.enter_play_mode()
    complete_transition(state)
    assert calls and state.manager.is_playing and state.native.is_playing()
    assert state.manager.exit_play_mode()
    complete_transition(state)
    assert_authoring_restored(state)


def test_failed_second_scene_preparation_restores_every_resident(authoring_project, monkeypatch):
    state = authoring_project
    from infernux.engine.interaction import DocumentRegistry

    secondary = state.native.create_scene("SecondEnterScene")
    secondary_obj = secondary.create_game_object("SecondAuthorWitness")
    path = state.path.parent / "Second.scene"
    path.write_text(secondary.serialize_asset(), encoding="utf-8")
    original_bytes = path.read_bytes()
    database = AssetManager._asset_database
    assert database.import_asset(str(path)).succeeded
    state.files.register_loaded_scene(secondary, str(path))
    registry = DocumentRegistry.instance()
    document_id = state.files.document_id_for_scene(secondary)
    registry.mark_changed(document_id)
    document = registry.require(document_id)
    revision = (document.revision, document.saved_revision)
    authored = secondary.serialize_asset()
    assert state.files.activate_loaded_scene(state.scene)
    from infernux.engine import component_restore

    prepare = component_restore.publish_prepared_scene_python_components
    created = []
    runtime_worlds = []

    def prepare_then_fail(runtime_scene, *args, **kwargs):
        result = prepare(runtime_scene, *args, **kwargs)
        if runtime_scene.name == secondary.name:
            assert runtime_scene is not secondary
            assert int(state.native._current_runtime_world_id) != int(state.native._authoring_runtime_world_id)
            primary = state.native.get_scene(state.scene.name)
            assert primary is not state.scene
            primary.find("AuthorEnterWitness").name = "PartialPrimary"
            runtime_scene.find("SecondAuthorWitness").name = "PartialSecondary"
            created.append(state.native.create_scene("RuntimeSceneDuringEnter").world_id)
            runtime_worlds.append(int(state.native._current_runtime_world_id))
            remember_runtime_domains(state)
            raise RuntimeError("second resident preparation failed after mutation")
        return result

    monkeypatch.setattr(component_restore, "publish_prepared_scene_python_components", prepare_then_fail)
    assert state.manager.enter_play_mode()
    complete_transition(state)
    assert_authoring_restored(state)
    assert created and runtime_worlds
    assert state.native.get_scene_by_world_id(secondary.world_id) is secondary
    assert secondary.find("SecondAuthorWitness") is secondary_obj
    assert secondary.serialize_asset() == authored
    assert path.read_bytes() == original_bytes
    assert (document.revision, document.saved_revision) == revision
    assert all(state.native.get_scene_by_world_id(world_id) is None for world_id in created)
    assert state.native.get_active_scene() is state.scene
