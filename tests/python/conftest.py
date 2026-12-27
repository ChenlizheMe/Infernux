"""Shared fixtures for Infernux integration tests.

All tests use the real C++ backend (infernux.lib). No fake/mock objects.

Session-scoped ``engine`` fixture (autouse) initialises Vulkan + SDL once for
the entire test run — every test executes with the real C++ engine running.
Per-function ``scene`` fixture creates a fresh Scene for each test.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# Acceptance helpers live in the repository's tests package.  Pytest may
# choose ``tests/python`` as the import root, so make the repository root
# explicit instead of relying on the caller's working directory.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

# MCP is a real external InxPackage. Unit tests import its source checkout
# explicitly; production discovers the same code only after package installation
# adds Packages/<reference>/editor to the preload import path.
_MCP_PLUGIN_RUNTIME = (
    Path(__file__).resolve().parents[2]
    / "external"
    / "plugins"
    / "infernux_mcp"
    / "package"
    / "editor"
)
if str(_MCP_PLUGIN_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_MCP_PLUGIN_RUNTIME))

from infernux.lib import (
    Infernux as NativeEngine,
    LogLevel,
    SceneManager,
    Vector3,
    Physics,
    InputManager,
    RenderPipelineCallback,
    native_dir,
)
from infernux.resources import resources_path, engine_ui_font_path, engine_font_cjk_path, engine_mono_font_path
from infernux.input import Input
from infernux.components._component_lifecycle import RuntimeExecutionScheduler
from infernux.engine.runtime_change_journal import RuntimeFrameBarrier


@pytest.fixture
def isolated_author_data_types():
    from unittest.mock import patch
    from infernux.components import serializable_object

    with patch.dict(serializable_object._AUTHOR_SERIALIZABLE_REGISTRY):
        yield


@pytest.fixture(autouse=True)
def _reset_editor_interaction_state():
    """Prevent process-wide editor interaction state from leaking across tests."""
    from infernux.engine.interaction import (
        ClipboardService,
        DocumentRegistry,
        EditorInteractionCore,
    )

    previous_core = EditorInteractionCore._instance
    from infernux.core.asset_load_reporting import asset_load_error_presenter, set_asset_load_error_presenter
    from infernux.engine.ui.asset_load_errors import AssetLoadErrors
    from infernux.engine.play_mode import PlayModeManager
    from infernux.engine.resources_manager import ResourcesManager
    from infernux.core.material import Material
    from infernux.renderstack.render_effect import RenderEffect

    previous_errors = AssetLoadErrors.instance(), asset_load_error_presenter()
    previous_save_suppression = Material._suppress_auto_save, RenderEffect._suppress_auto_save

    # PlayModeManager is a process singleton, but most tests construct a
    # short-lived manager for their own scenario.  Keeping that manager alive
    # makes editor-only preview behavior depend on test order.
    PlayModeManager._instance = None
    previous_resources = ResourcesManager._instance
    ResourcesManager._instance = None
    registry = DocumentRegistry()
    clipboard = ClipboardService()
    try:
        yield registry
    finally:
        from infernux.engine.ui.asset_resource_preview import (
            release_all_preview_authoring,
        )
        from infernux.core.assets import AssetManager
        from infernux.particle.artifact import ParticleArtifactRegistry

        current_core = EditorInteractionCore._instance
        if current_core is not None and current_core is not previous_core:
            current_core.shutdown()
        release_all_preview_authoring()
        AssetManager.flush()
        ParticleArtifactRegistry.clear()
        # Never publish a test-owned manager into the next test.  The native
        # session fixture does not require a Python PlayModeManager; tests that
        # need one create it explicitly and own it for that test.
        PlayModeManager._instance = None
        ResourcesManager._instance = previous_resources
        # An inspector's mock database must not receive later import failures.
        AssetLoadErrors._instance = previous_errors[0]
        set_asset_load_error_presenter(previous_errors[1])
        # A failed transition test can deliberately leave its manager in a
        # recovery state. Its process-wide save policy belongs to that test.
        Material._suppress_auto_save, RenderEffect._suppress_auto_save = previous_save_suppression
        EditorInteractionCore._instance = previous_core
        registry.clear()
        clipboard.clear(reason="test_teardown")
        if DocumentRegistry._instance is registry:
            DocumentRegistry._instance = None
        if ClipboardService._instance is clipboard:
            ClipboardService._instance = None


# ── session-scoped engine (Vulkan + SDL, created once for ALL tests) ─────

@pytest.fixture(scope="session", autouse=True)
def engine():
    """Start the real C++ engine with a tiny off-screen window.

    ``autouse=True`` ensures every test in the suite runs with the engine
    initialised — Vulkan renderer, SDL window, physics world, and input
    subsystem are all live.
    """
    # Native authoring paths are canonical. Resolve the disposable project
    # once, including Windows TEMP paths using an 8.3 name or junction.
    project = str(Path(tempfile.mkdtemp(prefix="infernux_test_")).resolve())
    os.makedirs(os.path.join(project, "ProjectSettings"), exist_ok=True)

    eng = NativeEngine(native_dir)
    eng.set_log_level(LogLevel.Warn)
    # Fit complete popup menus and multi-axis fields at the editor font size.
    eng.init_renderer(320, 180, project, resources_path)
    eng.set_gui_fonts(engine_ui_font_path, engine_font_cjk_path, engine_mono_font_path, 16)
    # The suite runs as the editor; install the editor's asset observer as
    # Engine.__init__ does for the editor role.
    from infernux.core.asset_editor_hooks import set_asset_editor_observer
    from infernux.engine.ui.asset_editor_observer import EditorAssetObserver
    set_asset_editor_observer(EditorAssetObserver())
    try:
        yield eng
    finally:
        # Full native cleanup. The historical heap corruption here was fixed by
        # (a) SceneManager::Shutdown() destroying all scenes inside Cleanup()
        #     before PhysicsWorld::Shutdown(), and
        # (b) leaking the scene/physics/asset singletons so no engine teardown
        #     ever runs during C++ static destruction.
        # Running cleanup in CI is intentional: it is the regression test for
        # that fix.
        try:
            eng.cleanup()
        finally:
            # The native engine is pointed at this disposable project. Cleaning
            # that directory is sufficient and never touches tracked resources.
            shutil.rmtree(project, ignore_errors=True)


@pytest.fixture(scope="session")
def runtime_scheduler(engine):
    """Install the same shared Python lifecycle owner used by Editor and Player."""
    scheduler = RuntimeExecutionScheduler(name="pytest-native", native_bridge=True)
    manager = SceneManager.instance()
    try:
        yield scheduler
    finally:
        manager.clear_runtime_lifecycle_callbacks()
        scheduler.clear()
        scheduler.unbind_native_bridge()


@pytest.fixture
def editor_project(engine):
    from infernux.engine.project_context import using_project_root

    with using_project_root(engine.get_asset_database().project_root) as root:
        yield root


def install_runtime_scheduler_bridge(runtime_scheduler, *, reset_callbacks=True):
    """Wire native callbacks to one actual owner, retaining peer work on a switch."""
    from infernux.lib import _Infernux

    manager = SceneManager.instance()
    if reset_callbacks:
        manager.clear_runtime_lifecycle_callbacks()
    runtime_scheduler.end_native_frame()
    with _Infernux._RuntimeWorldScope(runtime_scheduler.world_id):
        manager.set_runtime_lifecycle_callbacks(
            runtime_scheduler.begin_native_frame,
            lambda delta: runtime_scheduler.execute_native_phase("fixed_update", delta),
            lambda delta: runtime_scheduler.execute_native_phase("update", delta),
            lambda delta: runtime_scheduler.execute_native_phase("late_update", delta),
            runtime_scheduler.execute_native_editor_update,
            runtime_scheduler.end_native_frame,
        )
    def consume_barrier(native_barrier):
        barrier = RuntimeFrameBarrier.from_native(native_barrier)
        if barrier == RuntimeFrameBarrier.RENDER_SUBMITTED:
            runtime_scheduler.consume_runtime_changes(barrier)
            return
        changes = runtime_scheduler.consume_native_barrier(barrier)
        if changes is not None and barrier == RuntimeFrameBarrier.TRANSFORM_TO_PHYSICS:
            runtime_scheduler.execute_native_phase(
                "physics_pre_step", manager.get_fixed_time_step()
            )
        elif changes is not None and barrier == RuntimeFrameBarrier.ANIMATION_EVALUATION:
            runtime_scheduler.execute_native_phase("animation_update", manager.get_frame_delta_time())
        elif changes is not None and barrier == RuntimeFrameBarrier.PHYSICS_TO_TRANSFORM:
            runtime_scheduler.execute_native_phase(
                "physics_post_step", manager.get_fixed_time_step()
            )

    manager.set_runtime_frame_barrier_callback(consume_barrier)
    manager.set_runtime_result_consumer_callback(runtime_scheduler.resume_native_result_boundary)
    runtime_scheduler.bind_native_bridge(manager)


class _HostResumePipeline(RenderPipelineCallback):
    """No Scene or Game work belongs to the tick between two test owners."""

    def render(self, context, camera):
        pass


@pytest.fixture(autouse=True)
def _restore_native_host(engine, runtime_scheduler):
    """Return the shared host to an active frame boundary for each test."""
    install_runtime_scheduler_bridge(runtime_scheduler)
    # Exit leaves the driver suspended until the owner calls Run or Tick.
    # Restore the bridge first so callbacks belong to the incoming host.
    if engine.exit_requested:
        engine.set_render_pipeline(_HostResumePipeline())
        try:
            engine.tick(0.0)
        finally:
            engine.set_render_pipeline(None)
    # The default Game panel subscription is owned by the shared host, not by
    # a Scene. Unloading the test's last camera can still retain its front image.
    game_enabled = engine.is_game_camera_enabled()
    try:
        yield runtime_scheduler
    finally:
        engine.set_game_camera_enabled(game_enabled)


@pytest.fixture()
def scene(engine):
    """Create a disposable World fixture and unload every Scene it creates."""
    sm = SceneManager.instance()
    baseline_scenes = tuple(
        sm.get_scene_at(index) for index in range(int(sm.scene_count))
    )
    baseline_world_ids = {
        int(loaded.world_id) for loaded in baseline_scenes if loaded is not None
    }
    baseline_active = sm.get_active_scene()
    baseline_active_world_id = (
        int(baseline_active.world_id) if baseline_active is not None else 0
    )
    sc = sm.create_scene("pytest_scene")
    sm.set_active_scene(sc)
    yield sc
    # Ensure play mode is stopped (no-op if already stopped)
    if sm.is_playing():
        sm.stop()
    # Additive Scenes are peers in one physics World. Tests using this fixture
    # own every Scene created after entry, including extra round-trip Scenes.
    # Preserve the engine's initial Scene and any explicit outer fixture.
    for index in range(int(sm.scene_count) - 1, -1, -1):
        loaded = sm.get_scene_at(index)
        if loaded is not None and int(loaded.world_id) not in baseline_world_ids:
            sm.unload_scene(loaded)
    remaining = {
        int(sm.get_scene_at(index).world_id): sm.get_scene_at(index)
        for index in range(int(sm.scene_count))
    }
    if baseline_active_world_id in remaining:
        sm.set_active_scene(remaining[baseline_active_world_id])
    # A single-scene commit is allowed to retire a pre-existing Scene. No Scene
    # created by this fixture may survive, regardless of that operation.
    assert set(remaining) <= baseline_world_ids


@pytest.fixture
def scene_locator(scene):
    """Record selection history under an actual scene document owner."""
    from infernux.engine.interaction import DocumentRegistry
    from infernux.engine.scene_manager import SceneFileManager

    previous = SceneFileManager.instance()
    files = SceneFileManager()
    try:
        document_id = files.register_loaded_scene(scene, "")
        assert files.activate_loaded_scene(scene)
        yield DocumentRegistry.instance().locate(document_id)
    finally:
        files.unregister_loaded_scene(scene)
        SceneFileManager._instance = previous


# ── per-test C++ rigidbody via scene ─────────────────────────────────────

@pytest.fixture
def cpp_rigidbody(scene):
    """Create a C++ Rigidbody through a real scene GameObject."""
    go = scene.create_game_object("_rb_fixture")
    return go.add_component("Rigidbody")


@pytest.fixture(autouse=True)
def _reset_input_state():
    """Reset Input focus state between every test."""
    InputManager.instance().reset_all()
    InputManager.instance().set_editor_cursor_capture_allowed(True)
    InputManager.instance().set_editor_game_viewport((0, 0, 64, 64), (0, 0, 64, 64))
    Input._game_focused = True
    Input._automation_game_input_depth = 0
    Input._game_viewport_origin = (0.0, 0.0)
    yield
    InputManager.instance().reset_all()
    InputManager.instance().set_editor_cursor_capture_allowed(True)
    InputManager.instance().set_editor_game_viewport((0, 0, 64, 64), (0, 0, 64, 64))
    Input._game_focused = True
    Input._automation_game_input_depth = 0
    Input._game_viewport_origin = (0.0, 0.0)


@pytest.fixture(autouse=True)
def _reset_physics_state(engine):
    """Keep process-wide physics settings isolated between tests."""
    earth_gravity = Vector3(0.0, -9.81, 0.0)
    Physics.set_gravity(earth_gravity)
    yield
    Physics.set_gravity(earth_gravity)


# Shared real Python companion for native-host Play recovery tests.
@pytest.fixture
def play_host(engine, monkeypatch):
    """Attach the production Python owner to CI's existing native Engine."""
    import infernux.application as application_state
    from infernux.application import Application
    from infernux.components._component_lifecycle import RuntimeExecutionScheduler
    from infernux.engine.engine import Engine
    from infernux.lib import RuntimeMode
    from infernux.renderstack.render_stack import RenderStack

    host = Engine.__new__(Engine)
    host._screen_ui_submission = None
    host._engine = engine
    host._mode = RuntimeMode.Graphical
    host._application_role = "editor"
    host._play_mode_manager = None
    host._player_runtime = None
    host._resources_manager = None
    host._next_reload_poll_time = 0.0
    host._reload_poll_interval = 1.0 / 60.0
    host._world_runtimes = {}
    host._runtime_world_session = None
    host._authoring_scheduler = RuntimeExecutionScheduler(name="pytest-play-recovery", native_bridge=True)
    host._initialize_work_runtime(engine.frame_work, accepting=True)
    native = SceneManager.instance()
    with monkeypatch.context() as globals_state:
        for name in ("_engine_ref", "_runtime_kind", "_exit_code", "_player_install_root"):
            globals_state.setattr(application_state, name, getattr(application_state, name))
        globals_state.setattr(RenderStack, "_scene_instances", dict(RenderStack._scene_instances))
        Application._bind_engine(host, "editor")
        try:
            host._install_pre_scene_time_callback()
            yield host
        finally:
            try:
                if host._runtime_world_session is not None:
                    host._runtime_world_session.close()
                host._shutdown_work_runtime()
                assert native._collect_retired_runtime_worlds()
                assert host._runtime_world_session is None
                assert not host._world_runtimes
            finally:
                engine._set_runtime_frame_callbacks(None, None)
                native._set_runtime_world_retirement_callbacks(None, None)
                native.clear_runtime_lifecycle_callbacks()
                host._authoring_scheduler.end_native_frame()
                host._authoring_scheduler.unbind_native_bridge()
                host._authoring_scheduler.clear()
                host._runtime_scene_manager = None
                # Match Engine.exit after world/work retirement, while this
                # Python owner is still bound to its native compute lease.
                from infernux.compute import _release_engine_resources
                _release_engine_resources()
                Application._unbind_engine(host)
                host._engine = None


@pytest.fixture
def callback_scope():
    """Own subscriptions for test components which deliberately have no Scene."""
    from contextlib import closing
    from infernux.execution import ExecutionScope

    with closing(ExecutionScope()) as scope, scope.activate():
        yield scope
