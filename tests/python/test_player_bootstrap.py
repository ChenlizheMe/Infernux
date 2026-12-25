from __future__ import annotations

import sys
import types
import ast
from contextlib import ExitStack
from pathlib import Path

import pytest


def _runtime_contract(tmp_path):
    from infernux.engine.player_service_graph import (
        PlayerRuntimeAssetCatalog,
        RuntimeFeatureSet,
        RuntimeFlavor,
        RuntimeProductManifest,
        player_manifest_service_section,
        runtime_policy_for,
    )

    flavor = RuntimeFlavor.PLAYER_RELEASE
    features = RuntimeFeatureSet()
    document = {
        "$schema": "infernux.player_runtime_manifest",
        "product": {"flavor": flavor.value},
        "features": features.to_manifest(),
        "runtime_policy": runtime_policy_for(flavor).to_manifest(),
        "services": player_manifest_service_section(flavor, features),
    }
    return (
        RuntimeProductManifest.from_document(document),
        PlayerRuntimeAssetCatalog.from_documents(
            str(tmp_path),
            {"artifacts": []},
            {"entries": []},
        ),
    )


def _stub_engine_status(monkeypatch):
    module = types.ModuleType("infernux.engine.ui.engine_status")

    class EngineStatus:
        @classmethod
        def set(cls, *_args, **_kwargs):
            pass

        @classmethod
        def clear(cls, *_args, **_kwargs):
            pass

    module.EngineStatus = EngineStatus
    monkeypatch.setitem(sys.modules, "infernux.engine.ui.engine_status", module)


def test_catalog_read_overlaps_renderer_but_publishes_on_owner(tmp_path, monkeypatch):
    import threading
    from infernux.engine import player_bootstrap, runtime_type_registry

    boot = player_bootstrap.PlayerBootstrap.__new__(player_bootstrap.PlayerBootstrap)
    boot.project_path = str(tmp_path)
    boot.window_width, boot.window_height = 1280, 720
    boot._runtime_manifest, catalog = _runtime_contract(tmp_path)
    boot._runtime_catalog = None
    owner = threading.get_ident()
    started, release = threading.Event(), threading.Event()
    calls = []

    def read():
        assert threading.get_ident() != owner
        started.set()
        assert release.wait(5)
        calls.append("read")
        return catalog

    def initialize(**kwargs):
        assert threading.get_ident() == owner
        assert started.wait(5)
        assert boot._runtime_catalog is None
        calls.append("renderer")
        release.set()

    boot.engine = types.SimpleNamespace(init_renderer=initialize)
    boot._read_runtime_asset_catalog = read
    monkeypatch.setattr(player_bootstrap, "_plog", lambda text: None)
    monkeypatch.setattr(runtime_type_registry, "install_runtime_type_registry",
                        lambda path: calls.append(threading.get_ident()))
    boot._start_renderer()
    boot._load_runtime_asset_catalog()
    assert calls == ["renderer", "read", owner]
    assert boot._runtime_catalog is catalog


def test_catalog_failure_reaches_startup_before_plugins(tmp_path):
    from infernux.engine.player_bootstrap import PlayerBootstrap

    boot = PlayerBootstrap.__new__(PlayerBootstrap)
    boot.project_path = str(tmp_path)
    boot.window_width, boot.window_height = 1280, 720
    boot._runtime_catalog = None
    boot.engine = types.SimpleNamespace(init_renderer=lambda **kwargs: None)

    def invalid():
        raise RuntimeError("Broken catalog")

    boot._read_runtime_asset_catalog = invalid
    with pytest.raises(RuntimeError, match="Broken catalog"):
        boot._start_renderer()
    assert boot._runtime_catalog is None


def test_idle_player_enters_only_worlds_with_scene_work(monkeypatch):
    from contextlib import contextmanager
    from infernux.engine import player_runtime

    calls = []

    @contextmanager
    def scope(identity):
        calls.append(("enter", identity))
        yield
        calls.append(("leave", identity))

    def domain(identity):
        service = types.SimpleNamespace(is_load_pending=identity == 2,
                                        process_pending_load=lambda: calls.append(("load", identity)))
        return types.SimpleNamespace(scene_loads=types.SimpleNamespace(_runtime_scene_service=service))

    ns = types.SimpleNamespace
    engine = ns(_world_runtimes={i: domain(i) for i in (1, 2)})
    monkeypatch.setattr(player_runtime, "Application", ns(_current_engine=lambda: engine))
    monkeypatch.setattr(player_runtime, "lib", ns(
        SceneManager=ns(instance=lambda: ns(_runtime_world_ids=(1, 2))),
        _Infernux=ns(_RuntimeWorldScope=scope),
    ))
    session = ns(_compilation=None, _startup_physics_ready=True,
                 _initial_scene_loading=False, _membership_warmup_frames=0, is_playing=True,
                 _advance_activation=lambda: None, _publish_ready_content=lambda: None)
    player_runtime.PlayerRuntimeSession.prepare_frame(session)
    assert calls == [("enter", 2), ("load", 2), ("leave", 2)]


@pytest.mark.parametrize("gpu", [True, False])
def test_player_prepares_gpu_archive_once_before_play(monkeypatch, tmp_path, gpu):
    import infernux.lib as lib
    from infernux.engine import platform_player_bootstrap, startup_warmup
    from infernux.engine.player_runtime import PlayerRuntimeSession

    calls = []
    ns = types.SimpleNamespace
    archive = str(tmp_path / "InxPhyGpu.bin") if gpu else None
    results = iter((False, True) if gpu else ())
    monkeypatch.setattr(lib, "Physics", ns(
        _prepare_startup_gpu_programs=calls.append,
        _poll_startup_gpu_programs=lambda: next(results),
    ))
    monkeypatch.setattr(startup_warmup, "player_startup_warmup_records", lambda _: ())
    monkeypatch.setattr(platform_player_bootstrap, "read_project_json", lambda _: [])
    session = ns(_native_engine=ns(has_renderer=True), _runtime_catalog=None,
                 _scene_service=ns(configure_compilation=lambda _: None),
                 _initial_scene_loading=False, _advance_activation=lambda: None, is_playing=False)
    PlayerRuntimeSession.configure_startup_warmup(session, str(tmp_path), archive)
    assert calls == ([archive] if gpu else [])
    for ready in (not gpu, True, True):
        PlayerRuntimeSession.prepare_frame(session)
        assert session._compilation.physics_ready is ready
        assert session._startup_physics_ready is ready
    assert calls == ([archive] if gpu else [])


@pytest.mark.parametrize("host", ["desktop", "web"])
def test_plugin_preload_resolves_cooked_assets_before_scene_startup(monkeypatch, tmp_path, host):
    from infernux.application import Application
    from infernux.engine.player_bootstrap import PlayerBootstrap
    from infernux.engine.player_runtime import PlayerRuntimeSession
    from infernux.engine.player_service_graph import PlayerRuntimeAssetCatalog
    from infernux.engine.project_context import using_project_root
    from infernux.plugins import PluginManager

    cooked = tmp_path / "Library/Artifacts/Blob/preload-guid.txt"
    cooked.parent.mkdir(parents=True)
    cooked.write_text("cooked preload resource", encoding="utf-8")
    # A loose file without a frozen binding must not become a Player asset.
    decoy = tmp_path / "Assets/Data/not-exported.txt"
    decoy.parent.mkdir(parents=True)
    decoy.write_text("not exported", encoding="utf-8")
    runtime_decoy = tmp_path / "infernux/resources/shaders/builtin.vert"
    runtime_decoy.parent.mkdir(parents=True)
    runtime_decoy.write_text("not a Content payload", encoding="utf-8")
    manifest, _ = _runtime_contract(tmp_path)
    catalog = PlayerRuntimeAssetCatalog.from_documents(
        str(tmp_path),
        {
            "artifacts": [
                {
                    "runtime_artifact_id": "content:preload-guid",
                    "package": "Content.inxpkg",
                    "runtime_path": "Library/Artifacts/Blob/preload-guid.txt",
                    "asset_guid": "preload-guid",
                    "dependencies": [],
                },
                {
                    "runtime_artifact_id": "runtime:builtin",
                    "package": "Runtime.inxrt",
                    "runtime_path": "infernux/resources/shaders/builtin.vert",
                    "asset_guid": "builtin-guid",
                    "dependencies": [],
                }
            ]
        },
        {
            "entries": [
                {
                    "guid": "preload-guid",
                    "runtime_path": "Assets/Data/preload.txt",
                    "primary_runtime_artifact_id": "content:preload-guid",
                    "runtime_artifact_ids": ["content:preload-guid"],
                },
                {
                    "guid": "builtin-guid",
                    "primary_runtime_artifact_id": "runtime:builtin",
                    "runtime_artifact_ids": ["runtime:builtin"],
                }
            ]
        },
    )
    from infernux.engine import player_service_graph

    assert catalog.query_asset_guids(r"assets\Data\preload.txt", exact=True) == ("preload-guid",)
    assert catalog.query_asset_guids("preload-guid", exact=True) == ("preload-guid",)
    alternate_case = ("preload-guid",) if player_service_graph.os.name == "nt" else ()
    assert catalog.query_asset_guids("Assets/data/PRELOAD.TXT", exact=True) == alternate_case
    assert catalog.query_asset_guids("Assets/data/PRELOAD.TXT") == alternate_case
    assert catalog.query_asset_guids("Assets/data") == alternate_case
    assert catalog.query_asset_guids("assets/DATA/*.TXT") == ("preload-guid",)

    resolutions = []
    with monkeypatch.context() as observe:
        observe.setattr(player_service_graph, "resolved_path", lambda path: resolutions.append(path))
        observe.setattr(player_service_graph.os.path, "isfile", lambda path: resolutions.append(path))
        assert catalog.resolve_guid("preload-guid") == str(cooked.resolve())
        assert catalog.resolve_guid("builtin-guid") is None
        assert catalog.resolve_guid("unknown-guid") is None
    assert not resolutions
    session = PlayerRuntimeSession(
        asset_database=object(),
        scheduler=types.SimpleNamespace(),
        scene_service=types.SimpleNamespace(bind_runtime_catalog=lambda _catalog: None,
                                            configure_compilation=lambda _compilation: None),
    )

    class PreloadObserved(Exception):
        pass

    def preload(*_args, **kwargs):
        assert kwargs["runtime"] is True
        assert not (tmp_path / "Assets/Data/preload.txt").exists()
        assert (
            Path(Application.asset_path("Assets/Data/preload.txt")).read_text(encoding="utf-8")
            == "cooked preload resource"
        )
        with pytest.raises(FileNotFoundError):
            Application.asset_path("Assets/Data/not-exported.txt")
        raise PreloadObserved

    monkeypatch.setattr(PluginManager, "startup", preload)
    from infernux.core.assets import AssetManager
    import infernux.application as application_state

    state = ExitStack()
    state.enter_context(using_project_root(str(tmp_path)))
    globals_state = state.enter_context(monkeypatch.context())
    for name in ("_engine_ref", "_runtime_kind", "_exit_code", "_player_install_root"):
        globals_state.setattr(application_state, name, getattr(application_state, name))
    for name in ("_engine", "_asset_database", "_registry"):
        globals_state.setattr(AssetManager, name, getattr(AssetManager, name))
    try:
        if host == "desktop":
            bootstrap = PlayerBootstrap.__new__(PlayerBootstrap)
            bootstrap.engine = types.SimpleNamespace(get_player_runtime=lambda: session)
            bootstrap.project_path = str(tmp_path)
            bootstrap._runtime_manifest = manifest
            bootstrap._runtime_catalog = catalog
            for name in (
                "_force_player_mode",
                "_load_runtime_contract",
                "_init_engine",
                "_pump_startup_events",
                "_load_runtime_asset_catalog",
            ):
                monkeypatch.setattr(bootstrap, name, lambda: None)
            run = bootstrap.run
        else:
            settings = tmp_path / "ProjectSettings"
            settings.mkdir(exist_ok=True)
            (settings / "BuildSettings.json").write_text('{"player_initial_world_count": 1}', encoding="utf-8")
            library = tmp_path / "Library"
            library.mkdir(exist_ok=True)
            (library / "RuntimeTypeRegistry.json").write_text('{"types": []}', encoding="utf-8")
            (library / "SceneCompilation.json").write_text('[]', encoding="utf-8")
            template = Path(__file__).resolve().parents[2] / ("external/plugins/infernux_web/native/bootstrap.py")
            tree = ast.parse(template.read_text(encoding="utf-8"))
            function = next(
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "_prepare_player_runtime"
            )
            from infernux.resources import engine_font_cjk_path, engine_font_path
            from infernux.lib import _Infernux

            fonts = []
            frame_work = _Infernux._FrameWorkOwner()
            compute_host = object()
            web_host = types.SimpleNamespace(
                screen_ui_set_default_font=lambda *paths: fonts.append(paths),
                frame_work=lambda: frame_work,
                acquire_compute_host=lambda: compute_host,
            )
            monkeypatch.setitem(sys.modules, "_InfernuxWebHost", web_host)
            process_input = object()
            namespace = {
                "_player_session": None,
                "_prepare_player_asset_contract": lambda: None,
                "_runtime_data_root": str(tmp_path),
                "_player_asset_database": session.get_asset_database(),
                "_player_runtime_manifest": manifest,
                "_player_runtime_catalog": catalog,
                "_process_screen_ui_events": process_input,
            }

            def create_host(**kwargs):
                assert kwargs == {
                    "asset_database": session.get_asset_database(),
                    "frame_work": frame_work,
                    "compute_host": compute_host,
                    "process_input": process_input,
                    "native_services": web_host,
                    "initial_world_count": 1,
                }
                session._infernux_compute_host = compute_host
                session.get_player_runtime = lambda: session
                return session

            monkeypatch.setattr(
                "infernux.engine.platform_player_host.PlatformPlayerHost",
                create_host,
            )
            exec(
                compile(ast.Module(body=[function], type_ignores=[]), str(template), "exec"),
                namespace,
            )
            run = namespace["_prepare_player_runtime"]
        with pytest.raises(PreloadObserved):
            run()
        if host == "web":
            assert fonts == [(engine_font_path, engine_font_cjk_path)]
            assert session._infernux_compute_host is compute_host
    finally:
        try:
            AssetManager.release_engine(session)
            Application._unbind_engine(session)
            session._shutdown_work_runtime()
            session.release_content()
            session._frame_work.stop()
        finally:
            state.close()


def test_player_activates_initial_scene_without_editor_deferred_tasks(monkeypatch):
    from infernux.engine.player_bootstrap import PlayerBootstrap
    from infernux.engine.player_gui import PlayerGUI
    from infernux.engine.deferred_task import DeferredTaskRunner

    _stub_engine_status(monkeypatch)

    def reject_deferred(*_args, **_kwargs):
        pytest.fail("Player activation must not submit an Editor deferred task")

    monkeypatch.setattr(DeferredTaskRunner, "submit", reject_deferred)
    activated = []
    bootstrap = PlayerBootstrap.__new__(PlayerBootstrap)
    bootstrap._activate_initial_scene_for_play = lambda: activated.append(True) or True
    bootstrap._player_gui = PlayerGUI(
        types.SimpleNamespace(_track_runtime_input_view=lambda _view: None),
        activate_play=bootstrap._activate_initial_scene_for_play,
    )

    assert bootstrap._player_gui.begin_play_when_ready()
    assert bootstrap._player_gui.begin_play_when_ready()
    assert activated == [True]
    assert bootstrap._player_gui._play_started
    assert not bootstrap._player_gui._play_start_failed


@pytest.mark.parametrize("final_item", ["video", "image"])
def test_splash_requests_one_hidden_game_output_per_size_until_play(monkeypatch, final_item):
    from infernux import lib
    from infernux.engine.player_bootstrap import PlayerBootstrap
    from infernux.engine.player_gui import PlayerGUI

    _stub_engine_status(monkeypatch)
    monkeypatch.setattr(lib, "SceneManager", types.SimpleNamespace(
        instance=lambda: types.SimpleNamespace(_authoring_runtime_world_id=37),
    ))
    calls = []
    engine = types.SimpleNamespace(
        _track_runtime_input_view=lambda view: None,
        set_game_camera_enabled=lambda value: calls.append(("enabled", value)),
        resize_game_render_target=lambda w, h, **kw: None,
        _request_game_screen=lambda key, world, w, h, **kw: calls.append((key, world, w, h, kw["hidden"])),
        _release_game_screen=lambda key: calls.append(("release", key)),
    )
    boot = PlayerBootstrap.__new__(PlayerBootstrap)
    boot.engine = engine
    boot._runtime_manifest = types.SimpleNamespace(require_service=lambda name: None)
    boot.splash_items = [dict(type=final_item, path="intro", layout="cover", duration=3, fade_in=0, fade_out=0)]
    boot._setup_game_camera()
    panel = PlayerGUI(engine, splash_items=boot.splash_items, activate_play=lambda: calls.append("play") or True)
    panel._render_scale = 1
    panel._render_output = {"width": 0, "height": 0, "filter": "nearest"}
    panel._prepare_game_target(640, 480)
    panel._prepare_game_target(640, 480)
    panel._prepare_game_target(800, 600)
    assert not panel.begin_play_when_ready()
    if final_item == "video":
        panel._splash = None  # on_render releases the finished video before the next GUI frame
    else:
        panel._splash._holding_image = True
    assert panel.begin_play_when_ready()
    panel._prepare_game_target(960, 540)
    assert calls == [
        ("enabled", False), ("player/startup", 37, 640, 480, True),
        ("player/startup", 37, 800, 600, True), ("enabled", True),
        ("release", "player/startup"), "play",
    ]


def test_player_runtime_session_does_not_construct_editor_managers(tmp_path):
    from infernux.engine.player_bootstrap import PlayerBootstrap

    class RuntimeSession:
        def configure_runtime_contract(self, _manifest, _catalog):
            return None

    class Engine:
        def get_player_runtime(self):
            return RuntimeSession()

    bootstrap = PlayerBootstrap.__new__(PlayerBootstrap)
    bootstrap.engine = Engine()
    bootstrap.runtime_session = None
    bootstrap._runtime_manifest, bootstrap._runtime_catalog = _runtime_contract(tmp_path)
    bootstrap._create_managers()

    assert bootstrap.runtime_session is not None
    assert getattr(bootstrap, "scene_file_manager", None) is None


def test_player_run_queues_startup_scene_before_the_first_frame():
    from infernux.engine.player_bootstrap import PlayerBootstrap
    from infernux.engine import startup_warmup

    calls = []

    class Engine:
        def prepare_startup_refresh(self):
            calls.append("prepare")

        def get_native_engine(self):
            return types.SimpleNamespace(exit_requested=False)

    bootstrap = PlayerBootstrap.__new__(PlayerBootstrap)
    bootstrap.engine = Engine()
    bootstrap._force_player_mode = lambda: calls.append("force")
    bootstrap._load_runtime_contract = lambda: calls.append("contract")
    bootstrap._init_engine = lambda: calls.append("engine")
    bootstrap._load_runtime_asset_catalog = lambda: calls.append("catalog")
    bootstrap._create_managers = lambda: calls.append("managers")
    bootstrap._load_plugins = lambda: calls.append("plugins")
    bootstrap._schedule_project_warmup = lambda: calls.append("project_warmup")
    bootstrap._setup_game_camera = lambda: calls.append("camera")
    bootstrap._register_player_gui = lambda: calls.append("gui")
    bootstrap._load_initial_scene = lambda: calls.append("scene")
    bootstrap._pump_startup_events = lambda: calls.append("pump")
    bootstrap.runtime_session = object()
    bootstrap.splash_items = []

    bootstrap.run()

    assert calls == [
        "force",
        "contract",
        "engine",
        "catalog",
        "pump",
        "managers",
        "pump",
        "plugins",
        "project_warmup",
        "pump",
        "camera",
        "gui",
        "pump",
        "scene",
        "pump",
    ]
    assert startup_warmup.PlayerStartupWarmup((), scope="test").pump()


def test_player_first_frame_prewarm_builds_target_before_composition(monkeypatch):
    from infernux.engine import player_gui
    from infernux.input import Input

    events = []
    native = types.SimpleNamespace(game_presentation_ready=False)

    def resize(width, height, *, point_filter):
        events.append(("target", width, height, point_filter))

    engine = types.SimpleNamespace(
        _track_runtime_input_view=lambda view: None,
        resize_game_render_target=resize,
        get_game_live_texture_id=lambda: 17,
        get_native_engine=lambda: native,
    )
    ctx = types.SimpleNamespace(
        label=lambda message: events.append(("label", message)),
        image=lambda *args: events.append(("image", *args)),
        get_cursor_pos_x=lambda: 0.0,
        get_cursor_pos_y=lambda: 0.0,
        set_cursor_pos_x=lambda _x: None,
        set_cursor_pos_y=lambda _y: None,
        get_item_visible_rect=lambda: (0.0, 0.0, 640.0, 360.0),
    )
    monkeypatch.setattr(Input, "set_game_viewport_size", lambda *_args: None)
    monkeypatch.setattr(Input, "set_game_viewport_origin", lambda *_args: None)
    monkeypatch.setattr(Input, "get_game_mouse_frame_state", lambda _index: (0, 0))
    monkeypatch.setattr(
        player_gui,
        "capture_viewport_info",
        lambda _ctx: types.SimpleNamespace(image_min_x=0.0, image_min_y=0.0),
    )
    gui = player_gui.PlayerGUI(engine)
    gui._render_scale = 1.0
    gui._render_output = {"width": 0, "filter": "linear"}
    gui._publish_pointer_view = lambda _view: None
    gui._process_ui_events = lambda *_args, **_kwargs: None
    gui._process_mouse_events = lambda *_args, **_kwargs: None

    gui._render_game(ctx, 640, 360)
    assert events == [("target", 640, 360, False)]

    native.game_presentation_ready = True
    gui._render_game(ctx, 640, 360)
    assert events[1:] == [("image", 17, 640.0, 360.0, 0.0, 0.0, 1.0, 1.0)]


def test_player_release_policy_rejects_debug_control_environment(monkeypatch, tmp_path):
    from infernux.engine.player_bootstrap import PlayerBootstrap

    bootstrap = PlayerBootstrap.__new__(PlayerBootstrap)
    bootstrap.project_path = str(tmp_path)
    bootstrap.splash_items = []
    bootstrap._runtime_manifest, bootstrap._runtime_catalog = _runtime_contract(tmp_path)
    monkeypatch.setenv("_INFERNUX_PLAYER_DEBUG_BUILD", "0")
    monkeypatch.setenv("_INFERNUX_PLAYER_CONTROL_FILE", "commands.json")

    with pytest.raises(RuntimeError, match="cannot enable the debug control"):
        bootstrap._apply_runtime_policy()


def test_player_supervisor_scene_override_resolves_cooked_catalog_artifact(monkeypatch, tmp_path):
    from infernux.engine.player_bootstrap import PlayerBootstrap

    cooked = tmp_path / "Library" / "Artifacts" / "voxel.inxscene"
    cooked.parent.mkdir(parents=True)
    cooked.write_text("{}", encoding="utf-8")

    loaded = []

    class Manifest:
        @staticmethod
        def require_service(service):
            assert service == "player_scene_service"

    class RuntimeSession:
        @staticmethod
        def queue_initial_scene(path):
            loaded.append(path)
            return True

    bootstrap = PlayerBootstrap.__new__(PlayerBootstrap)
    bootstrap.project_path = str(tmp_path)
    bootstrap.scene_guids = [
        "start-guid",
        "voxel-guid",
    ]
    bootstrap._runtime_manifest = Manifest()
    bootstrap.runtime_session = RuntimeSession()
    bootstrap._resolve_runtime_scene = lambda reference: str(cooked) if reference == "voxel-guid" else None
    monkeypatch.setenv(
        "_INFERNUX_PLAYER_START_SCENE_GUID",
        "voxel-guid",
    )

    bootstrap._load_initial_scene()

    assert loaded == ["voxel-guid"]


def test_player_build_manifest_accepts_the_build_owned_contract(tmp_path):
    import json

    from infernux.engine import _load_player_build_manifest

    manifest = {
        "game_name": "StrictPlayer",
        "render_output": {"width": 480, "height": 270, "filter": "nearest"},
        "icon_path": "Branding/icon.png",
        "display_mode": "windowed",
        "window_width": 1280,
        "window_height": 720,
        "window_resizable": False,
        "scene_guids": ["main-scene-guid"],
        "splash_items": [{"type": "image", "path": "Splash/intro.png"}],
    }
    (tmp_path / "BuildManifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert _load_player_build_manifest(str(tmp_path)) == manifest


def test_player_init_engine_publishes_window_chrome_before_native_renderer(monkeypatch, tmp_path):
    import os
    from unittest.mock import Mock

    from infernux.engine import engine, player_bootstrap, project_context

    boot = player_bootstrap.PlayerBootstrap.__new__(player_bootstrap.PlayerBootstrap)
    boot.project_path = str(tmp_path)
    boot._runtime_manifest, catalog = _runtime_contract(tmp_path)
    boot._read_runtime_asset_catalog = lambda: catalog
    boot.engine_log_level = None
    boot._render_script_index = {}
    boot._script_shader_pairs = (("fragment", "vertex"),)
    boot.display_mode = "fullscreen_borderless"
    boot.window_width, boot.window_height = 1280, 720
    boot.window_resizable = False
    boot.game_name = "Example Player"
    boot.window_icon = str(tmp_path / "icon.png")
    expected = {
        "_INFERNUX_PLAYER_FULLSCREEN": "1",
        "_INFERNUX_PLAYER_WINDOW_RESIZABLE": "0",
        "_INFERNUX_PLAYER_WINDOW_TITLE": boot.game_name,
        "_INFERNUX_PLAYER_WINDOW_ICON": boot.window_icon,
    }
    for key in expected:
        monkeypatch.setenv(key, "stale")
    observed = {}
    native_entry = Mock(_resources_manager=None)
    native_entry.get_native_engine.return_value = None
    native_entry.init_renderer.side_effect = lambda **kw: observed.update(
        (key, os.environ[key]) for key in expected
    )
    monkeypatch.setattr(engine, "Engine", lambda level: native_entry)
    monkeypatch.setattr(project_context, "set_render_script_index", lambda index: None)
    monkeypatch.setattr(player_bootstrap, "_plog", lambda text: None)
    boot._init_engine()
    assert native_entry.player_shader_pairs == boot._script_shader_pairs
    native_entry.init_renderer.assert_called_once()
    assert observed == expected


def test_player_asset_readers_use_mounted_content_without_materializing(tmp_path: Path, monkeypatch) -> None:
    from importlib.machinery import SourcelessFileLoader
    import json
    import py_compile

    from infernux.core.asset_document import encode_asset_document, read_asset_document
    from infernux.core.assets import AssetFile
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
    from infernux.engine.platform_player_bootstrap import (
        _materialize_project_files, project_file_exists, read_project_json,
    )
    from infernux.engine.project_context import set_runtime_content_roots, using_project_root
    from infernux.engine.texture_task_bridge import texture_stamp

    archive = tmp_path / "Content.inxpkg"
    logical_root = tmp_path / "modules-generation"
    text_path = logical_root / "Assets/readme.txt"
    json_path = logical_root / "Library/Artifacts/example.json"
    document_path = logical_root / "Library/Artifacts/example.inxdoc"
    document = {"cooked": True, "values": [1, 2, 3]}
    plugin_catalog = {
        "$schema": "infernux.plugin_registry", "packages": [{"reference": "fixture/catalog"}],
        "installed": [], "python_installs": [], "python_dependencies": [],
    }
    module_source = tmp_path / "module.py"
    module_source.write_text("value = 42\n", encoding="utf-8")
    module_bytecode = Path(py_compile.compile(str(module_source), doraise=True)).read_bytes()
    write_streaming_inxpack(
        [
            ("Assets/readme.txt", b"archive text asset\n"),
            ("Library/Artifacts/example.json", b'{"cooked":true,"values":[1,2,3]}'),
            ("Library/Artifacts/example.inxdoc", encode_asset_document(document)),
            ("ProjectSettings/InxPlugins.json", json.dumps(plugin_catalog).encode("utf-8")),
            ("Assets/module.pyc", module_bytecode),
        ],
        archive,
        page_align=True,
        force_store=True,
    )
    registry = VfsRegistry.instance()
    mount_id = "player-asset-readers-test"
    registry.mount_inxpack(str(logical_root), archive, priority=100, mount_id=mount_id)
    additional = tmp_path / "additional-content"
    additional_mount = registry.mount_inxpack(str(additional), archive)
    monkeypatch.setenv("_INFERNUX_PLAYER_VFS_PROJECT_ROOT", str(logical_root))
    monkeypatch.setenv("_INFERNUX_PLAYER_CONTENT_ARCHIVE_SHA256", "a" * 64)
    try:
        assert project_file_exists(text_path)
        assert read_project_json(json_path) == document
        # This invokes the native FileInput/CBOR path against the mounted file.
        assert read_asset_document(str(document_path)) == document
        monkeypatch.setattr(AssetFile, "_read_path", lambda self: str(text_path))
        assert AssetFile("readme-guid").read_text() == "archive text asset\n"
        from infernux.plugins.registry import PluginRegistry

        assert PluginRegistry(str(logical_root)).load()["packages"] == plugin_catalog["packages"]
        first_stamp = texture_stamp(str(text_path), "fixture")
        assert first_stamp != 0
        assert texture_stamp(str(logical_root / "Assets/missing.png")) == 0
        monkeypatch.setenv("_INFERNUX_PLAYER_CONTENT_ARCHIVE_SHA256", "b" * 64)
        assert texture_stamp(str(text_path), "fixture") != first_stamp
        assert not logical_root.exists()
        with using_project_root(logical_root):
            from infernux.application import Application
            from infernux.engine.project_context import set_runtime_asset_query, set_runtime_asset_resolver

            set_runtime_asset_query(lambda path, exact: ("preload-guid",) if path == "Assets/readme.txt" else ())
            set_runtime_asset_resolver(lambda guid: str(text_path) if guid == "preload-guid" else None)
            assert Path(Application.asset_path("Assets/readme.txt")).read_bytes() == b"archive text asset\n"
            assert not json_path.exists()
            set_runtime_content_roots((str(logical_root), str(additional)))
            try:
                assert read_project_json(additional / "Library/Artifacts/example.json") == document
                assert not additional.exists()
                module = str(additional / "Assets/module.pyc")
                _materialize_project_files((module,))
                namespace = {}
                exec(SourcelessFileLoader("module", module).get_code("module"), namespace)
                assert namespace["value"] == 42
            finally:
                set_runtime_content_roots(())
    finally:
        registry.unmount(additional_mount)
        registry.unmount(mount_id)
