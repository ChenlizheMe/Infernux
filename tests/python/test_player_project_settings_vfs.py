"""Project settings and package ownership survive source-less mounted Players."""
import json
import os
import pytest


@pytest.fixture
def project_document(tmp_path, monkeypatch):
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack

    registry = VfsRegistry.instance()
    mounts = []

    def publish(relative, document, *, packed):
        root = tmp_path / ("packed" if packed else "loose")
        data = document if isinstance(document, bytes) else json.dumps(document).encode("utf-8")
        if packed:
            archive = tmp_path / f"content-{len(mounts)}.inxpkg"
            write_streaming_inxpack([(relative, data)], archive, force_store=True)
            mount_id = registry.mount_inxpack(str(root), archive, mount_id=f"project-settings-{len(mounts)}")
            mounts.append(mount_id)
            monkeypatch.setenv("_INFERNUX_PLAYER_VFS_PROJECT_ROOT", str(root))
        else:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return root

    yield publish
    for mount_id in reversed(mounts):
        registry.unmount(mount_id)


def test_player_physics_reads_fixed_step_and_solver_settings_from_archive(project_document):
    from infernux.physics import settings

    expected = dict(settings.DEFAULT_PHYSICS_SETTINGS, fixed_delta_time=1 / 60,
                    collision_steps=2, velocity_steps=12, position_steps=4)
    root = project_document("ProjectSettings/PhysicsSettings.json", expected, packed=True)
    actual = settings.load(str(root))
    assert actual == expected
    assert not root.exists()


@pytest.mark.parametrize("packed", [False, True])
def test_project_tag_layers_apply_custom_tags_and_collision_filters(project_document, monkeypatch, packed):
    from infernux.engine.engine import Engine
    from infernux.lib import TagLayerManager
    from infernux.physics import settings

    manager = TagLayerManager.instance()
    original = manager.serialize()
    document = json.loads(manager.serialize_defaults())
    document["custom_tags"] = ["PackedActor"]
    document["layers"][8] = "Actors"
    document["layers"][9] = "Scenery"
    document["layer_collision_masks"][8] &= ~(1 << 9)
    document["layer_collision_masks"][9] &= ~(1 << 8)
    root = project_document("ProjectSettings/TagLayerSettings.json", document, packed=packed)
    monkeypatch.setattr(settings, "apply", lambda value: None)
    try:
        Engine._apply_project_settings(str(root))
        assert manager.get_tag_index("PackedActor") >= 0
        assert manager.get_layer_by_name("Actors") == 8
        assert not manager.get_layers_collide(8, 9)
        if packed:
            assert not root.exists()
    finally:
        assert manager.deserialize(original)


@pytest.mark.parametrize("packed", [False, True])
def test_present_invalid_tag_layers_raise_instead_of_using_defaults(project_document, monkeypatch, packed):
    from infernux.engine.engine import Engine
    from infernux.physics import settings

    root = project_document("ProjectSettings/TagLayerSettings.json", b'{"custom_tags":[]}', packed=packed)
    monkeypatch.setattr(settings, "apply", lambda value: None)
    with pytest.raises(RuntimeError, match="Invalid tag/layer settings document"):
        Engine._apply_project_settings(str(root))


@pytest.mark.parametrize("packed", [False, True])
def test_namespaced_package_ownership_and_disabled_state_use_project_registry(project_document, packed):
    from infernux.engine import project_context as context

    root = project_document("ProjectSettings/InxPlugins.json", {
        "installed": [
            {"reference": "vendor/enabled", "enabled": True},
            {"reference": "vendor/disabled", "enabled": False},
        ],
    }, packed=packed)
    enabled = root / "Packages/vendor/enabled/runtime/Component.pyc"
    disabled = root / "Packages/vendor/disabled/runtime/Component.pyc"
    with context.using_project_root(str(root)):
        assert context.package_script_reference(str(enabled)) == "vendor/enabled"
        assert context.package_script_role(str(enabled)) == "runtime"
        assert context.is_project_component_script(str(enabled))
        assert not context.is_project_component_script(str(disabled))
    if packed:
        assert not root.exists()


def test_player_bytecode_identity_is_reused_only_in_its_mount(tmp_path, monkeypatch):
    from infernux.engine import project_context as context

    root = tmp_path.resolve()
    source = root / "Assets" / "Scripts" / "Controller.pyc"
    source.parent.mkdir(parents=True)
    source.touch()
    live = root / "Mods" / "Controller.pyc"
    live.parent.mkdir()
    live.touch()
    runtime = root / "Runtime"
    base = runtime / "infernux" / "components" / "component.pyc"
    base.parent.mkdir(parents=True)
    base.touch()
    original = context.resolved_path
    calls = []

    def resolve(path):
        calls.append(path)
        return original(path)

    monkeypatch.setenv("_INFERNUX_PLAYER_VFS_PROJECT_ROOT", str(root))
    monkeypatch.setenv("_INFERNUX_PLAYER_RUNTIME_ROOT", str(runtime))
    runtime_paths = [str(base)]
    if os.name == "nt":
        prefix = "\\\\?\\UNC\\" + str(runtime)[2:] if str(runtime).startswith("\\\\") else "\\\\?\\" + str(runtime)
        runtime_paths.append(os.path.join(prefix, "infernux", "components", "component.pyc"))
        monkeypatch.setattr(context, "__file__", os.path.join(prefix, "infernux", "engine", "project_context.pyc"))
    with context.using_project_root(str(root)):
        context.get_project_script_roots()
        monkeypatch.setattr(context, "resolved_path", resolve)
        for _ in range(2):
            assert context.resolve_script_path(source.as_posix()) == str(source)
            assert context.resolve_script_path("Assets/Scripts/Controller.pyc") == str(source)
            assert not context.package_script_reference(str(source))
            context.script_path_key(str(source))
            context.script_path_key(str(live))
            for path in runtime_paths:
                assert not context.is_project_component_script(path)
                assert context._is_engine_package_source(path, (os.path.dirname(os.path.dirname(path)),))
            assert not context._is_engine_package_source(str(source), (str(runtime / "infernux"),))
        assert str(runtime / "infernux") not in calls
        assert calls.count(str(source)) == 1
        assert calls.count(str(live)) == 2
        for path in runtime_paths:
            assert calls.count(path) == 1
    with context.using_project_root(str(root)):
        context.get_project_script_roots()
        context.script_path_key(str(source))
        assert calls.count(str(source)) == 2
        context.script_path_key(str(base))
        assert calls.count(str(base)) == 2


def test_malformed_mounted_plugin_registry_is_not_treated_as_enabled(project_document):
    from infernux.engine import project_context as context

    root = project_document("ProjectSettings/InxPlugins.json", {"installed": {}}, packed=True)
    with context.using_project_root(str(root)):
        with pytest.raises(ValueError, match="no installed package list"):
            context._disabled_package_references(str(root))


def test_script_stage_publishes_one_complete_generation_and_reuses_it(tmp_path, monkeypatch):
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
    from infernux.engine.platform_player_bootstrap import _stage_project_modules

    registry = VfsRegistry.instance()
    destination = tmp_path / "content-scripts-test"
    archive = tmp_path / "scripts.inxpkg"
    roots = ("Assets/Scripts", "Packages/Tools", "infernux")
    files = {f"{roots[i % 3]}/group{i % 7}/test{i}.pyc": bytes([i]) * (100 + i) for i in range(96)}
    files["Assets/extension.pyd"] = b"native"
    records = [{"path": name} for name in (*files, "Assets/Art.png", "Splash/other.pyc")]
    write_streaming_inxpack(list(files.items()), archive, force_store=True)
    mount = registry.mount_inxpack(str(destination), archive, mount_id="player-stage-test")
    monkeypatch.setattr("os.cpu_count", lambda: 4)
    try:
        with pytest.raises((FileNotFoundError, RuntimeError, OSError)):
            _stage_project_modules(destination, {"files": [*records, {"path": "Assets/missing.pyc"}]})
        assert not destination.exists()
        assert not list(tmp_path.glob(".content-scripts-test-*"))
        _stage_project_modules(destination, {"files": records})
        assert (destination / ".ready").is_file()
        assert {p.relative_to(destination).as_posix(): p.read_bytes()
                for p in destination.rglob("*") if p.is_file() and p.name != ".ready"} == files
    finally:
        registry.unmount(mount)
    # A ready generation does not extract any entry, even after unmount.
    _stage_project_modules(destination, {"files": records})


@pytest.mark.skipif(os.name != "nt", reason="Win32 MAX_PATH")
def test_player_stage_accepts_module_crossing_max_path_in_temporary_tree(tmp_path, monkeypatch):
    from pathlib import Path
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
    from infernux.engine.platform_player_bootstrap import _stage_project_modules

    # A valid 251-unit destination becomes 261 units in the temporary generation.
    root = tmp_path / "大远征" / "Cache" / ("content-scripts-vfs-" + "a" * 24)
    logical = "Packages/animator/runtime/appearance.pyc"
    padding = 251 - len(str(root / logical).encode("utf-16-le")) // 2
    logical = logical.replace("animator", "animator" + "x" * padding)
    archive = tmp_path / "scripts.inxpkg"
    write_streaming_inxpack([(logical, b"bytecode")], archive, force_store=True)

    # Exercise the default Win32 limit even when the developer machine opts in to long paths.
    original_open = Path.open

    def limited_open(path, *args, **kwargs):
        name = str(path)
        if not name.startswith("\\\\?\\") and len(name.encode("utf-16-le")) // 2 >= 260:
            raise FileNotFoundError(name)
        return original_open(path, *args, **kwargs)

    registry = VfsRegistry.instance()
    mount = registry.mount_inxpack(str(root), archive, mount_id="player-stage-long-path")
    try:
        with monkeypatch.context() as limits:
            limits.setattr(Path, "open", limited_open)
            _stage_project_modules(root, {"files": [{"path": logical}]})
        assert (root / logical).read_bytes() == b"bytecode"
    finally:
        registry.unmount(mount)


def test_mounted_player_imports_share_one_index_across_cold_and_warm_worlds(tmp_path, monkeypatch):
    import importlib
    import pkgutil
    import py_compile
    import sys
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
    from infernux.engine import project_context as context
    from infernux.engine.platform_player_bootstrap import _stage_player_imports
    from infernux.engine.runtime_worlds import ProjectModules

    def bytecode(text):
        path = tmp_path / "sample.py"
        path.write_text(text, encoding="utf-8")
        compiled = tmp_path / "sample.pyc"
        py_compile.compile(str(path), str(compiled), doraise=True)
        return compiled.read_bytes()

    from contextlib import nullcontext
    from infernux.components import value_ownership
    # Exercise script resolution before a native simulation has been created.
    monkeypatch.setattr(value_ownership, "value_world", nullcontext)
    root = tmp_path / "Player"
    folder = "Assets/PackagedScriptTest"
    init = f"{folder}/__init__.pyc"
    module = f"{folder}/gear.pyc"
    files = {
        init: bytecode("origin = 40"),
        module: bytecode("from . import origin\namount = origin + 2"),
        f"{folder}/forge.pyc": bytecode("kind = 'module'"),
        f"{folder}/forge/__init__.pyc": bytecode("kind = 'package'"),
    }
    archive = tmp_path / "scripts.inxpkg"
    write_streaming_inxpack(list(files.items()), archive)
    registry = VfsRegistry.instance()
    mount = registry.mount_inxpack(str(root), archive, mount_id="mounted-project-code-test")
    monkeypatch.setenv("_INFERNUX_PLAYER_VFS_PROJECT_ROOT", str(root))
    monkeypatch.syspath_prepend(str(root / "Assets"))
    try:
        with context.using_project_root(str(root)):
            context.get_project_script_roots()
            original = context.resolved_path

            def resolve(path):
                assert path != str(root / module), "archive member resolved as a loose file"
                return original(path)

            monkeypatch.setattr(context, "resolved_path", resolve)
            for generation in (1, 2):
                sys.path_importer_cache[str(root / folder)] = None
                _stage_player_imports(root, {"files": [{"path": name} for name in files]})
                importlib.invalidate_caches()
                assert (root / init).is_file()
                assert not (root / module).exists()
                assert context.resolve_script_path(module[:-1]) == str(root / module)
                assert context.script_file_exists(str(root / module))
                assert not context.script_file_exists(str(root / "Assets/absent.pyc"))
                assert [(item.name, item.ispkg) for item in pkgutil.iter_modules([str(root / folder)])] == [
                    ("forge", True), ("gear", False)
                ]
                assert importlib.import_module("PackagedScriptTest.forge").kind == "package"
                assert importlib.import_module("PackagedScriptTest.gear").amount == 42
                world = ProjectModules(975400 + generation, {})
                try:
                    assert world._path("PackagedScriptTest.gear") == root / module
                    assert world.load("PackagedScriptTest.gear").amount == 42
                    # Common host imports should not probe the same immutable
                    # archive on every script. An explicit registration still wins.
                    assert world._path("math") is None
                    with monkeypatch.context() as checks:
                        def unexpected_probe(path):
                            pytest.fail(f"repeated host module lookup in {path}")

                        checks.setattr(world, "_directory", unexpected_probe)
                        assert world._path("math") is None
                    world.specifications["math"] = root / module
                    assert world._path("math") == root / module
                finally:
                    world.close()
                    sys.modules.pop("PackagedScriptTest.gear", None)
                    sys.modules.pop("PackagedScriptTest.forge", None)
                    sys.modules.pop("PackagedScriptTest", None)
    finally:
        for directory in (root / folder, root / "Assets"):
            sys.path_importer_cache.pop(str(directory), None)
        registry.unmount(mount)


@pytest.mark.parametrize("packed", [False, True])
def test_indexed_player_effect_survives_discovery_and_pruning(tmp_path, project_document, monkeypatch, packed):
    import py_compile
    import sys
    from infernux.engine import project_context as context
    from infernux.renderstack import discovery, get_render_effect_feature
    from infernux.renderstack.render_effect_compiler import _retire_source_effect_features

    # There is no loose source file in the Player, and in packed mode even
    # the Assets directory exists only in the mount.
    relative = "Assets/Effects/MixedCase.pyc"
    source = (
        "from infernux.renderstack import render_effect_feature, FullScreenEffect\n"
        "@render_effect_feature('tests.post.mounted')\n"
        "class Film(FullScreenEffect):\n"
        "    name = 'MountedFilm'\n"
        "    def setup_passes(self, graph, bus): pass\n"
    )
    script = tmp_path / "sample.py"
    script.write_text(source, encoding="utf-8")
    compiled = tmp_path / "sample.pyc"
    py_compile.compile(str(script), cfile=str(compiled), doraise=True)
    root = project_document(relative, compiled.read_bytes(), packed=packed)
    index = {}
    discovery._index_render_script(index, relative, source)
    full = str(root / relative)
    key = discovery.path_key(full)
    monkeypatch.setattr(discovery, "_effect_feature_scripts_loaded", False)
    with context.using_project_root(str(root)):
        context.set_render_script_index(index)
        try:
            discovery.discover_effect_features()
            assert not discovery.discovery_import_failures()
            feature = get_render_effect_feature("tests.post.mounted")
            assert feature.effect_class.name == "MountedFilm"
            assert full in discovery._known_project_sources(str(root / "Assets"))
            discovery.invalidate_discovery_cache()
            discovery.discover_effect_features()
            assert get_render_effect_feature("tests.post.mounted").effect_class is feature.effect_class
            assert (root / relative).exists() is not packed
        finally:
            _retire_source_effect_features(full)
            discovery._loaded_scripts.discard(key)
            discovery._loaded_script_stamps.pop(key, None)
            discovery._script_import_failures.pop(key, None)
            sys.modules.pop(discovery._loaded_script_modules.pop(key, ""), None)
