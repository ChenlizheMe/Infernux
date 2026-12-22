from __future__ import annotations

import gzip
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from infernux.engine.build import BuildProfile, BuildRequest
from infernux.plugins.platform_releases import PLAYER_SOURCE_REVISION
from infernux.version import ENGINE_RELEASE, ENGINE_VERSION


ROOT = Path(__file__).resolve().parents[2]
PLUGIN_EDITOR = ROOT / "external" / "plugins" / "infernux_web" / "package" / "editor"


def test_web_bootstrap_publishes_the_normal_runtime_components():
    subprocess.run(
        [sys.executable, str(ROOT / "tests/python/fixtures/web_runtime_namespace.py"), "components", "surface"],
        check=True, capture_output=True, text=True, timeout=30,
    )


def test_web_bootstrap_mounts_content_and_stages_only_import_modules(tmp_path, monkeypatch):
    import ast
    import marshal
    from types import CodeType, ModuleType
    from typing import Any

    from infernux.core.asset_document import encode_asset_document, read_asset_document
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
    from infernux.lib import _Infernux as native

    bootstrap_path = ROOT / "external/plugins/infernux_web/native/bootstrap.py"
    tree = ast.parse(bootstrap_path.read_text(encoding="utf-8"))
    names = {
        "_validate_runtime_asset_catalog", "_prepare_cooked_player_content",
        "_stage_web_project_modules", "_read_json",
    }
    declarations = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(
        os=os, json=json, sys=sys, importlib=importlib, marshal=marshal, CodeType=CodeType, Any=Any,
        _player_root=str(tmp_path / "player"), _runtime_content_manifest=None, _runtime_package_root="",
        _RUNTIME_ASSET_CATALOG_SCHEMA="infernux.runtime_asset_catalog",
        _RUNTIME_ASSET_CATALOG_FIELDS=frozenset({"$schema", "player_host", "packages", "artifacts"}),
        _RUNTIME_PACKAGE_FIELDS=frozenset({"path", "archive_bytes", "file_count", "raw_bytes", "stored_bytes", "codec"}),
    )
    exec(compile(ast.Module(declarations, type_ignores=[]), str(bootstrap_path), "exec"), namespace)
    # The host bridge calls the real archive reader; browser graphics are not involved.
    host = ModuleType("_InfernuxWebHost")
    host.read_entry = native._inxpack_read_entry
    monkeypatch.setitem(sys.modules, "_InfernuxWebHost", host)
    monkeypatch.setitem(sys.modules, "_Infernux", native)
    package_root = Path(namespace["_player_root"]) / "Fixture_Data"
    package_root.mkdir(parents=True)
    script = importlib.util.MAGIC_NUMBER + b"\0" * 12 + marshal.dumps(compile("value = 7", "fixture.py", "exec"))
    scene = b'{"name":"Mounted scene"}'
    document = {"virtual": True}
    manifest = write_streaming_inxpack(
        [("Assets/fixture.pyc", script), ("Library/scene.json", scene),
         ("Library/document.inxdoc", encode_asset_document(document))],
        package_root / "Content.inxpkg", force_store=True,
    )
    package = "Fixture_Data/Content.inxpkg"
    catalog = {
        "$schema": "infernux.runtime_asset_catalog", "player_host": {},
        "packages": [{"path": package, **{key: manifest[key] for key in
                     ("archive_bytes", "file_count", "raw_bytes", "stored_bytes", "codec")}}],
        "artifacts": [
            {"package": package, "runtime_path": "Assets/fixture.pyc", "logical_type": "compiled_script"},
            {"package": package, "runtime_path": "Library/scene.json", "logical_type": "scene_artifact"},
        ],
    }

    def write_catalog():
        write_streaming_inxpack(
            [("RuntimeAssetCatalog.json", json.dumps(catalog).encode("utf-8"))],
            package_root / "AssetCatalog.inxcat", force_store=True,
        )

    write_catalog()
    registry = VfsRegistry.instance()
    previous_root = os.environ.get("_INFERNUX_PLAYER_VFS_PROJECT_ROOT")
    previous_hash = os.environ.get("_INFERNUX_PLAYER_CONTENT_ARCHIVE_SHA256")
    previous_bytes = os.environ.get("_INFERNUX_PLAYER_CONTENT_ARCHIVE_BYTES")
    try:
        project_root = Path(namespace["_prepare_cooked_player_content"]())
        namespace["_runtime_data_root"] = str(project_root)
        assert namespace["_runtime_package_root"] == str(package_root)
        assert not project_root.exists()
        assert read_asset_document(str(project_root / "Library/document.inxdoc")) == document
        namespace["_stage_web_project_modules"]()
        assert (project_root / "Assets/fixture.pyc").read_bytes() == script
        assert not (project_root / "Library/scene.json").exists()
        assert not (project_root / "Library/document.inxdoc").exists()
        assert namespace["_read_json"](str(project_root / "Library/scene.json")) == {"name": "Mounted scene"}
        catalog["packages"][0]["archive_bytes"] += 1
        write_catalog()
        with pytest.raises(RuntimeError, match="package identity mismatch"):
            namespace["_prepare_cooked_player_content"]()
    finally:
        registry.unmount("player-content")
        for name, previous in (("_INFERNUX_PLAYER_VFS_PROJECT_ROOT", previous_root),
                               ("_INFERNUX_PLAYER_CONTENT_ARCHIVE_SHA256", previous_hash),
                               ("_INFERNUX_PLAYER_CONTENT_ARCHIVE_BYTES", previous_bytes)):
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous


def _web_python_runtime_manifest():
    return {
        "implementation": "cpython",
        "version": "3.13.15",
        "abi": "cp313",
        "platform": "emscripten",
        "platform_version": "4.0.10",
        "architecture": "wasm32",
        "extension_linkage": "static-built-in",
        "required_imports": ["numpy"],
        "packages": [
            {
                "name": "numpy",
                "version": "2.2.5",
                "imports": ["numpy"],
                "python_abi": "cp313",
                "platform": "emscripten",
                "platform_version": "4.0.10",
                "architecture": "wasm32",
                "linkage": "static-built-in",
                "source_url": "https://files.pythonhosted.org/packages/source/n/numpy/numpy-2.2.5.tar.gz",
                "source_sha256": "a9c0d994680cd991b1cb772e8b297340085466a6fe964bc9d4e80f5e2f43c291",
                "payload_hash_algorithm": "infernux-tree-sha256-v1",
                "payload_sha256": "1" * 64,
                "payload_bytes": 1,
                "payload_files": 1,
                "license": "BSD-3-Clause",
            }
        ],
    }


def _web_module(monkeypatch):
    monkeypatch.syspath_prepend(str(PLUGIN_EDITOR))
    for name in tuple(sys.modules):
        if name == "infernux_web" or name.startswith("infernux_web."):
            sys.modules.pop(name)
    return importlib.import_module("infernux_web")


def _request(tmp_path: Path) -> BuildRequest:
    return BuildRequest(
        str(tmp_path / "project"),
        "web-wasm32",
        str(tmp_path / "output"),
        BuildProfile(
            options={
                "display_mode": "fullscreen_borderless",
                "window_width": 1280,
                "window_height": 720,
                "window_resizable": False,
                "build_settings": {"scene_guids": []},
            }
        ),
    )


def test_web_payload_preparation_plan_and_successive_publication(monkeypatch, tmp_path):
    from dataclasses import replace

    module = _web_module(monkeypatch)
    exporter = importlib.import_module("infernux_web.exporter")
    from infernux.engine.player_package_native import read_entry

    targets = module.WebPlatformExporter().targets()

    assert [target.id for target in targets] == ["web-wasm32"]
    capabilities = targets[0].capabilities
    assert capabilities.graphics_api == "webgpu"
    assert not capabilities.threads
    assert not capabilities.dynamic_loading
    assert not capabilities.python_native_modules
    assert not capabilities.cpu_jit
    assert "gpu-jit" not in capabilities.features
    assert not capabilities.network
    assert capabilities.audio
    assert capabilities.text_input
    assert capabilities.gamepad_input
    assert not capabilities.persistent_storage
    assert {
        "dom-text-input",
        "gesture-gated-webaudio",
        "multi-pointer",
        "safe-area",
        "webgpu-capability-inventory",
    } <= capabilities.features

    root = _installed_web_payload(tmp_path)
    doctor = importlib.import_module("infernux_web.doctor")
    monkeypatch.setattr(doctor, "__file__", str(root / "doctor.py"))
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("INFERNUX_SOURCE_ROOT", raising=False)
    monkeypatch.delenv("INFERNUX_BUILD_CACHE_ROOT", raising=False)
    report = module.inspect_web_toolchain("web-wasm32")
    assert report.available
    assert report.diagnostics == ()
    assert report.details["player"]["python_abi"] == "cp313"
    assert "tint" not in report.details and "glslang" not in report.details
    request = _request(tmp_path)
    assert exporter._web_staging_directory(request) == (
        (tmp_path / "project").resolve() / "Cache/Build/WebHost/web-wasm32"
    )
    shared = tmp_path / "fast-build-disk"
    request = replace(
        request,
        profile=BuildProfile(
            options={
                **request.profile.options,
                "build_cache_root": str(shared),
            }
        ),
    )
    staging = exporter._web_staging_directory(request)
    assert staging == shared.resolve() / "WebHost/web-wasm32"
    plan = module.WebPlatformExporter().create_plan(request)
    assert [step.id for step in plan.steps] == ["cook", "imports", "runtime", "package", "audit"]
    assert plan.metadata == {"architecture": "wasm32", "graphics_api": "webgpu", "python": "3.13"}
    obsolete = staging / "host-build/CMakeCache.txt"
    obsolete.parent.mkdir(parents=True)
    obsolete.write_text("cache", encoding="utf-8")
    for name in (".infernux-player-cook", "player-assets"):
        path = staging / name
        path.mkdir()
        (path / "stale.txt").write_text("stale", encoding="utf-8")
    exporter._prepare_web_staging(staging)
    assert not obsolete.exists()
    assert not (staging / ".infernux-player-cook").exists()
    assert not (staging / "player-assets").exists()
    assets = staging / "player-assets"
    assets.mkdir(parents=True)
    (assets / "包内文本.txt").write_text("button reads this content", encoding="utf-8")
    recipes = staging / ".infernux-player-cook" / "StartupGraphics.json"
    recipes.parent.mkdir()
    recipes.write_text("[]", encoding="utf-8")
    branding = assets / "web-branding"
    branding.mkdir()
    for name in (
        "infernux-favicon.png",
        "infernux-icon-192.png",
        "infernux-icon-512.png",
        "infernux.webmanifest",
        "infernux-branding.js",
    ):
        (branding / name).write_bytes(b"branding")
    exporter._stage_webgpu_capability_inventory(assets)
    details = report.details
    mode = "windowed"
    render_output = {"width": 480, "height": 270, "filter": "nearest"}
    presentation = {
        "display_mode": mode, "window_width": 960, "window_height": 540,
        "render_output": render_output,
        "frame_pacing": {"vsync": False, "max_fps": 144},
    }
    exporter._assemble_web_host(
        request,
        staging,
        assets,
        details,
        ROOT / "python/infernux",
        presentation,
        PLUGIN_EDITOR / "infernux_web/templates/host/shell.html",
        None,
    )
    artifacts, revision = exporter._publish_web_player(request, staging / "host-build", None)
    output = Path(request.output_dir)
    package = output / f"infernux-player.{revision}.inxpkg"
    assert read_entry(package, "包内文本.txt").decode() == "button reads this content"
    assert not (output / "player-assets").exists()
    assert not list(output.rglob("CMakeCache.txt"))
    for suffix in ("js", "wasm", "data"):
        assert (output / f"infernux-player.{revision}.{suffix}").read_bytes() == (
            root / "player" / f"infernux-runtime.{suffix}"
        ).read_bytes()
    html = (output / "infernux-player.html").read_text(encoding="utf-8")
    published_recipes = output / f"infernux-player.{revision}.graphics.json.gz"
    assert gzip.decompress(published_recipes.read_bytes()) == recipes.read_bytes()
    assert f'Module["infernuxGraphicsRecipesUrl"] = "{published_recipes.name}"' in html
    assert "Module.infernuxPresentation = " in html
    assert f'"mode": "{mode}"' in html
    assert f'"render_output": {json.dumps(render_output)}' in html
    assert f'"frame_pacing": {json.dumps(presentation["frame_pacing"])}' in html
    assert f"fetch('infernux-player.{revision}.inxpkg')" in html
    assert "addRunDependency('infernux-project-content')" in html
    assert "Module.FS.writeFile" in html
    assert "Module.abort(error.message)" in html
    assert "@INFERNUX_WEB_" not in html
    assert "{{{ SCRIPT }}}" not in html
    assert all(Path(item.path).is_relative_to(output) for item in artifacts)

    first_revision = revision
    shutil.rmtree(staging / "host-build")
    recipes.unlink()
    presentation["display_mode"] = "fullscreen_borderless"
    exporter._assemble_web_host(
        request,
        staging,
        assets,
        details,
        ROOT / "python/infernux",
        presentation,
        PLUGIN_EDITOR / "infernux_web/templates/host/shell.html",
        None,
    )
    artifacts, revision = exporter._publish_web_player(request, staging / "host-build", None)
    assert revision != first_revision
    html = (output / "infernux-player.html").read_text(encoding="utf-8")
    assert "infernuxGraphicsRecipesUrl" not in html
    assert not published_recipes.exists()
    assert '"mode": "fullscreen_borderless"' in html
    assert f"fetch('infernux-player.{revision}.inxpkg')" in html
    assert (
        read_entry(output / f"infernux-player.{revision}.inxpkg", "包内文本.txt").decode()
        == "button reads this content"
    )
    assert (output / f"infernux-player.{revision}.wasm").read_bytes() == (
        root / "player/infernux-runtime.wasm"
    ).read_bytes()
    assert all(Path(item.path).is_relative_to(output) for item in artifacts)


def test_web_dependency_gate_accepts_public_cpu_jit_fixture(monkeypatch):
    _web_module(monkeypatch)
    exporter = importlib.import_module("infernux_web.exporter")
    script = ROOT / "tests/fixtures/multiplatform_player/Assets/Scripts/Bootstrap.py"
    source = script.read_text(encoding="utf-8")
    assert "@inx.jit.compile" in source
    assert "inx.jit.warmup(" in source
    exporter._reject_unshipped_web_dependencies((script,))


def test_web_dependency_gate_accepts_compute_for_build_time_cpu_lowering(monkeypatch, tmp_path):
    _web_module(monkeypatch)
    exporter = importlib.import_module("infernux_web.exporter")
    script = tmp_path / "compute.py"
    script.write_text(
        "import infernux as inx\n"
        "@inx.compute.function\n"
        "def helper(value):\n"
        "    return value\n"
        "@inx.compute.kernel\n"
        "def sample(values):\n"
        "    i = inx.compute.index(values)\n"
        "    values[i] = helper(values[i])\n",
        encoding="utf-8",
    )

    exporter._reject_unshipped_web_dependencies((script,))


def _installed_web_payload(tmp_path):
    root = tmp_path / "installed-plugin"
    player = root / "player"
    player.mkdir(parents=True)
    manifest = {
        "$schema": "infernux.web_player",
        "engine": ENGINE_VERSION,
        "engine_release": ENGINE_RELEASE,
        "engine_source_revision": PLAYER_SOURCE_REVISION,
        "platform": "web",
        "architecture": "wasm32",
        "python_abi": "cp313",
        "configuration": "Release",
        "python_runtime": _web_python_runtime_manifest(),
    }
    (player / "Player.inxmanifest").write_text(json.dumps(manifest), encoding="utf-8")
    for suffix in ("js", "wasm", "data"):
        (player / f"infernux-runtime.{suffix}").write_bytes(suffix.encode())
    return root


def test_web_publish_html_switch_failure_keeps_previous_generation_complete(monkeypatch, tmp_path):
    _web_module(monkeypatch)
    exporter = importlib.import_module("infernux_web.exporter")
    capabilities = importlib.import_module("infernux_web.capabilities")
    request = _request(tmp_path)
    output = Path(request.output_dir)
    output.mkdir(parents=True)
    host = tmp_path / "host-build"
    host.mkdir()
    old_revision = "a" * 24
    new_revision = "b" * 24
    old_names = [
        "infernux-player.html",
        *(f"infernux-player.{old_revision}.{suffix}" for suffix in ("js", "wasm", "data", "inxpkg")),
    ]
    for name in old_names:
        (output / name).write_bytes(f"old:{name}".encode())
    html = (
        f"<script>const assetRevision = '{new_revision}';"
        "const paths = {'infernux-runtime.wasm': "
        "`infernux-player.${assetRevision}.wasm`, 'infernux-runtime.data': "
        "`infernux-player.${assetRevision}.data`};</script>"
        f'<script src="infernux-player.{new_revision}.js"></script>'
    )
    (host / "infernux-player.html").write_text(html, encoding="utf-8")
    for suffix in ("js", "wasm", "data", "inxpkg"):
        (host / f"infernux-player.{new_revision}.{suffix}").write_bytes(f"new:{suffix}".encode())
    for name in (
        "infernux-logo.png",
        "infernux-favicon.png",
        "infernux-icon-192.png",
        "infernux-icon-512.png",
        "infernux.webmanifest",
        "infernux-branding.js",
    ):
        (host / name).write_bytes(f"new:{name}".encode())
    (host / exporter.WEBGPU_CAPABILITY_FILENAME).write_text(
        json.dumps(capabilities.webgpu_capability_inventory()), encoding="utf-8"
    )
    original_replace = os.replace
    replaced = []

    def fail_html_switch(source, destination, *args, **kwargs):
        replaced.append(Path(destination).name)
        if Path(destination).name == "infernux-player.html":
            raise OSError("injected HTML switch failure")
        return original_replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(exporter.os, "replace", fail_html_switch)

    with pytest.raises(OSError, match="injected HTML switch failure"):
        exporter._publish_web_player(request, host, None)

    for name in old_names:
        assert (output / name).read_bytes() == f"old:{name}".encode()
    for suffix in ("js", "wasm", "data", "inxpkg"):
        assert (output / f"infernux-player.{new_revision}.{suffix}").is_file()
    assert replaced[-1] == "infernux-player.html"
    assert not list(output.glob(".*.tmp"))


@pytest.mark.parametrize(
    "had_template,failure",
    [
        (True, failure)
        for failure in (
            "template_copy",
            "template_scan",
            "template_publish",
            "html_switch",
            "interrupt",
            "none",
            "remove_template",
            "remove_template_failure",
            "rollback",
        )
    ]
    + [(False, "none"), (False, "html_switch")],
)
def test_web_custom_template_failure_preserves_previous_publication(monkeypatch, tmp_path, had_template, failure):
    _web_module(monkeypatch)
    exporter = importlib.import_module("infernux_web.exporter")
    capabilities = importlib.import_module("infernux_web.capabilities")
    request = _request(tmp_path)
    output = Path(request.output_dir)
    output.mkdir(parents=True)
    host = tmp_path / "host"
    host.mkdir()
    old_revision, revision = "a" * 24, "b" * 24
    old_html = b"old publication"
    (output / "infernux-player.html").write_bytes(old_html)
    for suffix in ("js", "wasm", "data", "inxpkg"):
        (output / f"infernux-player.{old_revision}.{suffix}").write_bytes(b"old resource")
        (host / f"infernux-player.{revision}.{suffix}").write_bytes(b"new resource")
    html = (
        f"const assetRevision = '{revision}'; infernux-player.{revision}.js;"
        "'infernux-runtime.wasm': `infernux-player.${assetRevision}.wasm`,"
        "'infernux-runtime.data': `infernux-player.${assetRevision}.data`;"
        '<link href="web-template/theme/site.css">'
    )
    if failure.startswith("remove_template"):
        html = html.replace('<link href="web-template/theme/site.css">', "")
    (host / "infernux-player.html").write_text(html, encoding="utf-8")
    for name in (
        "infernux-logo.png",
        "infernux-favicon.png",
        "infernux-icon-192.png",
        "infernux-icon-512.png",
        "infernux.webmanifest",
        "infernux-branding.js",
    ):
        (host / name).write_bytes(b"branding")
    (host / exporter.WEBGPU_CAPABILITY_FILENAME).write_text(
        json.dumps(capabilities.webgpu_capability_inventory()), encoding="utf-8"
    )
    template = tmp_path / "custom-template"
    (template / "theme").mkdir(parents=True)
    (template / "shell.html").write_text("input shell", encoding="utf-8")
    (template / "theme/site.css").write_bytes(b"new css")
    published_template = output / "web-template"
    if had_template:
        (published_template / "theme").mkdir(parents=True)
        (published_template / "theme/site.css").write_bytes(b"old css")
    # This directory belongs to somebody else; publication must never sweep
    # generic staging names it did not allocate.
    foreign = output / ".web-template.tmp"
    foreign.mkdir()
    (foreign / "sentinel").write_bytes(b"unrelated")
    copy = exporter.shutil.copy2
    replace = exporter.os.replace
    scandir = exporter.os.scandir

    def fail_copy(source, destination, *args, **kwargs):
        if failure == "template_copy" and Path(source).name == "site.css":
            Path(destination).write_bytes(b"partial")
            raise OSError("owned template copy failure")
        return copy(source, destination, *args, **kwargs)

    def fail_replace(source, destination, *args, **kwargs):
        target, origin = Path(destination), Path(source)
        if failure == "template_publish" and target == published_template and origin.name != "previous":
            raise OSError("owned template publish failure")
        if (
            failure in {"html_switch", "rollback", "remove_template_failure"}
            and target == output / "infernux-player.html"
        ):
            raise OSError("owned html switch failure")
        if failure == "interrupt" and target == output / "infernux-player.html":
            raise KeyboardInterrupt("owned build interruption")
        if failure == "rollback" and origin.name == "previous":
            raise OSError("owned rollback failure")
        return replace(source, destination, *args, **kwargs)

    def fail_scan(path):
        # POSIX rmtree passes directory descriptors to the same os.scandir.
        # Inject only the authored-path failure, preserving real cleanup.
        if failure == "template_scan" and not isinstance(path, int) and Path(path) == template / "theme":
            raise PermissionError("owned template scan failure")
        return scandir(path)

    monkeypatch.setattr(exporter.shutil, "copy2", fail_copy)
    monkeypatch.setattr(exporter.os, "replace", fail_replace)
    if failure == "template_scan":
        monkeypatch.setattr(exporter.os, "scandir", fail_scan)
    selected_template = None if failure.startswith("remove_template") else template
    if failure in {"none", "remove_template"}:
        artifacts, actual_revision = exporter._publish_web_player(request, host, selected_template)
        assert actual_revision == revision
        assert all(Path(artifact.path).is_file() for artifact in artifacts)
        assert (output / "infernux-player.html").read_text(encoding="utf-8") == html
        if failure == "none":
            assert (published_template / "theme/site.css").read_bytes() == b"new css"
            assert not (published_template / "shell.html").exists()
        else:
            assert not published_template.exists()
        assert not list(output.glob(f"infernux-player.{old_revision}.*"))
        assert (foreign / "sentinel").read_bytes() == b"unrelated"
        assert not [path for path in output.glob(".web-template.*") if path != foreign]
        return
    error_type = {"rollback": RuntimeError, "interrupt": KeyboardInterrupt}.get(failure, OSError)
    error_message = "retained template workspace" if failure == "rollback" else "owned"
    with pytest.raises(error_type, match=error_message):
        exporter._publish_web_player(request, host, selected_template)
    assert (output / "infernux-player.html").read_bytes() == old_html
    for suffix in ("js", "wasm", "data", "inxpkg"):
        assert (output / f"infernux-player.{old_revision}.{suffix}").read_bytes() == b"old resource"
    if failure == "rollback":
        workspaces = [path for path in output.glob(".web-template.*") if path != foreign]
        assert len(workspaces) == 1
        assert (workspaces[0] / "previous/theme/site.css").read_bytes() == b"old css"
        assert (foreign / "sentinel").read_bytes() == b"unrelated"
        return
    if had_template:
        assert (published_template / "theme/site.css").read_bytes() == b"old css"
    else:
        assert not published_template.exists()
    assert (foreign / "sentinel").read_bytes() == b"unrelated"
    assert not [path for path in output.glob(".web-template.*") if path != foreign]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows template junction boundaries")
@pytest.mark.parametrize("placement", ["root", "child"])
def test_web_template_staging_rejects_junctions_without_copying_external_files(monkeypatch, tmp_path, placement):
    import _winapi

    _web_module(monkeypatch)
    exporter = importlib.import_module("infernux_web.exporter")
    source = tmp_path / "source"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "private.txt"
    sentinel.write_bytes(b"external content")
    if placement == "child":
        source.mkdir()
    junction = source if placement == "root" else source / "linked"
    _winapi.CreateJunction(str(outside), str(junction))
    try:
        with pytest.raises(RuntimeError, match="link.*junction"):
            exporter._stage_project_web_template(source, tmp_path / "staged")
        assert sentinel.read_bytes() == b"external content"
        assert not list((tmp_path / "staged").rglob("private.txt"))
    finally:
        if os.path.isjunction(junction):
            os.rmdir(junction)


def test_web_publish_copy_failure_keeps_previous_generation_complete(monkeypatch, tmp_path):
    _web_module(monkeypatch)
    exporter = importlib.import_module("infernux_web.exporter")
    capabilities = importlib.import_module("infernux_web.capabilities")
    request = _request(tmp_path)
    output = Path(request.output_dir)
    output.mkdir(parents=True)
    host = tmp_path / "host-build"
    host.mkdir()
    old_revision = "c" * 24
    new_revision = "d" * 24
    old_names = [
        "infernux-player.html",
        *(f"infernux-player.{old_revision}.{suffix}" for suffix in ("js", "wasm", "data", "inxpkg")),
    ]
    old_bytes = {}
    for name in old_names:
        old_bytes[name] = f"old:{name}".encode()
        (output / name).write_bytes(old_bytes[name])
    html = (
        f"<script>const assetRevision = '{new_revision}';"
        "const paths = {'infernux-runtime.wasm': "
        "`infernux-player.${assetRevision}.wasm`, 'infernux-runtime.data': "
        "`infernux-player.${assetRevision}.data`};</script>"
        f'<script src="infernux-player.{new_revision}.js"></script>'
    )
    (host / "infernux-player.html").write_text(html, encoding="utf-8")
    for suffix in ("js", "wasm", "data", "inxpkg"):
        (host / f"infernux-player.{new_revision}.{suffix}").write_bytes(f"new:{suffix}".encode())
    for name in (
        "infernux-logo.png",
        "infernux-favicon.png",
        "infernux-icon-192.png",
        "infernux-icon-512.png",
        "infernux.webmanifest",
        "infernux-branding.js",
    ):
        (host / name).write_bytes(f"new:{name}".encode())
    (host / exporter.WEBGPU_CAPABILITY_FILENAME).write_text(
        json.dumps(capabilities.webgpu_capability_inventory()), encoding="utf-8"
    )
    original_copy2 = exporter.shutil.copy2

    def fail_resource_copy(source, destination, *args, **kwargs):
        if Path(source).name == f"infernux-player.{new_revision}.wasm":
            Path(destination).write_bytes(b"partial")
            raise OSError("injected resource copy failure")
        return original_copy2(source, destination, *args, **kwargs)

    monkeypatch.setattr(exporter.shutil, "copy2", fail_resource_copy)

    with pytest.raises(OSError, match="injected resource copy failure"):
        exporter._publish_web_player(request, host, None)

    for name, expected in old_bytes.items():
        assert (output / name).read_bytes() == expected
    assert not list(output.glob(f"infernux-player.{new_revision}.*"))
    assert not list(output.glob(".*.tmp"))


def test_web_export_publishes_versioned_cooked_player(monkeypatch, tmp_path):
    module = _web_module(monkeypatch)
    exporter_module = importlib.import_module("infernux_web.exporter")
    exporter = module.WebPlatformExporter()
    installed = _installed_web_payload(tmp_path)
    monkeypatch.setattr(
        exporter,
        "doctor",
        lambda _request: importlib.import_module("infernux.engine.build").CapabilityReport(
            True,
            details={
                "distribution": "fixture",
                "emsdk_root": "/fixture/emsdk",
                "cpython_root": "/fixture/cpython",
                "source_root": str(ROOT),
                "player_root": str(installed / "player"),
                "player": {"python_runtime": _web_python_runtime_manifest()},
            },
        ),
    )
    request = _request(tmp_path)
    project_template = Path(request.project_root) / "ProjectSettings" / "WebTemplate"
    project_template.mkdir(parents=True)
    (project_template / "shell.html").write_text(
        "\n".join(
            (
                '<canvas id="canvas"></canvas>',
                "@INFERNUX_WEB_ASSET_REVISION@",
                "@INFERNUX_WEB_DISPLAY_MODE@",
                "@INFERNUX_WEB_CANVAS_WIDTH@",
                "@INFERNUX_WEB_CANVAS_HEIGHT@",
                "{{{ SCRIPT }}}",
            )
        ),
        encoding="utf-8",
    )
    (project_template / "theme").mkdir()
    (project_template / "theme" / "site.css").write_text(
        "body { background: black; }\n",
        encoding="utf-8",
    )
    platform_cook = importlib.import_module("infernux.engine.platform_content_cook")

    def cook(_request, staging, *, player_runtime_root, **_kwargs):
        assert player_runtime_root == installed / "player"
        data = staging / "Balance_Data"
        data.mkdir()
        return platform_cook.PlatformContentCookResult("Balance", data, {})

    monkeypatch.setattr(platform_cook, "cook_platform_content", cook)
    monkeypatch.setattr(
        exporter_module,
        "_stage_engine_python_package",
        lambda _request, _assets, _source_root: None,
    )
    monkeypatch.setattr(
        exporter_module,
        "_stage_web_branding",
        lambda _assets, _source_root, _game_name: None,
    )
    revision = "1234567890abcdef12345678"

    captured_presentation = {}
    captured_template = {}

    def _build_host(
        _request,
        staging,
        player_assets,
        _details,
        _source_root,
        presentation,
        web_shell,
        web_template,
    ):
        captured_presentation.update(presentation)
        captured_template.update(shell=web_shell, root=web_template)
        host_build = staging / "host-build"
        host_build.mkdir(parents=True)
        (host_build / "infernux-player.html").write_text(
            "\n".join(
                (
                    f"const assetRevision = '{revision}';",
                    f"infernux-player.{revision}.js",
                    "'infernux-runtime.wasm': `infernux-player.${assetRevision}.wasm`,",
                    "'infernux-runtime.data': `infernux-player.${assetRevision}.data`,",
                )
            ),
            encoding="utf-8",
        )
        for suffix in ("js", "wasm", "data", "inxpkg"):
            (host_build / f"infernux-player.{revision}.{suffix}").write_bytes(suffix.encode("ascii"))
        (host_build / "infernux-logo.png").write_bytes(b"png")
        for name in (
            "infernux-favicon.png",
            "infernux-icon-192.png",
            "infernux-icon-512.png",
            "infernux.webmanifest",
            "infernux-branding.js",
        ):
            (host_build / name).write_bytes(name.encode("ascii"))
        shutil.copy2(
            player_assets / "infernux-webgpu-capabilities.json",
            host_build / "infernux-webgpu-capabilities.json",
        )
        return ("host built",)

    monkeypatch.setattr(exporter_module, "_assemble_web_host", _build_host)

    result = exporter.execute(request, exporter.create_plan(request))

    assert result.success
    assert result.diagnostics == ()
    license_root = Path(request.output_dir) / "licenses"
    assert [item.kind for item in result.artifacts if not Path(item.path).is_relative_to(license_root)] == [
        "html",
        "js",
        "wasm",
        "data",
        "inxpkg",
        "png",
        "png",
        "png",
        "png",
        "webmanifest",
        "js",
        "json",
        "css",
    ]
    assert any(Path(item.path).is_relative_to(license_root) for item in result.artifacts)
    assert all(Path(item.path).is_file() for item in result.artifacts)
    assert (Path(request.output_dir) / "licenses/infernux/utf8proc/LICENSE.md").read_bytes() == (
        ROOT / "licenses/utf8proc/LICENSE.md"
    ).read_bytes()
    assert result.manifest["scope"] == "cooked-player"
    assert result.manifest["game"] == "Balance"
    assert result.manifest["asset_revision"] == revision
    assert result.manifest["entry_point"] == "infernux-player.html"
    assert result.manifest["python_runtime"] == _web_python_runtime_manifest()
    assert result.manifest["web_template"] == "project"
    assert result.manifest["presentation"] == {
        "display_mode": "fullscreen_borderless",
        "window_width": 1280,
        "window_height": 720,
        "render_output": {"width": 0, "height": 0, "filter": "linear"},
        "frame_pacing": {"vsync": True, "max_fps": 0},
    }
    capability_manifest = result.manifest["webgpu_capabilities"]
    assert capability_manifest["path"] == "infernux-webgpu-capabilities.json"
    assert capability_manifest["open_parity_gates"] == []
    published_capabilities = json.loads(
        (Path(request.output_dir) / "infernux-webgpu-capabilities.json").read_text(encoding="utf-8")
    )
    assert published_capabilities["backend"] == "webgpu"
    assert captured_presentation == result.manifest["presentation"]
    assert captured_template == {
        "shell": (project_template / "shell.html").resolve(),
        "root": project_template.resolve(),
    }
    assert (Path(request.output_dir) / "web-template" / "theme" / "site.css").read_text(
        encoding="utf-8"
    ) == "body { background: black; }\n"
    assert result.logs == ("host built",)






def test_web_asset_revision_covers_content_runtime_and_authored_sources(monkeypatch, tmp_path):
    _web_module(monkeypatch)
    exporter_module = importlib.import_module("infernux_web.exporter")
    staging = tmp_path / "staging"
    player = staging / "player-assets"
    runtime = tmp_path / "runtime"
    for root in (player, runtime):
        root.mkdir(parents=True)
    (player / "Content.inxpkg").write_bytes(b"content")
    (runtime / "main.cpp").write_bytes(b"runtime")
    (player / "effect.frag.py").write_bytes(b"authored shader")
    project_template = tmp_path / "project-template"
    project_template.mkdir()
    (project_template / "shell.html").write_bytes(b"custom shell")

    fullscreen = {
        "display_mode": "fullscreen_borderless",
        "window_width": 1280,
        "window_height": 720,
    }
    first = exporter_module._web_asset_revision(staging, player, runtime, presentation=fullscreen)
    (runtime / "main.cpp").write_bytes(b"runtime changed")
    second = exporter_module._web_asset_revision(staging, player, runtime, presentation=fullscreen)
    bytecode = player / "python" / "site-packages" / "infernux" / "__pycache__"
    bytecode.mkdir(parents=True)
    (bytecode / "runtime.cpython-313.opt-1.pyc").write_bytes(b"compiled")
    third = exporter_module._web_asset_revision(staging, player, runtime, presentation=fullscreen)
    windowed = exporter_module._web_asset_revision(
        staging,
        player,
        runtime,
        presentation={**fullscreen, "display_mode": "windowed"},
    )
    custom = exporter_module._web_asset_revision(
        staging,
        player,
        runtime,
        presentation=fullscreen,
        project_template_root=project_template,
    )
    (project_template / "shell.html").write_bytes(b"custom shell changed")
    custom_changed = exporter_module._web_asset_revision(
        staging,
        player,
        runtime,
        presentation=fullscreen,
        project_template_root=project_template,
    )

    assert re.fullmatch(r"[0-9a-f]{24}", first)
    assert first != second
    assert second != third
    assert third != windowed
    assert custom != custom_changed
