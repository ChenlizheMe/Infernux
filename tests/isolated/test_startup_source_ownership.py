"""Source ownership checks do not need an Editor or a rendering device."""

import json
import os
import py_compile
import sys
from types import ModuleType

import pytest


@pytest.mark.parametrize("bytecode_only", (False, True))
def test_script_module_identity_uses_the_resolved_source_or_bytecode(tmp_path, bytecode_only):
    from infernux.engine import project_context as context

    folder = tmp_path / "Assets" / "scripts"
    folder.mkdir(parents=True)
    source = folder / "provider.py"
    source.write_text("value = 1\n", encoding="utf-8")
    if bytecode_only:
        py_compile.compile(str(source), cfile=str(source) + "c", doraise=True)
        source.unlink()
    with context.using_project_root(str(tmp_path)):
        assert context.get_script_module_name(str(source)) == "scripts.provider"
        assert context.get_script_import_paths(str(source)) == [str(tmp_path / "Assets"), str(folder)]
        assert context.resolve_script_path(str(source)) == context.resolved_path(
            str(source) + "c" if bytecode_only else str(source))


def test_graph_ownership_observes_package_enablement_with_captured_roots(tmp_path):
    from infernux.engine.script_dependency_graph import ScriptDependencyGraph

    assets = tmp_path / "Assets"
    package = tmp_path / "Packages" / "vendor" / "tool"
    settings = tmp_path / "ProjectSettings"
    assets.mkdir()
    (package / "editor").mkdir(parents=True)
    (package / "inx_package.json").write_text("{}", encoding="utf-8")
    settings.mkdir()
    registry = settings / "InxPlugins.json"
    source = package / "editor" / "entry.py"
    source.write_text("value = 1\n", encoding="utf-8")
    graph = ScriptDependencyGraph(tmp_path)
    assert graph.owns_path(assets / "component.py")
    assert graph.owns_path(source)
    registry.write_text(json.dumps({"installed": [{"reference": "vendor/tool", "enabled": False}]}), encoding="utf-8")
    assert not graph.owns_path(source)
    registry.write_text(json.dumps({"installed": [{"reference": "vendor/tool", "enabled": True}]}), encoding="utf-8")
    assert graph.owns_path(source)
    external = tmp_path / "external" / "registered.py"
    assert not graph.owns_path(external)
    graph.register_source(external, "explicit_provider")
    assert graph.owns_path(external)


def test_owned_library_lookup_resolves_candidate_once_for_multiple_providers(tmp_path, monkeypatch):
    from infernux.engine import project_context as context

    roots = tuple(context.resolved_path(tmp_path / f"provider-{index}") for index in range(8))
    monkeypatch.setattr(context, "_preload_python_libraries", {"providers": roots})
    resolve = context.resolved_path
    queries = []

    def tracked(path):
        queries.append(str(path))
        return resolve(path)

    monkeypatch.setattr(context, "resolved_path", tracked)
    assert context.is_preload_python_library(tmp_path / "provider-7" / "source.py")
    assert len(queries) == 1
    queries.clear()
    assert not context.is_preload_python_library(tmp_path / "provider-70" / "source.py")
    assert len(queries) == 1


def test_shared_library_promotion_uses_executed_source_identity(tmp_path, monkeypatch):
    from infernux.components import serializable_object as serializable
    from infernux.engine import path_utils

    name = "startup_accepted_library"
    root = tmp_path / "library"
    root.mkdir()
    source = root / "provider.py"
    module = ModuleType(name)
    # The loaded provider owns the executed source, even if its public file
    # spelling changes before the preload declares that ownership.
    module.__file__ = str(tmp_path / "another-provider.py")
    module.__infernux_source__ = (path_utils.path_key(source), "accepted-source")
    module.__infernux_serializable_catalog__ = serializable._AUTHOR_SERIALIZABLE_REGISTRY
    declaration = type("Settings", (), {"__module__": name})
    identity = name + ":Settings"
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(serializable._AUTHOR_SERIALIZABLE_REGISTRY, identity, declaration)
    monkeypatch.setattr(serializable, "_SHARED_SERIALIZABLE_REGISTRY", {})
    serializable._promote_shared_library_types(str(root))
    assert serializable._SHARED_SERIALIZABLE_REGISTRY[identity] is declaration
    assert identity not in serializable._AUTHOR_SERIALIZABLE_REGISTRY
    assert module.__infernux_serializable_catalog__ is serializable._SHARED_SERIALIZABLE_REGISTRY


def test_library_promotion_resolves_parent_aliases_in_both_directions(tmp_path, monkeypatch, directory_junction):
    from infernux.components import serializable_object as serializable

    library, outside = tmp_path / "library", tmp_path / "outside"
    library.mkdir()
    outside.mkdir()
    for folder in (library, outside):
        (folder / "provider.py").write_text("value = 1\n", encoding="utf-8")
    escape, alias = library / "redirected", outside / "library-alias"
    if os.name == "nt":
        directory_junction(escape, outside)
        directory_junction(alias, library)
    else:
        escape.symlink_to(outside, target_is_directory=True)
        alias.symlink_to(library, target_is_directory=True)

    monkeypatch.setattr(serializable, "_SHARED_SERIALIZABLE_REGISTRY", {})
    declarations = {}
    for name, path in (("startup_escaped_provider", escape / "provider.py"),
                       ("startup_aliased_provider", alias / "provider.py")):
        module = ModuleType(name)
        module.__file__ = str(path)
        module.__infernux_serializable_catalog__ = serializable._AUTHOR_SERIALIZABLE_REGISTRY
        declaration = type("Settings", (), {"__module__": name})
        identity = name + ":Settings"
        declarations[name] = (identity, declaration)
        monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setitem(serializable._AUTHOR_SERIALIZABLE_REGISTRY, identity, declaration)
    serializable._promote_shared_library_types(str(library))
    identity, declaration = declarations["startup_escaped_provider"]
    assert serializable._AUTHOR_SERIALIZABLE_REGISTRY[identity] is declaration
    assert identity not in serializable._SHARED_SERIALIZABLE_REGISTRY
    identity, declaration = declarations["startup_aliased_provider"]
    assert serializable._SHARED_SERIALIZABLE_REGISTRY[identity] is declaration
    assert identity not in serializable._AUTHOR_SERIALIZABLE_REGISTRY
