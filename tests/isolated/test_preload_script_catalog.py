"""Preload discovery consumes published script identities, including bytecode."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from infernux.engine.path_utils import path_key
from infernux.plugins.preload import PreloadManager
from infernux.plugins.project_index import project_guid_paths
from infernux.plugins.registry import PluginRegistry


def setup_catalog(tmp_path):
    (tmp_path / "Assets").mkdir()
    registry = PluginRegistry(str(tmp_path))
    document = registry.load()
    document["installed"] = [{
        "reference": "vendor/catalog", "engine": "", "enabled": True,
        "control": {"guid": "control"},
        "files": [{"guid": "moved", "path_hint": "Packages/vendor/catalog/runtime/old.py", "role": "runtime"},
                  {"guid": "compiled", "path_hint": "Packages/vendor/catalog/runtime/compiled.py",
                   "compiled_path_hint": "Packages/vendor/catalog/runtime/compiled.pyc", "role": "runtime"}],
    }]
    registry.save(document)
    rows = []

    class Database:
        project_root = str(tmp_path)

        def get_script_guid_paths(self):
            return tuple(rows)

        def get_all_guids(self):
            pytest.fail("preload enumerated unrelated asset GUIDs")

        def get_path_from_guid(self, guid):
            pytest.fail("preload resolved individual GUIDs instead of the published batch")

    manager = PreloadManager(str(tmp_path), registry=registry, runtime=True,
                             engine=SimpleNamespace(get_asset_database=lambda: Database()))
    return manager, rows


def put(root, relative):
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"VALUE = 1\n" if relative.endswith(".py") else b"")
    return str(target)


def test_preload_script_batch_retains_moved_package_owner_and_compiled_hint(tmp_path):
    manager, rows = setup_catalog(tmp_path)
    source = put(tmp_path, "Assets/project.py")
    moved = put(tmp_path, "Assets/moved.py")
    compiled = put(tmp_path, "Packages/vendor/catalog/runtime/compiled.pyc")
    rows.extend((("project", source), ("moved", moved), ("duplicate-path", source)))
    assert list(manager._source_paths()) == sorted((source, moved, compiled), key=path_key)
    assert manager.package_reference_for_path(moved) == "vendor/catalog"
    assert manager.package_reference_for_path(compiled) == "vendor/catalog"
    assert manager._package_source_paths("vendor/catalog") == tuple(sorted((moved, compiled), key=path_key))

    # An accepted catalog publication and a reload boundary retire old aliases.
    replacement = put(tmp_path, "Assets/replacement.pyc")
    rows[:] = [("moved", replacement)]
    manager._refresh_package_readiness()
    manager._ownership_cache = None
    assert list(manager._source_paths()) == sorted((replacement, compiled), key=path_key)
    assert manager.package_reference_for_path(replacement) == "vendor/catalog"


def test_script_query_filters_virtual_missing_and_other_project_paths(tmp_path):
    manager, rows = setup_catalog(tmp_path)
    source = put(tmp_path, "Assets/source.py")
    rows.extend((("ok", source), ("missing", str(tmp_path / "Assets/missing.py")),
                 ("virtual", source + "::virtual:body.py"),
                 ("outside", str(tmp_path.parent / "elsewhere.py")),
                 ("wrong-kind", put(tmp_path, "Assets/data.txt"))))
    assert project_guid_paths(str(tmp_path), engine=manager.engine, scripts_only=True) == ({"ok": source}, True)
    rows.append(("ok", put(tmp_path, "Assets/conflicting.py")))
    with pytest.raises(ValueError, match="duplicate GUID"):
        project_guid_paths(str(tmp_path), engine=manager.engine, scripts_only=True)


def test_native_script_query_failure_does_not_fall_back_to_disk(tmp_path, monkeypatch):
    manager, _rows = setup_catalog(tmp_path)
    database = manager.engine.get_asset_database()
    def fail():
        raise RuntimeError("catalog unavailable")
    database.get_script_guid_paths = fail
    manager.engine.get_asset_database = lambda: database
    monkeypatch.setattr("infernux.plugins.project_index._scan_guid_paths", lambda _root: pytest.fail("disk fallback"))
    with pytest.raises(RuntimeError, match="catalog unavailable"):
        list(manager._source_paths())
