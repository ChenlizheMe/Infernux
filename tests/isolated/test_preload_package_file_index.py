"""Preload file identity projection follows the observed package ledger."""
import os
from pathlib import Path

import pytest

from infernux.plugins import preload
from infernux.plugins.registry import PluginRegistry


def manager_with_package(tmp_path):
    registry = PluginRegistry(str(tmp_path))
    document = registry.load()
    document["installed"] = [{
        "reference": "vendor/cache", "engine": "", "enabled": True,
        "files": [{"guid": "script-guid", "path_hint": "Packages/vendor/cache/A.py",
                   "compiled_path_hint": "Packages/vendor/cache/A.pyc"}],
        "control": {"guid": "control-guid"},
    }]
    registry.save(document)
    return preload.PreloadManager(str(tmp_path), runtime=True, registry=registry)


def test_preload_reuses_file_projection_until_registry_external_revision_changes(tmp_path, monkeypatch):
    manager = manager_with_package(tmp_path)
    observed = []
    original_key = preload.script_path_key

    def observe(path):
        observed.append(path)
        return original_key(path)

    monkeypatch.setattr(preload, "script_path_key", observe)
    initial = manager._package_file_records()
    assert len(initial) == 2 and len(observed) == 2
    assert manager._package_file_records() is initial and len(observed) == 2
    ledger = Path(manager.registry.path)
    stat = ledger.stat()
    source = ledger.read_text(encoding="utf-8")
    changed = source.replace("cache/A.py", "cache/B.py")
    assert len(changed) == len(source)
    ledger.write_text(changed, encoding="utf-8")
    os.utime(ledger, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    current = manager._package_file_records()
    assert current is not initial and len(observed) == 4
    assert original_key(str(tmp_path / "Packages/vendor/cache/B.pyc")) in current
    assert original_key(str(tmp_path / "Packages/vendor/cache/A.pyc")) not in current
    assert manager._package_file_records() is current and len(observed) == 4


def test_reload_boundary_reprojects_aliases_and_corrupt_ledger_cannot_reuse_old_index(tmp_path):
    manager = manager_with_package(tmp_path)
    initial = manager._package_file_records()
    manager._refresh_package_readiness()
    assert manager._package_file_records() is not initial
    Path(manager.registry.path).write_text("{ damaged ledger", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        manager._package_file_records()
