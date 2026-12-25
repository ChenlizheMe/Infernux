"""Regression tests for file watcher events, asset deletion, and path normalization."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from infernux.core.assets import AssetManager
from infernux.core.document_store import (
    DocumentStore,
    capture_document_file_state,
    submit_document_text,
    write_document_text,
)
from infernux.engine.interaction.documents import (
    DocumentIdentityKind,
    DocumentKey,
    DocumentKind,
    DocumentRegistry,
    DocumentState,
)
from infernux.engine.path_utils import path_key
from infernux.engine.ui.project_file_ops import delete_item


def test_document_store_16_slot_self_write_ring_and_external_clear(tmp_path: Path) -> None:
    target = tmp_path / "Assets" / "Materials" / "中文材质_Test.mat"
    target_str = str(target)

    states = []
    # All 12 writes fit in the 16-entry history.
    for i in range(12):
        payload = f'{{"name": "Mat", "roughness": {i / 20.0:.4f}}}\n'
        write_document_text(target_str, payload)
        state = capture_document_file_state(target_str)
        states.append(state)

    for idx, st in enumerate(states):
        assert DocumentStore.matches_recent_self_write(target_str, st), f"slot {idx} evicted prematurely"
    assert DocumentStore.is_current_disk_self_write(target_str)

    # Simulate an external tool (e.g. VS Code) writing new content directly via Python open()
    target.write_text('{"name": "Mat", "roughness": 0.9999, "external": true}\n', encoding="utf-8")
    ext_state = capture_document_file_state(target_str)
    assert not DocumentStore.matches_recent_self_write(target_str, ext_state)
    assert not DocumentStore.is_current_disk_self_write(target_str)

    # An external change resets the self-write history so a later revert can be detected.
    AssetManager.note_imported_disk_change(target_str, source_unchanged=False)
    assert not DocumentStore.matches_recent_self_write(target_str, states[0])


@pytest.mark.parametrize("external_payload", ("version one", "version two"))
@pytest.mark.parametrize("atomic_replace", (False, True))
def test_external_rewrite_of_self_written_bytes_is_not_an_echo(
    tmp_path: Path, monkeypatch, external_payload: str, atomic_replace: bool,
) -> None:
    target = tmp_path / "watched.mat"
    target_str = str(target)
    write_document_text(target_str, "version one")
    write_document_text(target_str, "version two")
    current = capture_document_file_state(target_str)
    AssetManager.register_local_commit(target_str, commit_token="latest-save", file_state=current)

    # Repeated/delayed notifications of the actual publication remain echoes.
    for _ in range(3):
        assert DocumentStore.is_current_disk_self_write(target_str)
        assert AssetManager.local_write_event_state(target_str) == "ack"

    original_stat = target.stat()
    if atomic_replace:
        replacement = tmp_path / "replacement.mat"
        replacement.write_text(external_payload, encoding="utf-8")
        os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        replacement.replace(target)
    else:
        target.write_text(external_payload, encoding="utf-8")
        os.utime(target, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    external_state = capture_document_file_state(target_str)
    assert not DocumentStore.matches_recent_self_write(target_str, external_state)
    assert not DocumentStore.is_current_disk_self_write(target_str)
    assert AssetManager.local_write_event_state(target_str) == "none"
    assert not AssetManager.is_watcher_echo_suppressed("modified", target_str)

    # Exercise the Python ledger even if the native query is unavailable.
    monkeypatch.setattr(DocumentStore, "is_current_disk_self_write", classmethod(lambda cls, path: False))
    assert AssetManager.local_write_event_state(target_str) == "none"
    assert not AssetManager.is_watcher_echo_suppressed("modified", target_str)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux inotify revision tracking")
def test_same_tick_external_write_invalidates_both_echo_checks(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "collision.mat"
    path = str(target)
    write_document_text(path, "unchanged bytes")
    published = capture_document_file_state(path)
    AssetManager.register_local_commit(path, commit_token="save", file_state=published)
    assert DocumentStore.matches_recent_self_write(path, published)
    assert AssetManager.local_write_event_state(path) == "ack"

    # Force the metadata collision independently of the host filesystem clock.
    target.write_text("unchanged bytes", encoding="utf-8")
    monkeypatch.setattr("infernux.core.document_store.capture_document_file_state", lambda _: published)
    assert not DocumentStore.matches_recent_self_write(path, published)
    assert not DocumentStore.is_current_disk_self_write(path)
    assert AssetManager.local_write_event_state(path) == "none"
    AssetManager.note_imported_disk_change(path, source_unchanged=False)


def test_delayed_self_write_echo_preserves_newer_memory_draft_while_external_edit_silently_reloads(
    tmp_path: Path,
) -> None:
    registry = DocumentRegistry()
    mat_path = tmp_path / "Assets" / "hero.mat"
    mat_path.parent.mkdir(parents=True, exist_ok=True)
    mat_str = str(mat_path)

    write_document_text(mat_str, '{"roughness": 0.1}\n')
    v0_state = capture_document_file_state(mat_str)

    reloaded_payloads: list[str] = []

    class _MatController:
        def reload_from_resource(self, *, document_id: str, resource_path: str):
            reloaded_payloads.append(Path(resource_path).read_text(encoding="utf-8"))
            return True

    controller = _MatController()
    doc = registry.create(
        DocumentKind.MATERIAL,
        "hero.mat",
        key=DocumentKey.asset(DocumentKind.MATERIAL, "a" * 32),
        resource_path=mat_str,
        controller=controller,
    )

    # Edit V2 in memory before the watcher receives the engine's V1 write.
    ticket = submit_document_text(mat_str, '{"roughness": 0.5}\n')
    ticket.wait()
    registry.mark_changed(doc.document_id, view_id="inspector")
    assert doc.is_dirty

    # The delayed V1 notification leaves the in-memory edit intact.
    preflight = registry.preflight_external_resource_change(mat_str, guid="a" * 32)
    assert preflight is False
    assert doc.is_dirty
    assert doc.state is DocumentState.READY
    assert reloaded_payloads == []

    # A genuine external edit reloads a non-scene asset.
    mat_path.write_text('{"roughness": 0.85, "source": "external_dcc"}\n', encoding="utf-8")
    ext_preflight = registry.preflight_external_resource_change(mat_str, guid="a" * 32)
    assert ext_preflight is True
    registry.publish_external_resource_change(mat_str, guid="a" * 32)
    assert len(reloaded_payloads) == 1
    assert '"external_dcc"' in reloaded_payloads[0]
    assert doc.state is DocumentState.READY
    assert not doc.is_dirty


def test_dirty_scene_conflicts_on_external_change_for_user_resolution(tmp_path: Path) -> None:
    registry = DocumentRegistry()
    scene_path = tmp_path / "Assets" / "Main.scene"
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    scene_str = str(scene_path)

    write_document_text(scene_str, '{"entities": []}\n')
    v0_state = capture_document_file_state(scene_str)

    scene_doc = registry.create(
        DocumentKind.SCENE,
        "Main.scene",
        key=DocumentKey.asset(DocumentKind.SCENE, "b" * 32),
        resource_path=scene_str,
        controller=MagicMock(),
    )
    registry.mark_changed(scene_doc.document_id, view_id="scene_view")

    # An external scene edit enters the conflict workflow.
    scene_path.write_text('{"entities": ["external_actor"]}\n', encoding="utf-8")
    preflight = registry.preflight_external_resource_change(scene_str, guid="b" * 32)
    assert preflight is False
    assert scene_doc.state is DocumentState.CONFLICT
    assert scene_doc.is_dirty


def test_two_phase_delete_preserves_meta_and_guid_when_file_locked(tmp_path: Path, monkeypatch) -> None:
    project_root = tmp_path / "Proj"
    assets_dir = project_root / "Assets"
    (project_root / "Library").mkdir(parents=True)
    assets_dir.mkdir(parents=True)

    tex_file = assets_dir / "locked_tex.png"
    meta_file = assets_dir / "locked_tex.png.meta"
    tex_file.write_bytes(b"\x89PNG\r\n\x1a\n")
    meta_file.write_text('{"guid": "11112222333344445555666677778888"}\n', encoding="utf-8")

    fake_db = MagicMock()
    fake_db.project_root = str(project_root)
    fake_db.get_deletion_write_paths.return_value = [str(tex_file), str(meta_file)]
    fake_db.get_guid_from_path.return_value = "11112222333344445555666677778888"

    delete_asset_calls: list[str] = []
    monkeypatch.setattr(
        AssetManager,
        "delete_asset",
        classmethod(lambda cls, p, **kw: delete_asset_calls.append(p) or True),
    )

    # Simulate an exclusive OS file handle without FILE_SHARE_DELETE on Windows
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.CreateFileW(
            str(tex_file),
            0x80000000,  # GENERIC_READ
            0x00000001,  # Omit FILE_SHARE_DELETE to block moving the open file.
            None,
            3,  # OPEN_EXISTING
            0,
            None,
        )
        try:
            ok = delete_item(str(tex_file), asset_database=fake_db)
            assert ok is False
            # A failed move leaves metadata and its asset registration intact.
            assert delete_asset_calls == []
            assert tex_file.exists()
            assert meta_file.exists()
        finally:
            if handle and handle != -1:
                kernel32.CloseHandle(handle)

    # Retry after releasing the lock and remove the file and metadata.
    ok_unlocked = delete_item(str(tex_file), asset_database=fake_db)
    assert ok_unlocked is True
    assert len(delete_asset_calls) == 1
    assert not tex_file.exists()
    assert not meta_file.exists()


def test_invariant_unicode_path_keys_turkish_and_cjk(tmp_path: Path) -> None:
    from infernux.lib import _Infernux

    fn = getattr(_Infernux, "_lexical_filesystem_path_key", None)
    assert callable(fn), "_lexical_filesystem_path_key must be bound on _Infernux"
    p1 = str(tmp_path / "Assets" / "ISTANBUL_Shader" / "测试材质.mat")
    p2 = str(tmp_path / "Assets" / "istanbul_shader" / "测试材质.mat")
    if os.name == "nt":
        assert fn(p1) == fn(p2)
        assert path_key(p1) == path_key(p2)
