"""Text history follows a GUID across checkout changes, never a reused path."""

from pathlib import Path

import pytest

from infernux.core.assets import AssetManager
from infernux.engine.interaction import EditorInteractionCore
from infernux.engine.undo import UndoManager
from infernux.host import EditorAutomationHost, MainThreadCommandQueue, OperationRegistry
from infernux.host.asset_operations import build_asset_operations
from model_test_support import remove_model_test_folder


@pytest.fixture
def text_host(engine, scene, tmp_path, monkeypatch):
    database = engine.get_asset_database()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    monkeypatch.setattr(UndoManager, "_instance", None)
    monkeypatch.setattr(EditorAutomationHost, "_provider", None)
    core = EditorInteractionCore()
    core.project_assets.configure(database.project_root, database)
    history = UndoManager(core.action_journal)
    EditorAutomationHost.set_provider(EditorAutomationHost())
    queue = MainThreadCommandQueue.instance()
    queue.drain()
    registry = OperationRegistry()
    for operation in build_asset_operations(database.project_root):
        registry.register(operation)
    folder = Path(database.assets_root) / tmp_path.name
    folder.mkdir()

    def execute(name, **arguments):
        return registry.execute(name, arguments, capabilities=("asset.*",))

    try:
        yield execute, database, core, history, folder
    finally:
        core.shutdown()
        queue.release_owner("Text asset history test complete")
        remove_model_test_folder(database, folder)


def _asset(database, path, content=b"A original\n"):
    path.write_bytes(content)
    result = AssetManager.import_asset(str(path), database=database)
    assert result, result.error
    return result.guid


def _relocate(execute, path, moved):
    path.replace(moved)
    Path(str(path) + ".meta").replace(Path(str(moved) + ".meta"))
    path.write_bytes(b"B collaborator\n")
    execute("infernux.asset.refresh")


@pytest.mark.parametrize("player_catalog", [False, True])
def test_remote_refresh_keeps_the_editor_frame_driver_running(text_host, engine, monkeypatch, player_catalog):
    from concurrent.futures import ThreadPoolExecutor

    from infernux.engine.resources_manager import ResourceChangeHandler, ResourcesManager
    from infernux.engine.player_build_preflight import publish_player_asset_catalog_for_host
    from infernux.host.operations import OperationError
    from infernux.lib import ShaderCompilationError
    from test_material_preview_retirement import pump_until

    execute, database, _, _, folder = text_host
    monkeypatch.setattr(ResourcesManager, "_instance", None)
    manager = ResourcesManager(database.project_root, engine)
    manager._startup_prepared = True
    source = folder / "RemoteRefresh.shaderlib.py"
    script = folder / "catalog_payload.py"
    if player_catalog:
        script.write_text("value = 42\n", encoding="utf-8")
    script_batches = []
    begin_scripts = ResourceChangeHandler.begin_script_source_publication

    def begin(handler, paths, **options):
        script_batches.append(tuple(paths))
        return begin_scripts(handler, paths, **options)

    def reject_sync_scripts(*_args, **_kwargs):
        pytest.fail("The frame-driven Player build must not drain script work synchronously")

    monkeypatch.setattr(ResourceChangeHandler, "begin_script_source_publication", begin)
    monkeypatch.setattr(ResourceChangeHandler, "publish_script_sources", reject_sync_scripts)
    complete_refresh = AssetManager._run_catalog_refresh
    calls = []

    def observe(cls, complete):
        calls.append(complete.__name__)
        return complete_refresh(complete)

    monkeypatch.setattr(AssetManager, "_run_catalog_refresh", classmethod(observe))

    request = (
        (lambda: publish_player_asset_catalog_for_host(database.project_root))
        if player_catalog else (lambda: execute("infernux.asset.refresh"))
    )

    def finish(future):
        def tick(_):
            MainThreadCommandQueue.instance().drain()
            manager.process_pending_reloads()
            return future.done()

        pump_until(engine, tick)
        return future.result()

    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            source.write_text("import infernux.shader as shader\ndef color( -> shader.float:\n", encoding="utf-8")
            with pytest.raises(ShaderCompilationError if player_catalog else OperationError) as failed:
                finish(worker.submit(request))
            diagnostics = failed.value.diagnostics if player_catalog else failed.value.details["diagnostics"]
            assert diagnostics[0]["code"] == "author.syntax"
            assert not database.get_guid_from_path(str(source))

            source.write_text("import infernux.shader as shader\ndef color() -> shader.float:\n    return 1.0\n",
                              encoding="utf-8")
            result = finish(worker.submit(request))
            guid = database.get_guid_from_path(str(source))
            assert guid
            unchanged = finish(worker.submit(request))
            if player_catalog:
                assert Path(result["path"]).is_file()
                assert any(row["guid"] == guid for row in result["entries"])
                assert any(row["guid"] == database.get_guid_from_path(str(script)) for row in result["entries"])
                assert unchanged["entries"] == result["entries"]
                assert len(script_batches) == 1
                script.write_text("value = 431\n", encoding="utf-8")
                changed = finish(worker.submit(request))
                assert changed["entries"] != result["entries"]
                assert len(script_batches) == 2
            else:
                assert result["scanned"] and result["imported"]
                assert unchanged["asset_count"] == result["asset_count"]
            assert calls and set(calls) == {"try_commit_refresh"}
        finally:
            manager.cleanup()


@pytest.mark.parametrize("notify", [False, True])
def test_text_history_undo_redo_follows_guid_when_old_path_is_reused(text_host, notify):
    execute, database, core, history, folder = text_host
    path = folder / "Notes.txt"
    guid = _asset(database, path)
    execute("infernux.asset.text.set", asset_guid=guid, content="A edited\n")
    moved = folder / "Moved.txt"
    _relocate(execute, path, moved)
    other_guid = database.get_guid_from_path(str(path))
    assert other_guid and other_guid != guid
    if notify:
        core.asset_mutations.publish_move(str(path), str(moved), guid=guid)
    for _ in range(2):
        history.undo()
        assert path.read_bytes() == b"B collaborator\n"
        assert moved.read_bytes() == b"A original\n"
        history.redo()
        assert path.read_bytes() == b"B collaborator\n"
        assert moved.read_bytes() == b"A edited\n"
        assert database.get_guid_from_path(str(path)) == other_guid
        assert database.get_guid_from_path(str(moved)) == guid


def test_text_history_rejects_removed_identity_even_if_replacement_has_same_content(text_host):
    execute, database, _, history, folder = text_host
    path = folder / "Notes.txt"
    guid = _asset(database, path)
    execute("infernux.asset.text.set", asset_guid=guid, content="A edited\n")
    command = history.action_journal.peek_undo().action
    assert database.delete_asset(str(path))
    path.unlink(missing_ok=True)
    Path(str(path) + ".meta").unlink(missing_ok=True)
    other_guid = _asset(database, path, b"A edited\n")
    assert other_guid != guid
    with pytest.raises(RuntimeError, match="identity"):
        command.undo()
    assert path.read_bytes() == b"A edited\n"
    assert database.get_guid_from_path(str(path)) == other_guid


@pytest.mark.parametrize("direction", ["undo", "redo"])
def test_text_history_rejects_external_revision(text_host, direction):
    execute, database, _, history, folder = text_host
    path = folder / "Notes.txt"
    guid = _asset(database, path)
    execute("infernux.asset.text.set", asset_guid=guid, content="A edited\n")
    command = history.action_journal.peek_undo().action
    if direction == "redo":
        history.undo()
    path.write_bytes(b"Collaborator revision\n")
    execute("infernux.asset.refresh")
    with pytest.raises(RuntimeError, match="external.*revision"):
        getattr(command, direction)()
    assert path.read_bytes() == b"Collaborator revision\n"


def test_text_history_preserves_original_crlf_bytes_on_undo(text_host):
    execute, database, _, history, folder = text_host
    path = folder / "Notes.txt"
    original = "你好\r\nSecond line\r\n".encode("utf-8")
    guid = _asset(database, path, original)
    read = execute("infernux.asset.text.read", asset_guid=guid)["content"]
    assert read == original.decode("utf-8")
    execute("infernux.asset.text.set", asset_guid=guid, content=read)
    assert not history.action_journal.applied_entries()
    execute("infernux.asset.text.set", asset_guid=guid, content="Edited\n")
    history.undo()
    assert path.read_bytes() == original
    history.redo()
    assert path.read_bytes() == b"Edited\n"


def test_project_shader_text_history_publishes_only_current_valid_draft(text_host, engine, monkeypatch):
    from threading import Event, get_ident
    from types import SimpleNamespace

    from infernux._compiler import shader
    from infernux.core.shader import Shader
    from infernux.debug import DebugConsole
    from infernux.engine.interaction import ActionOrigin, current_action_origin
    from infernux.engine.path_utils import path_key
    from infernux.engine.resources_manager import ResourcesManager
    from infernux.lib import AssetRegistry
    from test_material_preview_retirement import pump_until

    execute, database, _, history, folder = text_host
    source = folder / "HistoryShader.frag.py"
    valid = ('import infernux.shader as shader\n'
             'class HistoryShader(shader.fullscreen):\n'
             f'    shader_id = {folder.name!r}\n'
             '    def main(self) -> shader.vec4:\n'
             '        return shader.vec4(1.0)\n')
    broken = valid.replace("shader.vec4(1.0)", "missing_color()")
    malformed = valid.replace("shader.vec4(1.0)", "shader.vec4(")
    guid = _asset(database, source, valid.encode("utf-8"))
    assert Shader.reload(str(source))
    registry = AssetRegistry.instance()
    initial = registry.get_asset_version(guid)
    monkeypatch.setattr(ResourcesManager, "_instance", None)
    handler = ResourcesManager(database.project_root, engine)._ensure_event_handler()
    owner = get_ident()
    entered, proceed = Event(), Event()
    prepare = shader._prepare_source
    publish = AssetManager._publish_shader_compile_result
    publish_import_failure = AssetManager._publish_shader_import_failure
    receipts = []
    import_diagnostics = []

    def observe(text, path, *args, **kwargs):
        if Path(path) == source:
            assert get_ident() != owner
            if text == broken and not kwargs["metadata_only"]:
                entered.set()
                assert proceed.wait(15)
        return prepare(text, path, *args, **kwargs)

    def set_text(text):
        result = execute("infernux.asset.text.set", asset_guid=guid, content=text)
        assert result["content"] == text and source.read_bytes() == text.encode("utf-8")

    def tick():
        handler.process_pending_reloads()
        database._complete_pending_watcher_import()

    def settled(_):
        tick()
        return not handler.pending_count

    def diagnostic():
        return next((entry for entry in DebugConsole.instance().get_entries()
                     if entry.diagnostic_owner == "asset.compile" and entry.diagnostic_key == path_key(source)), None)

    def observe_publication(cls, path, error, native):
        publish(path, error, native)
        if Path(path) == source:
            receipts.append(current_action_origin())

    def observe_import_failure(cls, path, result):
        if Path(path) == source:
            import_diagnostics.extend(result.shader_diagnostics)
        return publish_import_failure(path, result)

    monkeypatch.setattr(shader, "_prepare_source", observe)
    monkeypatch.setattr(AssetManager, "_publish_shader_compile_result", classmethod(observe_publication))
    monkeypatch.setattr(AssetManager, "_publish_shader_import_failure", classmethod(observe_import_failure))
    try:
        set_text(broken)
        assert not entered.is_set() and registry.get_asset_version(guid) == initial
        tick()
        assert entered.wait(5)
        (_, abandoned, _), = handler._watcher_shader_reloads.values()
        handler.on_modified(SimpleNamespace(is_directory=False, src_path=str(source)))
        handler.process_pending_reloads()
        assert not abandoned.superseded and diagnostic() is None
        assert handler._coordinator.pending_count == 0

        history.undo()
        assert source.read_bytes() == valid.encode("utf-8")
        tick()
        assert abandoned.superseded
        proceed.set()
        pump_until(engine, settled)
        assert registry.get_asset_version(guid) == initial + 1

        history.redo()
        pump_until(engine, settled)
        assert diagnostic().source_line == 5 and "GPU calls" in diagnostic().message
        assert registry.get_asset_version(guid) == initial + 1

        set_text(malformed)
        pump_until(engine, settled)
        assert diagnostic().source_line == 5 and "closed" in diagnostic().message
        imported, = import_diagnostics
        assert imported["code"] == "author.syntax" and imported["phase"] == "author"
        assert (imported["line"], imported["end_line"]) == (5, 5)
        assert imported["column"] > 0 and path_key(imported["path"]) == path_key(source)
        assert registry.get_asset_version(guid) == initial + 1

        set_text(valid.replace("1.0", "0.5"))
        pump_until(engine, settled)
        assert registry.get_asset_version(guid) == initial + 2 and diagnostic() is None
        assert receipts[-1] == ActionOrigin.AUTOMATION

        set_text(broken)
        external = valid.replace("1.0", "0.25")
        source.write_text(external, encoding="utf-8", newline="")
        handler.on_modified(SimpleNamespace(is_directory=False, src_path=str(source)))
        pump_until(engine, settled)
        assert source.read_text(encoding="utf-8") == external
        assert registry.get_asset_version(guid) == initial + 3 and diagnostic() is None
        assert receipts[-1] == ActionOrigin.EXTERNAL
    finally:
        proceed.set()
        handler.cleanup()


def test_shader_metadata_rows_survive_explicit_import_and_reimport(text_host):
    from infernux.core.shader import Shader
    from infernux.debug import DebugConsole
    from infernux.engine.path_utils import path_key
    from infernux.lib import AssetMutationErrorCode

    _, database, _, _, folder = text_host
    source = folder / "测试.frag.py"
    path = str(source)
    draft = ('import infernux.shader as shader\n'
             'class Example(shader.fullscreen):\n'
             "    shader_id = 'project/metadata_diagnostics'\n"
             '    alpha_clip = 2.0\n'
             '    def main(self) -> shader.vec4:\n'
             '        return shader.vec4(1.0)\n')

    def check_failure(result, *, code, line, guid=""):
        assert not result and not result.database_committed
        assert result.error_code == AssetMutationErrorCode.IMPORT_FAILED and result.guid == guid
        item, = result.shader_diagnostics
        assert item["code"] == code and item["line"] == line and item["end_line"] == line
        assert item["column"] > 0 and item["end_column"] >= item["column"]
        assert path_key(item["path"]) == path_key(source)
        assert item["phase"] == "author" and item["severity"] == "error"
        assert any(entry.diagnostic_owner == "asset.compile" and entry.diagnostic_key == path_key(source)
                   and entry.source_line == line and entry.message == item["message"]
                   for entry in DebugConsole.instance().get_entries())

    source.write_text(draft, encoding="utf-8")
    failed = AssetManager.import_asset(path, database=database)
    check_failure(failed, code="author.metadata", line=4)
    valid = draft.replace("alpha_clip = 2.0", "alpha_clip = 0.2")
    source.write_text(valid, encoding="utf-8")
    registered = AssetManager.import_asset(path, database=database)
    assert registered and not registered.shader_diagnostics
    assert Shader.reload(path)

    source.write_text(valid.replace("shader.vec4(1.0)", "shader.vec4("), encoding="utf-8")
    failed = AssetManager.reimport_asset(path, database=database)
    check_failure(failed, code="author.syntax", line=6, guid=registered.guid)
    source.write_text(valid, encoding="utf-8")
    repaired = AssetManager.reimport_asset(path, database=database)
    assert repaired and repaired.guid == registered.guid and not repaired.shader_diagnostics
    assert not any(entry.diagnostic_owner == "asset.compile" and entry.diagnostic_key == path_key(source)
                   for entry in DebugConsole.instance().get_entries())


def test_catalog_refresh_reports_each_shader_and_preserves_published_catalog(text_host):
    from types import SimpleNamespace

    from infernux.debug import DebugConsole
    from infernux.engine.bootstrap import EditorBootstrap
    from infernux.engine.path_utils import path_key
    from infernux.host.operations import OperationError

    execute, database, _, _, folder = text_host
    metadata = folder / "Metadata.frag.py"
    syntax = folder / "语法.frag.py"
    sibling = folder / "Unrelated.txt"
    source = ("import infernux.shader as shader\n"
              "class Example(shader.fullscreen):\n"
              "    shader_id = 'project/refresh_{}'\n"
              "    alpha_clip = 0.2\n"
              "    def main(self) -> shader.vec4:\n"
              "        return shader.vec4(1.0)\n")
    valid_metadata = source.format("metadata")
    valid_syntax = source.format("syntax")
    metadata.write_text(valid_metadata, encoding="utf-8")
    syntax.write_text(valid_syntax, encoding="utf-8")
    execute("infernux.asset.refresh")
    guids = {path: database.get_guid_from_path(str(path)) for path in (metadata, syntax)}
    assert all(guids.values())

    metadata.write_text(valid_metadata.replace("alpha_clip = 0.2", "alpha_clip = 2.0"), encoding="utf-8")
    syntax.write_text(valid_syntax.replace("shader.vec4(1.0)", "shader.vec4("), encoding="utf-8")
    sibling.write_text("publish only after repair", encoding="utf-8")
    with pytest.raises(OperationError) as failed:
        execute("infernux.asset.refresh")

    def active_diagnostics():
        return {entry.diagnostic_key: entry.source_line for entry in DebugConsole.instance().get_entries()
                if entry.diagnostic_owner == "asset.compile" and entry.diagnostic_key in keys}

    keys = {path_key(path): value for path, value in ((metadata, 4), (syntax, 6))}
    try:
        rows = failed.value.details["diagnostics"]
        assert {row["code"] for row in rows} == {"author.metadata", "author.syntax"}
        assert {path_key(row["path"]): row["line"] for row in rows} == keys
        assert all(row["end_line"] == row["line"] and row["end_column"] >= row["column"] > 0 for row in rows)
        assert active_diagnostics() == keys
        assert not database.refresh_pending
        assert not database.contains_path(str(sibling))
        assert not Path(f"{sibling}.meta").exists()

        # An external import can deliver the same rejected revision while the
        # user is fixing the two drafts from the refresh result.
        assert not AssetManager.reimport_asset(str(metadata), database=database)
        assert active_diagnostics() == keys
        metadata.write_text(valid_metadata, encoding="utf-8")
        database.begin_refresh()
        editor = SimpleNamespace(engine=SimpleNamespace(get_asset_database=lambda: database))
        EditorBootstrap._complete_initial_asset_catalog(editor)
        assert not database.refresh_pending
        assert active_diagnostics() == {path_key(syntax): 6}

        syntax.write_text(valid_syntax, encoding="utf-8")
        execute("infernux.asset.refresh")
        assert not active_diagnostics()
        assert database.contains_path(str(sibling))
        assert all(database.get_guid_from_path(str(path)) == guid for path, guid in guids.items())
    finally:
        AssetManager._clear_shader_refresh_diagnostics()


@pytest.mark.parametrize("move", ["project", "watcher", "during_compile"])
def test_pending_shader_text_edit_follows_guid_when_source_moves(text_host, engine, monkeypatch, move):
    from threading import Event
    from types import SimpleNamespace

    from infernux._compiler import shader
    from infernux.core.shader import Shader
    from infernux.engine.resources_manager import ResourcesManager
    from infernux.lib import AssetRegistry

    execute, database, _, _, folder = text_host
    path, moved = folder / "Before.frag.py", folder / "After.frag.py"
    old_id, new_id = f"{folder.name}/old", f"{folder.name}/new"
    source = ("import infernux.shader as shader\n"
              "class Example(shader.fullscreen):\n"
              f"    shader_id = {old_id!r}\n"
              "    def main(self) -> shader.vec4:\n"
              "        return shader.vec4(1.0)\n")
    guid = _asset(database, path, source.encode("utf-8"))
    assert Shader.reload(str(path))
    registry = AssetRegistry.instance()
    version = registry.get_asset_version(guid)
    monkeypatch.setattr(ResourcesManager, "_instance", None)
    handler = ResourcesManager(database.project_root, engine)._ensure_event_handler()
    started, proceed = Event(), Event()
    prepare = shader._prepare_source

    def hold(text, filename, *args, **kwargs):
        if Path(filename) == path and not kwargs["metadata_only"]:
            started.set()
            assert proceed.wait(15)
        return prepare(text, filename, *args, **kwargs)

    try:
        execute("infernux.asset.text.set", asset_guid=guid, content=source.replace(old_id, new_id))
        if move == "during_compile":
            monkeypatch.setattr(shader, "_prepare_source", hold)
            handler.process_pending_reloads()
            database._complete_pending_watcher_import()
            assert started.wait(5)
            (_, superseded, _), = handler._watcher_shader_reloads.values()
        if move == "watcher":
            path.replace(moved)
            handler.on_moved(SimpleNamespace(is_directory=False, src_path=str(path), dest_path=str(moved)))
        else:
            execute("infernux.asset.move", asset_guid=guid, destination=str(moved))
        if move == "during_compile":
            handler.process_pending_reloads()
            assert superseded.superseded
            proceed.set()
        handler.process_pending_reloads(force=True)
        assert handler.pending_count == 0
        assert database.get_guid_from_path(str(moved)) == guid
        assert database.get_meta_by_guid(guid).get_string("shader_id") == new_id
        assert Shader.is_loaded(new_id, "fragment")
        assert registry.get_asset_version(guid) == version + 1
    finally:
        proceed.set()
        handler.cleanup()


def test_text_history_import_failure_after_relocation_rolls_back_only_its_guid(text_host, monkeypatch):
    execute, database, core, history, folder = text_host
    path = folder / "Notes.txt"
    guid = _asset(database, path)
    moved = folder / "Moved.txt"
    reimport = AssetManager.reimport_asset
    failed = False

    def fail_first_reimport(candidate, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            _relocate(execute, path, moved)
            raise RuntimeError("injected import failure after relocation")
        return reimport(candidate, **kwargs)

    monkeypatch.setattr(AssetManager, "reimport_asset", fail_first_reimport)
    with pytest.raises(RuntimeError, match="injected import failure"):
        core.project_assets.set_text(str(path), "A edited\n")
    assert moved.read_bytes() == b"A original\n"
    assert path.read_bytes() == b"B collaborator\n"
    assert database.get_guid_from_path(str(moved)) == guid
    assert not history.action_journal.applied_entries()


def test_text_history_conditional_write_failure_never_runs_rollback(text_host, monkeypatch):
    from infernux.core import document_store

    execute, database, _, history, folder = text_host
    path = folder / "Notes.txt"
    guid = _asset(database, path)
    execute("infernux.asset.text.set", asset_guid=guid, content="A edited\n")
    command = history.action_journal.peek_undo().action
    write = document_store.write_document_text
    writes = []

    def external_change_before_commit(target, content, **kwargs):
        writes.append(target)
        assert len(writes) == 1, "failed conditional commit must not attempt rollback"
        path.write_bytes(b"Changed after snapshot\n")
        return write(target, content, **kwargs)

    monkeypatch.setattr(document_store, "write_document_text", external_change_before_commit)
    monkeypatch.setattr(
        AssetManager, "reimport_asset", lambda *_args, **_kwargs: pytest.fail("uncommitted content was imported")
    )
    with pytest.raises(RuntimeError, match="changed outside the editor"):
        command.undo()
    assert path.read_bytes() == b"Changed after snapshot\n"
    assert len(writes) == 1


def test_text_history_import_error_does_not_rollback_new_external_content(text_host, monkeypatch):
    _, database, core, history, folder = text_host
    path = folder / "Notes.txt"
    _asset(database, path)
    imports = []

    def change_then_fail(candidate, **kwargs):
        imports.append(candidate)
        path.write_bytes(b"External edit during import\n")
        raise RuntimeError("injected import failure")

    monkeypatch.setattr(AssetManager, "reimport_asset", change_then_fail)
    with pytest.raises(RuntimeError, match="could not be rolled back") as failure:
        core.project_assets.set_text(str(path), "A edited\n")
    group = failure.value.__cause__
    assert isinstance(group, ExceptionGroup)
    assert "injected import failure" in str(group.exceptions[0])
    assert "external content revision" in str(group.exceptions[1])
    assert path.read_bytes() == b"External edit during import\n"
    assert len(imports) == 1
    assert not history.action_journal.applied_entries()


def test_text_history_reimport_resolves_identity_after_source_commit(text_host, monkeypatch):
    from infernux.core import document_store

    execute, database, core, _, folder = text_host
    path = folder / "Notes.txt"
    guid = _asset(database, path)
    moved = folder / "Moved.txt"
    write = document_store.write_document_text
    reimport = AssetManager.reimport_asset
    imports = []

    def move_after_commit(target, content, **kwargs):
        result = write(target, content, **kwargs)
        _relocate(execute, path, moved)
        return result

    def record_import(target, **kwargs):
        imports.append(Path(target))
        return reimport(target, **kwargs)

    monkeypatch.setattr(document_store, "write_document_text", move_after_commit)
    monkeypatch.setattr(AssetManager, "reimport_asset", record_import)
    result = execute("infernux.asset.text.set", asset_guid=guid, content="A edited\n")
    assert result["asset"]["guid"] == guid
    assert Path(result["asset"]["path"]) == moved
    assert imports == [moved]
    assert database.get_guid_from_path(str(moved)) == guid
    assert moved.read_bytes() == b"A edited\n"
    assert path.read_bytes() == b"B collaborator\n"
