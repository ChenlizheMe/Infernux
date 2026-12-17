import json
import os
from pathlib import Path
from threading import Event, get_ident

import pytest

from infernux.core.assets import AssetManager
from infernux.debug import DebugConsole
from infernux.engine.import_coordinator import AssetFsEventKind
from infernux.engine.path_utils import path_key
from infernux.engine.resources_manager import ResourceChangeHandler, ResourcesManager
from infernux.engine.ui.project_file_ops import create_shader
from infernux.engine.undo import ProjectAssetCreateCommand
from infernux.lib import AssetRegistry, ConsolePanel, InxMaterial
from tests.gpu.shader_preparation_case import ShaderPreparationCase
from test_material_preview_retirement import pump_until
from infernux.engine.runtime_scene_transaction import SceneDocumentTransaction


@pytest.mark.parametrize("kind", ["frag", "shaderlib"])
def test_project_shader_create_undo_and_redo_while_preparing(engine, scene, tmp_path, monkeypatch, kind):
    from infernux._compiler import shader

    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    monkeypatch.setattr(ResourcesManager, "_instance", None)
    manager = ResourcesManager(database.project_root, engine)
    handler = manager._ensure_event_handler()
    assets = Path(database.assets_root)
    name = "Queued_" + tmp_path.name
    command = ProjectAssetCreateCommand(
        str(assets), lambda: create_shader(str(assets), name, kind, database),
        project_root=database.project_root, backup_root=str(tmp_path / "undo"), asset_database=database,
    )
    owner = get_ident()
    entered, proceed = Event(), Event()
    conversions = []
    diagnostics = []
    prepare = shader._prepare_source
    publish_diagnostic = AssetManager._publish_compile_diagnostic

    def observe(text, path, *args, **kwargs):
        if Path(path).name.casefold().startswith(name.casefold() + ".") and not kwargs["metadata_only"]:
            conversions.append(get_ident())
            entered.set()
            if get_ident() != owner and len(conversions) == 1:
                assert proceed.wait(10)
        return prepare(text, path, *args, **kwargs)

    def record_diagnostic(path, error="", **kwargs):
        if Path(path).name.casefold().startswith(name.casefold() + ".") and error:
            diagnostics.append(error)
        publish_diagnostic(path, error, **kwargs)

    def poll(_):
        handler.process_pending_reloads()
        return not handler.pending_count

    monkeypatch.setattr(shader, "_prepare_source", observe)
    monkeypatch.setattr(AssetManager, "_publish_compile_diagnostic", staticmethod(record_diagnostic))
    try:
        command.execute()
        path = command.created_path
        guid = database.get_guid_from_path(path)
        assert guid and entered.wait(5)
        assert len(conversions) == 1 and conversions[0] != owner
        first = handler._registered_shader_imports[guid][2]
        assert registry.get_asset_version(guid) == 0
        command.undo()
        assert not Path(path).exists() and database.get_path_from_guid(guid) == ""
        command.redo()
        assert database.get_guid_from_path(path) == guid
        assert first.superseded and handler._registered_shader_imports[guid][2] is not first
        proceed.set()
        pump_until(engine, poll)
        assert registry.get_asset_version(guid) == 1
        assert len(conversions) == 2 and owner not in conversions
        assert not any(entry.diagnostic_owner == "asset.compile" and entry.diagnostic_key == path_key(path)
                       for entry in DebugConsole.instance().get_entries())
        command.undo()
        handler._commit_deleted(path)  # Late file watcher notification after the catalog deletion.
        pump_until(engine, poll)
        assert not diagnostics
    finally:
        proceed.set()
        handler.cleanup()
        if command.created_path and Path(command.created_path).is_file():
            command.undo()
        command.dispose()


@pytest.mark.parametrize("suffix, rejected", [(".frag.py", False), (".frag.py", True), (".shaderlib.py", False)])
def test_first_watched_shader_import_prepares_off_thread(engine, scene, tmp_path, monkeypatch, suffix, rejected):
    from infernux._compiler import shader

    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    handler = ResourceChangeHandler(engine, project_path=database.project_root)
    path = Path(database.assets_root) / (tmp_path.name + suffix)
    shader_id = tmp_path.name
    if suffix == ".frag.py":
        source = ('import infernux.shader as shader\n'
                  'class Imported(shader.frag):\n'
                  f'    shader_id = {shader_id!r}\n'
                  '    def main(self, ctx: shader.mesh_input) -> shader.vec4:\n'
                  '        return shader.vec4(1.0, 0.0, 0.0, 1.0)\n')
    else:
        source = ('import infernux.shader as shader\n'
                  'def color() -> shader.vec4:\n'
                  '    return shader.vec4(1.0, 0.0, 0.0, 1.0)\n')

    entered, proceed = Event(), Event()
    owner = get_ident()
    conversions = []
    notifications = []
    handler.register_shader_cache_callback(lambda: notifications.append(database.query_generation))
    prepare = shader._prepare_source

    def observe(text, filename, *args, **kwargs):
        if Path(filename) == path and not kwargs["metadata_only"]:
            conversions.append(get_ident())
            entered.set()
            if get_ident() != owner:
                assert proceed.wait(10)
        return prepare(text, filename, *args, **kwargs)

    def dispatch(_):
        handler.process_pending_reloads()
        return not handler.pending_count

    def wait_for_preparation(frame):
        dispatch(frame)
        return bool(handler._watcher_shader_reloads)

    def diagnostic_present():
        return any(entry.diagnostic_owner == "asset.compile" and entry.diagnostic_key == path_key(path)
                   for entry in DebugConsole.instance().get_entries())

    monkeypatch.setattr(shader, "_prepare_source", observe)
    first_source = source.replace("return shader.vec4", "return undefined_func") if rejected else source
    try:
        path.write_text(first_source, encoding="utf-8")
        handler._coordinator.submit(AssetFsEventKind.CREATED, str(path), debounce_seconds=0)
        pump_until(engine, wait_for_preparation)
        guid = database.get_guid_from_path(str(path))
        catalog_generation = database.query_generation
        assert guid and entered.wait(5)
        assert len(conversions) == 1 and conversions[0] != owner
        assert registry.get_asset_version(guid) == 0 and not notifications

        proceed.set()
        pump_until(engine, dispatch)
        assert database.query_generation == catalog_generation
        assert diagnostic_present() == rejected
        if rejected:
            assert registry.get_asset_version(guid) == 0 and not notifications
            path.write_text(source, encoding="utf-8")
            handler._coordinator.submit(AssetFsEventKind.MODIFIED, str(path), debounce_seconds=0)
            pump_until(engine, dispatch)
            assert database.query_generation == catalog_generation + 1
            assert not diagnostic_present()

        assert database.get_guid_from_path(str(path)) == guid
        assert registry.get_asset_version(guid) == 1
        assert len(notifications) == 1
        assert len(conversions) == (2 if rejected else 1) and owner not in conversions
    finally:
        proceed.set()
        path.unlink(missing_ok=True)
        if database.get_guid_from_path(str(path)):
            assert database.delete_asset(str(path))


def test_watcher_keeps_published_shader_until_latest_edit_is_ready(engine, scene, tmp_path, monkeypatch):
    from infernux._compiler import shader

    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    case = ShaderPreparationCase(engine, Path(database.assets_root) / tmp_path.name, "new_ticket")
    handler = ResourceChangeHandler(engine, project_path=database.project_root)
    owner = get_ident()
    started, proceed = Event(), Event()
    preparing_threads = []

    def save(color):
        case.fragment.write_text(case.source.replace("1.0,0.0,0.0,1.0", color), encoding="utf-8")
        handler._coordinator.submit(AssetFsEventKind.MODIFIED, str(case.fragment), debounce_seconds=0)

    def poll_watcher():
        handler.process_pending_reloads()
        # The lightweight frame pump does not install the editor's catalog
        # callback. Finish that phase separately from shader publication.
        database._complete_pending_watcher_import()

    def check_preview(label, channel):
        def check(_):
            row = case._preview(label)
            if row is None:
                return False
            rgb = row["measured_rgb_sum"]
            assert rgb[channel] > max(rgb[index] for index in range(3) if index != channel) * 3, row
            return True
        pump_until(engine, check)

    try:
        pump_until(engine, lambda _: case.old.complete)
        assert engine.try_commit_linked_shader_programs(case.old)
        check_preview("watcher-initial", 0)
        version = registry.get_asset_version(case.shader_guid)

        prepare = shader._prepare_source

        def hold_old_draft(source, path, *args, **kwargs):
            if Path(path) == case.fragment and not kwargs["metadata_only"] and "0.0,1.0,0.0,1.0" in source:
                preparing_threads.append(get_ident())
                started.set()
                if get_ident() != owner:
                    assert proceed.wait(10)
            return prepare(source, path, *args, **kwargs)

        monkeypatch.setattr(shader, "_prepare_source", hold_old_draft)
        save("0.0,1.0,0.0,1.0")
        poll_watcher()
        (_, old_ticket, _), = handler._watcher_shader_reloads.values()
        assert started.wait(5)
        assert len(preparing_threads) == 1 and preparing_threads[0] != owner
        assert engine._try_commit_shader_author_reload(old_ticket) is None
        assert registry.get_asset_version(case.shader_guid) == version
        save("0.0,0.0,1.0,1.0")
        handler.process_pending_reloads()
        assert old_ticket.superseded
        assert registry.get_asset_version(case.shader_guid) == version
        proceed.set()

        # Startup can receive a second save before its first scene frame.
        manager = ResourcesManager(database.project_root, engine)
        manager._event_handler = handler
        manager._wait_for_startup_idle()
        assert registry.get_asset_version(case.shader_guid) == version + 1
        check_preview("watcher-latest", 2)
    finally:
        proceed.set()
        case.close()


def test_watcher_catalog_and_other_shader_proceed_while_one_shader_is_preparing(engine, scene, tmp_path, monkeypatch):
    from infernux._compiler import shader

    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    handler = ResourceChangeHandler(engine, project_path=database.project_root)
    assets = Path(database.assets_root)
    first, second = (assets / (tmp_path.name + suffix + ".frag.py") for suffix in ("_first", "_second"))
    text = assets / (tmp_path.name + ".txt")
    entered, proceed = Event(), Event()
    prepare = shader._prepare_source
    owner = get_ident()

    def hold_first(source, path, *args, **kwargs):
        if Path(path) == first and not kwargs["metadata_only"]:
            assert get_ident() != owner
            entered.set()
            assert proceed.wait(15)
        return prepare(source, path, *args, **kwargs)

    def submit_shader(path):
        path.write_text('import infernux.shader as shader\n'
                        'class Imported(shader.fullscreen):\n'
                        f'    shader_id = {path.name!r}\n'
                        '    def main(self) -> shader.vec4:\n'
                        '        return shader.vec4(1.0, 0.0, 0.0, 1.0)\n', encoding="utf-8")
        handler._coordinator.submit(AssetFsEventKind.CREATED, str(path), debounce_seconds=0)

    def tick():
        handler.process_pending_reloads()
        database._complete_pending_watcher_import()

    def independent_assets_ready(_):
        tick()
        second_guid = database.get_guid_from_path(str(second))
        return registry.get_asset_version(second_guid) and database.get_guid_from_path(str(text))

    monkeypatch.setattr(shader, "_prepare_source", hold_first)
    try:
        submit_shader(first)
        tick()
        assert entered.wait(5)
        first_guid = database.get_guid_from_path(str(first))
        assert first_guid and not registry.get_asset_version(first_guid)

        submit_shader(second)
        text.write_text("A separate catalog transaction", encoding="utf-8")
        handler._coordinator.submit(AssetFsEventKind.CREATED, str(text), debounce_seconds=0)
        pump_until(engine, independent_assets_ready)
        pending, = handler._watcher_shader_reloads
        assert path_key(pending.path) == path_key(first)
        assert not registry.get_asset_version(first_guid)
        second_guid = database.get_guid_from_path(str(second))
        assert registry.get_asset_version(second_guid) == 1

        proceed.set()
        def settled(_):
            tick()
            return not handler.pending_count

        pump_until(engine, settled)
        assert registry.get_asset_version(first_guid) == 1
        assert registry.get_asset_version(second_guid) == 1
    finally:
        proceed.set()
        handler.cleanup()
        for path in (first, second, text):
            path.unlink(missing_ok=True)
            if database.get_guid_from_path(str(path)):
                assert database.delete_asset(str(path))


@pytest.mark.parametrize("entry", ["save", "scene"])
def test_failed_background_draft_is_retired_when_its_dependency_is_repaired(engine, scene, tmp_path, monkeypatch, entry):
    from infernux._compiler import shader

    case = ShaderPreparationCase(engine, tmp_path / "draft-dependency", "include")
    registry = AssetRegistry.instance()
    failed, proceed = Event(), Event()
    ticket = None
    try:
        pump_until(engine, lambda _: case.old.complete)
        assert engine.try_commit_linked_shader_programs(case.old)
        version = registry.get_asset_version(case.shader_guid)
        case.library.write_text(case.library_source.replace("return shader.vec4", "return undefined_func"),
                                encoding="utf-8")
        prepare = shader._prepare_source
        owner = get_ident()

        def hold_failed_draft(source, path, *args, **kwargs):
            try:
                return prepare(source, path, *args, **kwargs)
            except Exception:
                if Path(path) == case.fragment and get_ident() != owner:
                    failed.set()
                    assert proceed.wait(10)
                raise

        monkeypatch.setattr(shader, "_prepare_source", hold_failed_draft)
        if entry == "scene":
            ticket = engine.begin_prepare_linked_shader_programs([case.material_guid])
        else:
            ticket = engine._begin_shader_author_reload(str(case.fragment))
        assert failed.wait(5)
        case.library.write_text(case.library_source, encoding="utf-8")
        proceed.set()
        if entry == "scene":
            pump_until(engine, lambda _: ticket.complete)
            assert not engine.try_commit_linked_shader_programs(ticket)
        else:
            assert engine._try_commit_shader_author_reload(ticket, wait=True) == ""
        assert ticket.superseded
        assert registry.get_asset_version(case.shader_guid) == version
    finally:
        proceed.set()
        if ticket is not None:
            ticket.cancel()
        case.close()


def test_scene_prepare_lowers_on_worker_and_reuses_published_pair(engine, scene, tmp_path, monkeypatch):
    from infernux._compiler import shader

    case = ShaderPreparationCase(engine, tmp_path / "scene-worker", "new_ticket")
    owner = get_ident()
    entered, proceed = Event(), Event()
    workers = []
    draft = current = None
    try:
        pump_until(engine, lambda _: case.old.complete)
        assert engine.try_commit_linked_shader_programs(case.old)
        sequence = "1.0,0.0,0.0,1.0"
        green = "0.0,1.0,0.0,1.0"
        case.fragment.write_text(case.source.replace(sequence, green), encoding="utf-8")
        prepare = shader._prepare_source

        def hold_draft(source, path, *args, **kwargs):
            if Path(path) == case.fragment and not kwargs["metadata_only"] and green in source:
                workers.append(get_ident())
                entered.set()
                if get_ident() != owner:
                    assert proceed.wait(10)
            return prepare(source, path, *args, **kwargs)

        monkeypatch.setattr(shader, "_prepare_source", hold_draft)
        draft = engine.begin_prepare_linked_shader_programs([case.material_guid])
        assert entered.wait(5)
        assert workers and workers[0] != owner
        assert not draft.complete and not engine.try_commit_linked_shader_programs(draft)

        case._change_source()
        current = engine.begin_prepare_linked_shader_programs([case.material_guid])
        assert draft.superseded and not draft.complete
        proceed.set()
        pump_until(engine, lambda _: current.complete and draft.complete)
        assert engine.try_commit_linked_shader_programs(current)
        assert not engine.try_commit_linked_shader_programs(draft)
        warm = engine.begin_prepare_linked_shader_programs([case.material_guid])
        assert warm.complete and not warm.produced_on_worker
        assert engine.try_commit_linked_shader_programs(warm)

        def check(_):
            row = case._preview("scene-worker")
            if row is None:
                return False
            red, _, blue = row["measured_rgb_sum"]
            assert blue > red * 3, row
            return True

        pump_until(engine, check)
    finally:
        proceed.set()
        for ticket in (draft, current):
            if ticket is not None:
                ticket.cancel()
        case.close()


@pytest.mark.parametrize("mode", ["new_ticket", "recreate", "old_error", "include"])
def test_old_shader_preparation_cannot_replace_current_pixels(engine, scene, tmp_path, monkeypatch, mode):
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", engine.get_asset_database())
    case = ShaderPreparationCase(engine, tmp_path / mode, mode)
    observations = []
    previous = engine.is_play_mode_rendering()
    engine.set_play_mode_rendering(True)
    try:

        def tick(_):
            result = case.tick()
            if result["done"]:
                observations.append(result)
            return result["done"]

        pump_until(engine, tick)
        assert len(observations) == 1
        console = ConsolePanel()
        assert console.get_error_count() == console.get_warning_count() == 0
    finally:
        engine.set_play_mode_rendering(previous)
        (tmp_path / "preparation.json").write_text(json.dumps(case.proof, indent=2), encoding="utf-8")
        case.close()


@pytest.mark.parametrize("old_in_flight", [False, True])
def test_scene_transaction_prepares_current_revision_after_old_ticket_is_superseded(
    engine, scene, tmp_path, monkeypatch, old_in_flight
):
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", engine.get_asset_database())
    case = ShaderPreparationCase(engine, tmp_path / "transaction", "new_ticket")
    owner = scene.create_game_object("PreparedMaterial")
    owner.add_component("MeshRenderer").material = case.material
    document = scene.serialize_document()
    document["objects"][0]["name"] = "PublishedMaterial"
    tickets = []

    class PendingTicket:
        complete = False

        def __getattr__(self, name):
            return getattr(case.old, name)

    old = PendingTicket() if old_in_flight else case.old

    class ObservedEngine:
        has_renderer = engine.has_renderer

        def begin_prepare_linked_shader_programs(self, guids):
            assert case.material_guid in guids
            ticket = old if not tickets else engine.begin_prepare_linked_shader_programs(guids)
            tickets.append(ticket)
            return ticket

        def try_commit_linked_shader_programs(self, ticket):
            if ticket is old:
                case._change_source()
                ticket = case.old
            return engine.try_commit_linked_shader_programs(ticket)

    transaction = SceneDocumentTransaction(
        scene, document=document, asset_database=engine.get_asset_database(), native_engine=ObservedEngine()
    )
    try:
        transaction.start()
        pump_until(engine, lambda _: transaction.poll())
        assert transaction.status == "completed", transaction.error
        assert len(tickets) == 2 and tickets[0].superseded and tickets[1].committed
        assert scene.find("PreparedMaterial") is None
        published = scene.find("PublishedMaterial")
        assert published.get_component("MeshRenderer").shared_material.guid == case.material_guid
    finally:
        transaction.cancel()
        case.close()


def test_same_source_concurrent_preparations_can_both_publish(engine, scene, tmp_path):
    case = ShaderPreparationCase(engine, tmp_path / "same-source", "unchanged")
    second = engine.begin_prepare_linked_shader_programs([case.material_guid])
    try:
        pump_until(engine, lambda _: case.old.complete and second.complete)
        assert engine.try_commit_linked_shader_programs(second)
        assert engine.try_commit_linked_shader_programs(case.old)
        assert not second.superseded and not case.old.superseded
        assert second.committed and case.old.committed
    finally:
        second.cancel()
        case.close()


@pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="The default worker pool needs two compiler workers")
def test_cold_shader_assets_share_tickets_and_prepare_concurrently(engine, tmp_path, monkeypatch):
    from infernux._compiler import shader

    database = engine.get_asset_database()
    registry = AssetRegistry.instance()
    owner = get_ident()
    paths = [tmp_path / (name + ".frag.py") for name in ("first", "second")]
    entered = {path: Event() for path in paths}
    release = Event()
    workers = set()
    guids, tickets = [], []
    prepare = shader._prepare_source

    def observe(source, path, *args, **kwargs):
        event = entered.get(Path(path))
        if event is not None and not kwargs["metadata_only"]:
            workers.add(get_ident())
            event.set()
            assert release.wait(10)
        return prepare(source, path, *args, **kwargs)

    try:
        for index, path in enumerate(paths):
            path.write_text(
                'import infernux.shader as shader\n'
                'class Cold(shader.frag):\n'
                f'    shader_id = {("cold_" + tmp_path.name + str(index))!r}\n'
                '    def main(self, ctx: shader.mesh_input) -> shader.vec4:\n'
                '        return shader.vec4(0.15, 0.35, 0.65, 1.0)\n', encoding="utf-8",
            )
            imported = database.import_asset(str(path))
            assert imported, imported.error
            guids.append(imported.guid)
        monkeypatch.setattr(shader, "_prepare_source", observe)
        tickets = [registry.begin_load_shader_by_guid(guid) for guid in guids]
        shared = registry.begin_load_shader_by_guid(guids[0])
        assert shared is tickets[0]

        def complete(_):
            if all(event.is_set() for event in entered.values()):
                assert len(workers) == 2 and owner not in workers
                release.set()
            return all(ticket.complete for ticket in tickets)

        pump_until(engine, complete)
        assert release.is_set()
        for ticket in tickets:
            assert ticket.produced_on_worker and registry.try_commit_asset_load(ticket)
        versions = [registry.get_asset_version(guid) for guid in guids]
        warm = [registry.begin_load_shader_by_guid(guid) for guid in guids]
        assert all(ticket.complete and ticket.committed for ticket in warm)
        assert [registry.get_asset_version(guid) for guid in guids] == versions
    finally:
        release.set()
        if tickets:
            pump_until(engine, lambda _: all(ticket.complete for ticket in tickets))
        for path, guid in reversed(list(zip(paths, guids))):
            path.unlink()
            assert database.delete_asset(str(path))


@pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="The default worker pool needs two compiler workers")
@pytest.mark.parametrize("cancel", [False, True])
def test_scene_shader_batch_prepares_independent_fragments_concurrently(engine, scene, tmp_path, monkeypatch, cancel):
    from infernux._compiler import shader

    cases = [ShaderPreparationCase(engine, tmp_path / name, "unchanged") for name in ("first", "second")]
    release = Event()
    entered = {case.fragment: Event() for case in cases}
    workers = set()
    vertex_lowers = []
    owner = get_ident()
    ticket = None
    try:
        pump_until(engine, lambda _: all(case.old.complete for case in cases))
        for case in cases:
            assert engine.try_commit_linked_shader_programs(case.old)
            case.fragment.write_text(case.source.replace("1.0,0.0,0.0,1.0", "0.1,0.8,0.2,1.0"), encoding="utf-8")
        vertex = cases[0].directory / "shared.vert.py"
        vertex_id = cases[0].name + "Vertex"
        vertex.write_text(
            'import infernux.shader as shader\n'
            'class Shared(shader.vert):\n'
            f'    shader_id = {vertex_id!r}\n'
            '    def deform(self, vertex: shader.VertexData, ctx: shader.VertexContext) -> shader.VertexData:\n'
            '        vertex.position_os.x += 0.125\n'
            '        return vertex\n', encoding="utf-8",
        )
        cases[0].assets.append(vertex)
        imported = engine.get_asset_database().import_asset(str(vertex))
        assert imported, imported.error
        for case in cases:
            case.material.vert_shader_reference = dict(guid=imported.guid, shader_id=vertex_id, path_hint="")
        prepare = shader._prepare_source

        def observe(source, path, *args, **kwargs):
            path = Path(path)
            if not kwargs["metadata_only"]:
                if path == vertex:
                    vertex_lowers.append(get_ident())
                first = entered.get(path)
                if first is not None and not first.is_set():
                    workers.add(get_ident())
                    first.set()
                    assert release.wait(10)
            return prepare(source, path, *args, **kwargs)

        monkeypatch.setattr(shader, "_prepare_source", observe)
        ticket = engine.begin_prepare_linked_shader_programs([case.material_guid for case in cases])
        assert all(event.wait(5) for event in entered.values())
        assert len(workers) == 2 and owner not in workers
        if cancel:
            ticket.cancel()
        release.set()
        pump_until(engine, lambda _: ticket.complete)
        if cancel:
            assert not engine.try_commit_linked_shader_programs(ticket)
            assert AssetRegistry.instance().get_asset_version(imported.guid) == 0
            return
        assert ticket.produced_on_worker and engine.try_commit_linked_shader_programs(ticket)
        assert len(vertex_lowers) == 1 and vertex_lowers[0] != owner
        warm = engine.begin_prepare_linked_shader_programs([case.material_guid for case in cases])
        assert warm.complete and engine.try_commit_linked_shader_programs(warm)
        assert len(vertex_lowers) == 1
    finally:
        release.set()
        if ticket is not None:
            ticket.cancel()
            pump_until(engine, lambda _: ticket.complete)
        for case in reversed(cases):
            case.close()


def test_material_refresh_uses_imported_domain_until_source_publication(engine, tmp_path):
    case = ShaderPreparationCase(engine, tmp_path / "imported-domain", "unchanged")
    try:
        pump_until(engine, lambda _: case.old.complete)
        assert engine.try_commit_linked_shader_programs(case.old)
        case.fragment.write_text("unfinished edit, not imported", encoding="utf-8")
        material = InxMaterial.create_default_unlit()
        material.frag_shader_reference = case.material.frag_shader_reference
        assert engine.refresh_material_pipeline(material)
    finally:
        case.close()


@pytest.mark.parametrize("with_host_shadow", [False, True], ids=["package_only", "package_over_loose"])
def test_shader_observations_validate_mounted_content_and_replacement(engine, tmp_path, with_host_shadow):
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack

    case = ShaderPreparationCase(engine, tmp_path / "packaged-author", "include")
    mounts = VfsRegistry.instance()
    mount = None
    try:
        pump_until(engine, lambda _: case.old.complete)
        assert engine.try_commit_linked_shader_programs(case.old)
        physical = engine.begin_prepare_linked_shader_programs([case.material_guid])
        pump_until(engine, lambda _: physical.complete)
        assert engine.try_commit_linked_shader_programs(physical)
        case.old = engine.begin_prepare_linked_shader_programs([case.material_guid])
        pump_until(engine, lambda _: case.old.complete)
        source_files = {path: path.read_bytes() for path in (case.fragment, case.library)}
        archive = tmp_path / "Content.inxpkg"
        write_streaming_inxpack([(path.name, data) for path, data in source_files.items()], archive,
                               page_align=True, force_store=True)
        mount = mounts.mount_inxpack(str(case.directory), archive)
        if not with_host_shadow:
            for path in source_files:
                path.unlink()
        # The catalog and source receipt are unchanged, while only the package
        # can supply the bytes. A physical stat must not supersede this ticket.
        assert engine.try_commit_linked_shader_programs(case.old)
        warm = engine.begin_prepare_linked_shader_programs([case.material_guid])
        pump_until(engine, lambda _: warm.complete)
        assert engine.try_commit_linked_shader_programs(warm)
        previous = engine.begin_prepare_linked_shader_programs([case.material_guid])
        pump_until(engine, lambda _: previous.complete)

        replacement = tmp_path / "Replacement.inxpkg"
        source_files[case.library] = source_files[case.library].replace(b"1.0,0.0,0.0", b"0.0,0.0,1.0")
        source_files[case.fragment] = source_files[case.fragment].replace(b"class Prepared", b"class Replaced")
        write_streaming_inxpack([(path.name, data) for path, data in source_files.items()], replacement,
                               page_align=True, force_store=True)
        mounts.unmount(mount)
        mount = mounts.mount_inxpack(str(case.directory), replacement)
        # The optional original loose source retains its cached file stamp.
        # Both text preparation and validation must prefer the replaced package.
        assert not engine.try_commit_linked_shader_programs(previous) and previous.superseded
        current = engine.begin_prepare_linked_shader_programs([case.material_guid])
        pump_until(engine, lambda _: current.complete)
        assert engine.try_commit_linked_shader_programs(current)
        removed = engine.begin_prepare_linked_shader_programs([case.material_guid])
        pump_until(engine, lambda _: removed.complete)
        mounts.unmount(mount)
        mount = None
        case.library.unlink(missing_ok=True)
        case.fragment.unlink(missing_ok=True)
        assert not engine.try_commit_linked_shader_programs(removed) and removed.superseded
    finally:
        if mount is not None:
            mounts.unmount(mount)
        case.fragment.write_text(case.source, encoding="utf-8")
        case.library.write_text(case.library_source, encoding="utf-8")
        case.close()


@pytest.mark.parametrize("source_kind, diagnostic", [("empty_package", "Import infernux.shader once"),
                                                    ("directory", "source is unavailable")])
def test_invalid_shader_source_reports_failure_without_superseding(engine, tmp_path, source_kind, diagnostic):
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack

    case = ShaderPreparationCase(engine, tmp_path / "invalid-author", "unchanged")
    mounts = VfsRegistry.instance()
    mount = None
    try:
        pump_until(engine, lambda _: case.old.complete)
        case.fragment.unlink()
        if source_kind == "empty_package":
            archive = tmp_path / "Empty.inxpkg"
            write_streaming_inxpack([(case.fragment.name, b"")], archive, page_align=True, force_store=True)
            mount = mounts.mount_inxpack(str(case.directory), archive)
        else:
            case.fragment.mkdir()
        ticket = engine.begin_prepare_linked_shader_programs([case.material_guid])
        pump_until(engine, lambda _: ticket.complete)
        with pytest.raises((RuntimeError, ValueError), match=diagnostic):
            engine.try_commit_linked_shader_programs(ticket)
        assert not ticket.superseded
    finally:
        if mount is not None:
            mounts.unmount(mount)
        if case.fragment.is_dir():
            case.fragment.rmdir()
        case.fragment.write_text(case.source, encoding="utf-8")
        case.close()
