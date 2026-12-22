from __future__ import annotations

import os
import shutil
import tempfile

import pytest

from infernux.engine.asset_creation import AssetCreationResult
from infernux.engine.interaction import (
    ActionOrigin,
    ClipboardService,
    EditorActionJournal,
    ProjectAssetCommandService,
    ProjectAssetInteractionService,
    SelectionService,
)
from infernux.engine.undo import UndoManager


@pytest.fixture()
def project_asset_commands(tmp_path, monkeypatch):
    from infernux.core.assets import AssetManager
    from infernux.engine.ui import project_file_ops

    assets = tmp_path / "Assets"
    assets.mkdir()

    def delete_item(path, _database, *, write_scope=None):
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
        meta = str(path) + ".meta"
        if os.path.exists(meta):
            os.remove(meta)
        return True

    def move_batch(moves, _database, **_kwargs):
        results = []
        for source, destination in moves:
            os.replace(source, destination)
            source_meta = source + ".meta"
            if os.path.exists(source_meta):
                os.replace(source_meta, destination + ".meta")
            results.append(destination)
        return tuple(results)

    def rename(source, new_name, _database, **_kwargs):
        destination = os.path.join(os.path.dirname(source), new_name)
        return move_batch(((source, destination),), None)[0]

    def copy(source, destination, _database, *, write_scope=None):
        if os.path.isdir(source):
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)
        return destination

    monkeypatch.setattr(project_file_ops, "delete_item", delete_item)
    monkeypatch.setattr(project_file_ops, "move_paths_batch", move_batch)
    monkeypatch.setattr(project_file_ops, "do_rename", rename)
    monkeypatch.setattr(project_file_ops, "copy_path_as_new_asset", copy)
    monkeypatch.setattr(
        AssetManager,
        "import_asset",
        staticmethod(lambda _path, database=None, *, write_scope=None: True),
    )
    monkeypatch.setattr(
        AssetManager,
        "reimport_asset",
        staticmethod(lambda _path, database=None, *, write_scope=None: True),
    )

    class _Database:
        project_root = str(tmp_path)

        @staticmethod
        def get_deletion_write_paths(paths):
            return [target for path in paths for target in (path, path + ".meta")]

        @staticmethod
        def get_guid_from_path(path):
            return "registered-guid" if os.path.isfile(path) else ""

        @staticmethod
        def get_path_from_guid(guid):
            assert guid == "registered-guid"
            return str(next(path for path in assets.rglob("*") if path.is_file() and path.suffix != ".meta"))

        @staticmethod
        def get_resource_type(path):
            return os.path.splitext(path)[1]

    journal = EditorActionJournal()
    manager = UndoManager(journal)
    service = ProjectAssetCommandService(SelectionService())
    service.configure(str(tmp_path), _Database())
    try:
        yield service, manager, journal, assets
    finally:
        service.shutdown()


def test_project_asset_service_records_automation_rename_once(project_asset_commands):
    service, manager, journal, assets = project_asset_commands
    source = assets / "Before.txt"
    source.write_text("content", encoding="utf-8")

    destination = service.rename(
        str(source),
        "After.txt",
        origin=ActionOrigin.AUTOMATION,
    )

    assert destination == str((assets / "After.txt").resolve())
    assert not source.exists()
    assert (assets / "After.txt").read_text(encoding="utf-8") == "content"
    entries = journal.applied_entries()
    assert len(entries) == 1
    assert entries[0].origin is ActionOrigin.AUTOMATION

    manager.undo()
    assert source.read_text(encoding="utf-8") == "content"
    assert not (assets / "After.txt").exists()


def test_project_asset_service_reads_and_replaces_registered_text_with_undo(
    project_asset_commands,
):
    service, manager, journal, assets = project_asset_commands
    source = assets / "Authored.py"
    source.write_text("value = 1\n", encoding="utf-8", newline="\n")

    assert service.read_text(str(source)) == "value = 1\n"
    assert service.set_text(
        str(source),
        "value = 2\n",
        origin=ActionOrigin.AUTOMATION,
    ) == str(source.resolve())
    assert source.read_text(encoding="utf-8") == "value = 2\n"
    assert len(journal.applied_entries()) == 1
    assert journal.applied_entries()[0].origin is ActionOrigin.AUTOMATION

    manager.undo()
    assert source.read_text(encoding="utf-8") == "value = 1\n"

    manager.redo()
    assert source.read_text(encoding="utf-8") == "value = 2\n"


def test_project_asset_interactions_own_clipboard_transfer_and_delete(
    project_asset_commands,
):
    service, _manager, journal, assets = project_asset_commands
    clipboard = ClipboardService()
    interactions = ProjectAssetInteractionService(service, clipboard)
    opened = []
    revealed = []
    interactions.configure(
        unique_name=lambda _directory, base, _extension: base,
        create=lambda _kind, _directory, _name, _variant: (False, "unused"),
        open_asset=lambda kind, path: opened.append((kind, path)) or True,
        reveal=lambda path: revealed.append(path) or True,
        read_external_clipboard=lambda: (),
        request_delete=lambda paths, callback: callback(list(paths)),
    )

    source = assets / "Source.txt"
    source.write_text("source", encoding="utf-8")
    target = assets / "Target"
    target.mkdir()

    assert interactions.copy((str(source),), cut=False)
    pasted = interactions.paste(str(target))
    assert pasted == (str((target / "Source.txt").resolve()),)
    assert (target / "Source.txt").read_text(encoding="utf-8") == "source"

    assert interactions.request_delete(pasted)
    assert not (target / "Source.txt").exists()
    assert len(journal.applied_entries()) == 2

    interactions.shutdown()


def test_project_asset_service_overwrite_move_is_one_atomic_action(project_asset_commands):
    service, manager, journal, assets = project_asset_commands
    source = assets / "Source.txt"
    destination = assets / "Destination.txt"
    source.write_text("new", encoding="utf-8")
    destination.write_text("old", encoding="utf-8")

    result = service.move(
        str(source),
        str(destination),
        overwrite=True,
        origin=ActionOrigin.AUTOMATION,
    )

    assert result == str(destination.resolve())
    assert destination.read_text(encoding="utf-8") == "new"
    assert not source.exists()
    assert len(journal.applied_entries()) == 1

    manager.undo()
    assert source.read_text(encoding="utf-8") == "new"
    assert destination.read_text(encoding="utf-8") == "old"

    manager.redo()
    assert destination.read_text(encoding="utf-8") == "new"
    assert not source.exists()


def test_project_asset_service_create_and_delete_share_global_history(project_asset_commands):
    service, manager, journal, assets = project_asset_commands
    created = assets / "Created.txt"

    def creator():
        created.write_text("created", encoding="utf-8")
        return AssetCreationResult(True, "", str(created))

    assert service.create(
        str(assets),
        creator,
        origin=ActionOrigin.AUTOMATION,
    ) == AssetCreationResult(True, "", str(created))
    assert created.exists()

    service.delete((str(created),), origin=ActionOrigin.AUTOMATION)
    assert not created.exists()
    assert len(journal.applied_entries()) == 2

    manager.undo()
    assert created.read_text(encoding="utf-8") == "created"
    manager.undo()
    assert not created.exists()


def test_external_drop_is_one_atomic_import_without_sidecar_identity(
    project_asset_commands,
):
    service, manager, journal, assets = project_asset_commands
    (assets / "Smoke.png").write_bytes(b"existing")

    with tempfile.TemporaryDirectory() as external_root:
        external = os.path.realpath(external_root)
        smoke = os.path.join(external, "Smoke.png")
        config = os.path.join(external, "Config.json")
        sidecar = smoke + ".meta"
        with open(smoke, "wb") as stream:
            stream.write(b"imported")
        with open(config, "w", encoding="utf-8") as stream:
            stream.write('{"quality":"high"}')
        with open(sidecar, "w", encoding="utf-8") as stream:
            stream.write('{"guid":"foreign"}')

        imported = service.import_external(
            (smoke, sidecar, config),
            str(assets),
        )

        expected_smoke = str((assets / "Smoke1.png").resolve())
        expected_config = str((assets / "Config.json").resolve())
        assert imported == (expected_smoke, expected_config)
        assert (assets / "Smoke1.png").read_bytes() == b"imported"
        assert (assets / "Config.json").read_text(encoding="utf-8") == ('{"quality":"high"}')
        assert not (assets / "Smoke.png.meta").exists()
        assert not (assets / "Smoke1.png.meta").exists()
        assert len(journal.applied_entries()) == 1
        assert journal.applied_entries()[0].action.description == "Import External Assets"

        manager.undo()
        assert not (assets / "Smoke1.png").exists()
        assert not (assets / "Config.json").exists()
        assert (assets / "Smoke.png").read_bytes() == b"existing"

        manager.redo()
        assert (assets / "Smoke1.png").read_bytes() == b"imported"
        assert (assets / "Config.json").read_text(encoding="utf-8") == ('{"quality":"high"}')
        assert not (assets / "Smoke1.png.meta").exists()


def test_external_import_validation_uses_the_same_project_boundary(
    project_asset_commands,
    tmp_path,
):
    service, _manager, _journal, assets = project_asset_commands
    external = tmp_path.parent / "ExternalAsset.png"
    external.write_bytes(b"asset")
    sidecar = tmp_path.parent / "ExternalAsset.png.meta"
    sidecar.write_text("{}", encoding="utf-8")

    assert service.can_import_external((str(external),), str(assets))
    assert not service.can_import_external((str(sidecar),), str(assets))
    assert not service.can_import_external(
        (str(external),),
        str(tmp_path / "MissingDirectory"),
    )
    assert not service.can_import_external(
        (str(external),),
        str(tmp_path.parent),
    )


@pytest.mark.parametrize("suffix", [".frag.py", ".vert.py", ".compute.py", ".shaderlib.py", ".shadingmodel.py", ".particle.py"])
def test_project_paste_preserves_static_program_kind(tmp_path, suffix):
    from infernux._source_kinds import is_host_python_source, is_static_program_source
    from infernux.engine.ui.project_file_ops import plan_asset_paste

    source = tmp_path / ("Program" + suffix)
    source.write_text("pass\n", encoding="utf-8")
    (tmp_path / ("Program1" + suffix)).write_text("occupied", encoding="utf-8")
    planned = plan_asset_paste((str(source),), str(tmp_path), cut=False)
    assert planned == [(str(source.resolve()), str((tmp_path / ("Program2" + suffix)).resolve()))]
    assert is_static_program_source(planned[0][1])
    assert not is_host_python_source(planned[0][1])


def test_project_particle_script_rename_preserves_its_program_suffix(tmp_path):
    from infernux.engine.ui.project_file_ops import rename_destination

    source = tmp_path / "Particles.particle.py"
    source.write_text("pass\n", encoding="utf-8")
    assert rename_destination(str(source), "Renamed") == str(tmp_path / "Renamed.particle.py")


@pytest.mark.parametrize("reserved", ["source", "destination"])
def test_project_copy_respects_native_path_ownership(tmp_path, reserved):
    from infernux.engine.ui.project_file_ops import asset_mutation_scope, copy_path_as_new_asset
    from infernux.lib import PathWriteBusy

    source = tmp_path / "Source.txt"
    destination = tmp_path / "Copied.txt"
    source.write_text("source", encoding="utf-8")
    target = source if reserved == "source" else destination
    with asset_mutation_scope((str(target),)):
        with pytest.raises(PathWriteBusy):
            copy_path_as_new_asset(str(source), str(destination))
    assert not destination.exists()
    assert source.read_text(encoding="utf-8") == "source"


def test_rejected_default_copy_does_not_claim_an_external_destination(tmp_path, monkeypatch):
    from infernux.engine.ui import project_file_ops
    from infernux.engine.undo import ProjectAssetCopyCommand

    source = tmp_path / "Source.txt"
    destination = tmp_path / "Copied.txt"
    source.write_text("source", encoding="utf-8")

    def concurrent_destination(_source, _destination, _database):
        destination.write_text("collaborator", encoding="utf-8")
        return None  # Copy rejected the now-occupied path without creating it.

    monkeypatch.setattr(project_file_ops, "copy_path_as_new_asset", concurrent_destination)
    command = ProjectAssetCopyCommand(str(source), str(destination), project_root=str(tmp_path))
    with pytest.raises(RuntimeError, match="asset copy failed"):
        command.execute()
    assert destination.read_text(encoding="utf-8") == "collaborator"
    command.dispose()
