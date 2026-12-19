"""Only intentional, individually listed companion files ship beside a desktop game."""
import json

import pytest

from infernux.engine._build_library import BuildLibraryContentMixin
from infernux.engine._build_player_files import audit_desktop_files, desktop_files, stage_desktop_files


def _project(root, rows=None):
    for folder in ("ProjectSettings", "PlayerFiles", "Assets", "dev", "ArtSource"):
        (root / folder).mkdir()
        (root / folder / "note.md").write_text(folder)
    if rows is not None:
        (root / "ProjectSettings/PlayerFiles.json").write_text(json.dumps({"version": 1, "files": rows}))
    out = root / "Game"
    (out / "Game_Data").mkdir(parents=True)
    return out


def test_exclude_project_directories_by_default(tmp_path):
    out = _project(tmp_path)
    stage_desktop_files(out, desktop_files(tmp_path))
    assert [f.name for f in out.iterdir()] == ["Game_Data"]


def test_publish_and_audit_only_declared_public_files(tmp_path):
    out = _project(tmp_path, [
        {"source": "PlayerFiles/note.md", "path": "Mods/SDK/README.md"},
        {"source": "Assets/note.md", "path": "Mods/SDK/en.md"},
    ])
    selected = desktop_files(tmp_path)
    stage_desktop_files(out, selected)
    assert (out / "Mods/SDK/README.md").read_text() == "PlayerFiles"
    assert audit_desktop_files(out, selected) == {"Mods"}
    (out / "Mods/README").write_text("unlisted")
    with pytest.raises(RuntimeError, match="Unexpected"):
        audit_desktop_files(out, selected)


@pytest.mark.parametrize("source,path", [
    ("dev/note.md", "Mods/sample.md"), ("ArtSource/note.md", "Mods/sample.md"),
    ("Assets/../dev/note.md", "Mods/README"), ("PlayerFiles/note.md", "../leak.md"),
    ("PlayerFiles/note.md", "Game_Data/README"), ("PlayerFiles/note.md", "C:/test"),
    ("PlayerFiles/note.md", "Mods/test:readme"), ("PlayerFiles/note.md", "Mods/con.txt"),
    ("PlayerFiles/note.md", "game.exe"),
])
def test_disallow_unowned_paths_and_product_collisions(tmp_path, source, path):
    out = _project(tmp_path, [dict(source=source, path=path)])
    with pytest.raises(ValueError):
        stage_desktop_files(out, desktop_files(tmp_path))


def test_duplicate_names_case_insensitive(tmp_path):
    _project(tmp_path, [dict(source="Assets/note.md", path="Mods/"+s) for s in ("doc.md", "DOC.md")])
    with pytest.raises(ValueError, match="Duplicate"):
        desktop_files(tmp_path)


def test_splash_only_is_opt_in_and_runtime_dependencies_win(tmp_path):
    class Project(BuildLibraryContentMixin):
        project_path = str(tmp_path)

        def _build_scene_guids(self):
            return ()

    project = Project()
    entries = [
        {"guid": "scene", "normalized_path": "Assets/game.scene", "dependencies": []},
        {"guid": "intro", "normalized_path": "Assets/intro.mp4", "dependencies": []},
    ]
    project.splash_items = [{"asset_guid": "intro"}]
    assert set(project._collect_library_asset_entries(entries)) == {"scene", "intro"}
    project.splash_items[0]["splash_only"] = True
    assert set(project._collect_library_asset_entries(entries)) == {"scene"}
    entries[0]["dependencies"] = ["intro"]
    assert set(project._collect_library_asset_entries(entries)) == {"scene", "intro"}


def test_cooked_dependency_cannot_escape_through_asset_index(tmp_path):
    class Project(BuildLibraryContentMixin):
        project_path = str(tmp_path)

        def _build_scene_guids(self):
            return ()

    entries = [
        {"guid": "scene", "normalized_path": "Assets/game.scene", "dependencies": []},
        {"guid": "extra", "normalized_path": "dev/image.png", "artifact_path": "Library/cooked"},
    ]
    project = Project()
    assert set(project._collect_library_asset_entries(entries)) == {"scene"}
    entries[0]["dependencies"].append("extra")
    with pytest.raises(RuntimeError, match="outside runtime asset roots"):
        project._collect_library_asset_entries(entries)
