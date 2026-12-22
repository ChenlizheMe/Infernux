"""Inspector selection projection stays bounded without creating a renderer."""
import os
from types import SimpleNamespace as S

import pytest

from infernux.core.assets import AssetManager
from infernux.engine.bootstrap_inspector._wire import _wire_asset_preview
from infernux.engine.interaction import SelectionService, SelectionTarget
from infernux.engine.ui import asset_details_renderer as ui


def test_only_model_inspector_resolves_selection_and_catalog_changes_refresh_paths(monkeypatch):
    monkeypatch.setattr(SelectionService, "_instance", None)
    selection = SelectionService()
    selection.replace((SelectionTarget.asset("a"), SelectionTarget.asset("b")), owner_id="project")
    paths = {"a": "A.glb", "b": "B.glb"}
    queries, draws = [], []

    def lookup(guid):
        queries.append(guid)
        return paths[guid]

    database = S(query_generation=1, get_path_from_guid=lookup)
    monkeypatch.setattr(AssetManager, "require_asset_database", lambda: database)
    monkeypatch.setattr(ui, "render_asset_inspector",
                        lambda *args, selected_paths: draws.append(selected_paths))
    panel = S()
    _wire_asset_preview(S(ip=panel, _t=lambda value: value))
    for category in ("scene", "material", "texture", "prefab"):
        panel.render_asset_inspector(None, "Selected.asset", category)
    assert queries == [] and draws == [()] * 4

    panel.render_asset_inspector(None, "A.glb", "mesh")
    panel.render_asset_inspector(None, "A.glb", "mesh")
    assert queries == ["a", "b"] and draws[-1] == ("A.glb", "B.glb")
    paths["b"] = "Moved.glb"
    database.query_generation += 1
    panel.render_asset_inspector(None, "A.glb", "mesh")
    assert queries == ["a", "b", "a", "b"]
    assert draws[-1] == ("A.glb", "Moved.glb")
    selection.replace((SelectionTarget.asset("b"),), owner_id="project")
    panel.render_asset_inspector(None, "Moved.glb", "mesh")
    assert queries[-1] == "b" and len(queries) == 5
    assert draws[-1] == ("Moved.glb",)


def test_model_batch_uses_linear_file_identity_and_preserves_drafts(monkeypatch, tmp_path):
    paths = []
    for index in range(64):
        path = tmp_path / f"{index}.glb"
        path.write_bytes(b"model")
        paths.append(str(path))
    alias = tmp_path / "primary-link.glb"
    alias.hardlink_to(paths[0])
    loaded, observations, document_controllers = [], [], {}

    class State:
        def __init__(self, path=""):
            self.file_path, self.exec_layer, self.import_controller = path, None, None

        def load(self, path, *_):
            self.file_path = path
            loaded.append(path)
            return os.path.exists(path)

    def bind(state, *_args, **_kwargs):
        controller = document_controllers.setdefault(state.file_path, S(state=None))
        state.import_controller = controller
        controller.state = state

    def observe(path):
        observations.append(path)
        return os.stat(path)

    monkeypatch.setattr(ui, "_State", State)
    monkeypatch.setattr(ui, "_bind_import_settings_document", bind)
    monkeypatch.setattr(ui, "_batch_import_states", {})
    monkeypatch.setattr(ui, "os", S(stat=observe, path=os.path))
    monkeypatch.setattr(ui, "same_path", lambda *_: pytest.fail("pairwise filesystem comparison"))
    primary = State(paths[0])
    bind(primary)
    category = S(access_mode=ui.AssetAccessMode.READ_ONLY_RESOURCE, autosave_debounce=.35)
    selected = (*paths, str(alias), paths[1], str(tmp_path / "Other.mat"), paths[1] + "::submesh:node")
    batch = ui._configure_mesh_import_batch(primary, selected, category)
    assert len(batch.states) == 64 and batch.states[0] is primary
    assert [state.file_path for state in batch.states] == paths
    assert len(observations) == 66 and len(loaded) == 63
    controllers = batch.controllers
    observations.clear()
    batch = ui._configure_mesh_import_batch(primary, selected, category)
    assert batch.controllers == controllers and len(observations) == 66
    # A replacement at the same path owns a new file identity and draft view.
    from infernux.engine.path_utils import same_path
    monkeypatch.setattr(ui, "same_path", same_path)
    previous = batch.states[2]
    replacement = tmp_path / "Replacement.glb"
    replacement.write_bytes(b"replacement")
    replacement.replace(paths[2])
    batch = ui._configure_mesh_import_batch(primary, selected, category)
    assert batch.states[2] is not previous
    assert batch.controllers[2] is previous.import_controller
    assert batch.controllers[2].state is batch.states[2]
    assert batch.controllers[1] is controllers[1]
    # Returning to one model drops the other view bindings, retaining drafts.
    assert ui._configure_mesh_import_batch(primary, (paths[0], str(alias)), category) is None
    assert all(controller.state is None for controller in controllers[1:])
    assert primary.import_controller.state is primary
