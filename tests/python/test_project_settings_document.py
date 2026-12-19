import copy
import json
from pathlib import Path

from infernux.engine.interaction import (
    DocumentKind,
    DocumentRegistry,
    ProjectSettingsDocumentController,
    ensure_project_settings_document,
)
from infernux.engine.interaction.project_settings import normalize_build_settings
from infernux.engine.undo import UndoManager
from infernux.physics import settings as physics_settings


def _tag_document():
    layers = [""] * 32
    layers[0] = "Default"
    layers[1] = "TransparentFX"
    layers[2] = "IgnoreRaycast"
    layers[4] = "Water"
    layers[5] = "UI"
    return {
        "custom_tags": [],
        "layers": layers,
        "layer_collision_masks": [0xFFFFFFFF] * 32,
    }


def test_build_settings_persist_target_owned_platform_options():
    settings = normalize_build_settings(
        {
            "build_target": "android-arm64",
            "render_output": {"width": 480, "height": 270, "filter": "nearest"},
            "platform_options": {"android-arm64": {"android_artifact": "aab"}},
        }
    )

    assert settings["build_target"] == "android-arm64"
    assert settings["render_output"] == {"width": 480, "height": 270, "filter": "nearest"}
    assert settings["platform_options"]["android-arm64"]["android_artifact"] == "aab"


def test_build_settings_reject_invalid_platform_target_and_option_shape():
    import pytest

    with pytest.raises(ValueError, match="lowercase"):
        normalize_build_settings({"build_target": "Android arm64"})
    with pytest.raises(ValueError, match="lowercase"):
        normalize_build_settings({"platform_options": {"Android arm64": {}}})
    with pytest.raises(TypeError, match="must be an object"):
        normalize_build_settings({"platform_options": {"android-arm64": []}})
    with pytest.raises(ValueError, match="dimensions must both"):
        normalize_build_settings({"render_output": {"width": 480, "height": 0, "filter": "nearest"}})


def test_build_branding_uses_asset_guid_identity():
    import pytest

    settings = normalize_build_settings(
        {
            "icon_guid": "icon-guid",
            "splash_items": [
                {
                    "type": "image",
                    "asset_guid": "splash-guid",
                    "splash_only": True,
                    "duration": 1.5,
                    "fade_in": 0.25,
                    "fade_out": 0.25,
                }
            ],
        }
    )

    assert settings["icon_guid"] == "icon-guid"
    assert settings["splash_items"][0]["asset_guid"] == "splash-guid"
    assert settings["splash_items"][0]["splash_only"] is True
    settings["splash_items"][0]["splash_only"] = "false"
    with pytest.raises(TypeError, match="splash_only"):
        normalize_build_settings(settings)


class _TagManager:
    @staticmethod
    def serialize_defaults():
        return json.dumps(_tag_document())

    def __init__(self):
        self.document = _tag_document()

    def serialize(self):
        return json.dumps(self.document)

    def deserialize(self, payload):
        value = json.loads(payload)
        if set(value) != {"custom_tags", "layers", "layer_collision_masks"}:
            return False
        self.document = copy.deepcopy(value)
        return True


class _PhysicsModule:
    def __init__(self):
        self.applied = []

    @staticmethod
    def normalize(value):
        return physics_settings.normalize(value)

    @staticmethod
    def load(_project_path):
        return copy.deepcopy(physics_settings.DEFAULT_PHYSICS_SETTINGS)

    def apply(self, value):
        self.applied.append(self.normalize(value))


class _WriteTicket:
    def __init__(self):
        self.is_complete = False
        self.status = "pending"
        self.committed_file_state = None
        self.error = ""

    def complete(self, status="succeeded"):
        self.status = status
        self.is_complete = True


class _Submitter:
    def __init__(self):
        self.calls = []

    def __call__(self, path, content, **options):
        assert options["expected_file_state"] is not None
        assert options["commit_chain_token"]
        ticket = _WriteTicket()
        self.calls.append((path, json.loads(content), ticket))
        return ticket

    def complete_all(self, status="succeeded"):
        for _, _, ticket in self.calls:
            if not ticket.is_complete:
                ticket.complete(status)


def _controller(tmp_path):
    settings_dir = tmp_path / "ProjectSettings"
    settings_dir.mkdir()
    tags = _TagManager()
    physics = _PhysicsModule()
    submitter = _Submitter()
    controller = ProjectSettingsDocumentController(
        str(tmp_path),
        tag_layer_manager=tags,
        physics_module=physics,
        submitter=submitter,
    )
    return controller, tags, physics, submitter


def test_project_settings_document_is_shared_by_all_settings_views(tmp_path):
    previous_registry = DocumentRegistry._instance
    registry = DocumentRegistry()
    tags = _TagManager()
    physics = _PhysicsModule()
    try:
        build = ensure_project_settings_document(
            str(tmp_path),
            view_id="build_settings",
            tag_layer_manager=tags,
            physics_module=physics,
        )
        layers = ensure_project_settings_document(
            str(tmp_path),
            view_id="tag_layer_settings",
            tag_layer_manager=tags,
            physics_module=physics,
        )
        matrix = ensure_project_settings_document(
            str(tmp_path),
            view_id="physics_settings",
            tag_layer_manager=tags,
            physics_module=physics,
        )

        assert build is layers is matrix
        document = registry.require(build.document_id)
        assert document.kind is DocumentKind.PROJECT_SETTINGS
        assert document.view_ids == {
            "build_settings",
            "tag_layer_settings",
            "physics_settings",
        }
    finally:
        DocumentRegistry._instance = previous_registry


def test_reopened_project_settings_keeps_the_host_document_bound(tmp_path):
    from infernux.engine.ui.closable_panel import ClosablePanel
    from infernux.engine.ui.tag_layer_settings import PhysicsLayerMatrixPanel, TagLayerSettingsPanel

    registry = DocumentRegistry.instance()
    tags = _TagManager()
    physics = _PhysicsModule()
    owner = ClosablePanel("Project Settings", "project_settings")
    pages = (PhysicsLayerMatrixPanel(), TagLayerSettingsPanel())
    for page in pages:
        page.set_panel_identity("project_settings", owner.window_id)
        page.set_project_path(str(tmp_path))
        page._mgr = tags

    def bind_host():
        controller = ensure_project_settings_document(
            str(tmp_path), view_id=owner.window_id, tag_layer_manager=tags, physics_module=physics,
        )
        owner.bind_document(controller.document_id)
        return controller

    initial = bind_host()
    for page in pages:
        page.on_enable()
        page.on_disable()
    owner.unbind_document()
    assert registry.get(initial.document_id) is None

    reopened = bind_host()
    assert reopened.document_id != initial.document_id
    for page in pages:
        page.on_enable()
        assert page.document_id == reopened.document_id
    assert registry.document_for_view(owner.window_id).controller is reopened


def test_project_settings_edit_undo_and_redo_restore_runtime_sections(tmp_path):
    previous_registry = DocumentRegistry._instance
    previous_manager = UndoManager._instance
    registry = DocumentRegistry()
    manager = UndoManager()
    controller, tags, physics, submitter = _controller(tmp_path)
    document = registry.create(
        DocumentKind.PROJECT_SETTINGS,
        "Project Settings",
        resource_path=controller.settings_path,
        controller=controller,
    )
    controller.document_id = document.document_id
    try:
        following = controller.capture_document()
        following["build"]["game_name"] = "Interaction Test"
        following["tag_layers"]["custom_tags"] = ["Damageable"]
        following["physics"]["gravity"] = [0.0, -4.0, 0.0]

        assert controller.apply_document(
            following,
            edit_key="project_settings.combined",
            description="Edit Project Settings",
        )
        assert controller.section("build")["game_name"] == "Interaction Test"
        assert tags.document["custom_tags"] == ["Damageable"]
        assert physics.applied[-1]["gravity"] == [0.0, -4.0, 0.0]
        assert document.is_dirty
        assert len(submitter.calls) == 3

        manager.undo()
        assert controller.section("build")["game_name"] == ""
        assert tags.document["custom_tags"] == []
        assert physics.applied[-1]["gravity"] == [0.0, -9.81, 0.0]

        manager.redo()
        assert controller.section("build")["game_name"] == "Interaction Test"
        assert tags.document["custom_tags"] == ["Damageable"]
    finally:
        DocumentRegistry._instance = previous_registry
        UndoManager._instance = previous_manager


def test_build_only_edit_does_not_reapply_unrelated_runtime_settings(tmp_path):
    previous_registry = DocumentRegistry._instance
    previous_manager = UndoManager._instance
    registry = DocumentRegistry()
    UndoManager()
    controller, tags, physics, _ = _controller(tmp_path)
    document = registry.create(
        DocumentKind.PROJECT_SETTINGS,
        "Project Settings",
        resource_path=controller.settings_path,
        controller=controller,
    )
    controller.document_id = document.document_id
    registry.attach_view(document.document_id, "build_settings")
    initial_tags = copy.deepcopy(tags.document)
    initial_physics_apply_count = len(physics.applied)
    try:
        build = controller.section("build")
        build["game_name"] = "No Runtime Churn"
        assert controller.apply_section(
            "build",
            build,
            edit_key="project_settings.build.game_name",
            description="Set Game Name",
            view_id="build_settings",
        )
        assert tags.document == initial_tags
        assert len(physics.applied) == initial_physics_apply_count
    finally:
        DocumentRegistry._instance = previous_registry
        UndoManager._instance = previous_manager


def test_project_settings_async_persistence_owns_saved_revision(tmp_path):
    previous_registry = DocumentRegistry._instance
    previous_manager = UndoManager._instance
    registry = DocumentRegistry()
    UndoManager()
    controller, _, _, submitter = _controller(tmp_path)
    document = registry.create(
        DocumentKind.PROJECT_SETTINGS,
        "Project Settings",
        resource_path=controller.settings_path,
        controller=controller,
    )
    controller.document_id = document.document_id
    try:
        following = controller.capture_document()
        following["build"]["platform_options"] = {"windows-x64": {"window_width": 1600}}
        assert controller.apply_document(
            following,
            edit_key="project_settings.build.window_width",
            description="Set Build Window Width",
        )
        assert document.is_dirty

        submitter.complete_all()
        assert registry.process_pending_saves() == 1
        assert not document.is_dirty
        assert {Path(path).name for path, _, _ in submitter.calls} == {
            "BuildSettings.json",
        }
    finally:
        DocumentRegistry._instance = previous_registry
        UndoManager._instance = previous_manager


def test_project_settings_derived_update_does_not_publish_a_second_user_action(tmp_path):
    previous_registry = DocumentRegistry._instance
    previous_manager = UndoManager._instance
    registry = DocumentRegistry()
    manager = UndoManager()
    controller, _, _, submitter = _controller(tmp_path)
    document = registry.create(
        DocumentKind.PROJECT_SETTINGS,
        "Project Settings",
        resource_path=controller.settings_path,
        controller=controller,
    )
    controller.document_id = document.document_id
    try:
        build = controller.section("build")
        build["scene_guids"] = ["scene-guid"]
        assert controller.apply_derived_section("build", build)
        assert controller.section("build")["scene_guids"] == ["scene-guid"]
        assert len(manager.action_journal.entries) == 0
        assert document.is_dirty
        assert len(submitter.calls) == 1
    finally:
        DocumentRegistry._instance = previous_registry
        UndoManager._instance = previous_manager
