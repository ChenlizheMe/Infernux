"""Project settings and package ownership survive source-less mounted Players."""
import json
import pytest


@pytest.fixture
def project_document(tmp_path, monkeypatch):
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack

    registry = VfsRegistry.instance()
    mounts = []

    def publish(relative, document, *, packed):
        root = tmp_path / ("packed" if packed else "loose")
        data = document if isinstance(document, bytes) else json.dumps(document).encode("utf-8")
        if packed:
            archive = tmp_path / f"content-{len(mounts)}.inxpkg"
            write_streaming_inxpack([(relative, data)], archive, force_store=True)
            mount_id = registry.mount_inxpack(str(root), archive, mount_id=f"project-settings-{len(mounts)}")
            mounts.append(mount_id)
            monkeypatch.setenv("_INFERNUX_PLAYER_VFS_PROJECT_ROOT", str(root))
        else:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return root

    yield publish
    for mount_id in reversed(mounts):
        registry.unmount(mount_id)


def test_player_physics_reads_fixed_step_and_solver_settings_from_archive(project_document):
    from infernux.physics import settings

    expected = dict(settings.DEFAULT_PHYSICS_SETTINGS, fixed_delta_time=1 / 60,
                    collision_steps=2, velocity_steps=12, position_steps=4)
    root = project_document("ProjectSettings/PhysicsSettings.json", expected, packed=True)
    actual = settings.load(str(root))
    assert actual == expected
    assert not root.exists()


@pytest.mark.parametrize("packed", [False, True])
def test_project_tag_layers_apply_custom_tags_and_collision_filters(project_document, monkeypatch, packed):
    from infernux.engine.engine import Engine
    from infernux.lib import TagLayerManager
    from infernux.physics import settings

    manager = TagLayerManager.instance()
    original = manager.serialize()
    document = json.loads(manager.serialize_defaults())
    document["custom_tags"] = ["PackedActor"]
    document["layers"][8] = "Actors"
    document["layers"][9] = "Scenery"
    document["layer_collision_masks"][8] &= ~(1 << 9)
    document["layer_collision_masks"][9] &= ~(1 << 8)
    root = project_document("ProjectSettings/TagLayerSettings.json", document, packed=packed)
    monkeypatch.setattr(settings, "apply", lambda value: None)
    try:
        Engine._apply_project_settings(str(root))
        assert manager.get_tag_index("PackedActor") >= 0
        assert manager.get_layer_by_name("Actors") == 8
        assert not manager.get_layers_collide(8, 9)
        if packed:
            assert not root.exists()
    finally:
        assert manager.deserialize(original)


@pytest.mark.parametrize("packed", [False, True])
def test_present_invalid_tag_layers_raise_instead_of_using_defaults(project_document, monkeypatch, packed):
    from infernux.engine.engine import Engine
    from infernux.physics import settings

    root = project_document("ProjectSettings/TagLayerSettings.json", b'{"custom_tags":[]}', packed=packed)
    monkeypatch.setattr(settings, "apply", lambda value: None)
    with pytest.raises(RuntimeError, match="Invalid tag/layer settings document"):
        Engine._apply_project_settings(str(root))


@pytest.mark.parametrize("packed", [False, True])
def test_namespaced_package_ownership_and_disabled_state_use_project_registry(project_document, packed):
    from infernux.engine import project_context as context

    root = project_document("ProjectSettings/InxPlugins.json", {
        "installed": [
            {"reference": "vendor/enabled", "enabled": True},
            {"reference": "vendor/disabled", "enabled": False},
        ],
    }, packed=packed)
    enabled = root / "Packages/vendor/enabled/runtime/Component.pyc"
    disabled = root / "Packages/vendor/disabled/runtime/Component.pyc"
    with context.using_project_root(str(root)):
        assert context.package_script_reference(str(enabled)) == "vendor/enabled"
        assert context.package_script_role(str(enabled)) == "runtime"
        assert context.is_project_component_script(str(enabled))
        assert not context.is_project_component_script(str(disabled))
    if packed:
        assert not root.exists()


def test_malformed_mounted_plugin_registry_is_not_treated_as_enabled(project_document):
    from infernux.engine import project_context as context

    root = project_document("ProjectSettings/InxPlugins.json", {"installed": {}}, packed=True)
    with context.using_project_root(str(root)):
        with pytest.raises(ValueError, match="no installed package list"):
            context._disabled_package_references(str(root))
