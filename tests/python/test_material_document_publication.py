"""Authored material publication preserves live identity and refreshes bindings."""

import copy
import json

import pytest

from infernux.core import RenderTexture
from infernux.lib import AssetRegistry, InxMaterial
from test_render_texture_asset import imported_target as imported_target
from test_shader_guid_rename import rename_assets as rename_assets


@pytest.mark.parametrize("width", [1.0])
def test_line_width_edit_is_published_after_full_state_authorship(width):
    material = InxMaterial("AuthoredLines", "Unlit")
    state = material.get_render_state()
    state.line_width = 1.25
    material.set_render_state(state)
    before = material.get_version()
    state.line_width = width
    material.set_render_state(state)
    assert material.get_render_state().line_width == width
    assert material.serialize_document()["renderState"]["lineWidth"] == width
    assert material.get_version() == before + 1
    material.set_render_state(state)
    assert material.get_version() == before + 1


@pytest.mark.parametrize(
    "api,override,edit",
    [
        ("document", False, "replace"),
        ("document", True, "clear"),
        ("document", True, "remove"),
        ("document", True, "float"),
        ("document", True, "invalid"),
        ("registry", True, "replace"),
        ("registry", True, "invalid"),
        ("string", True, "invalid"),
    ],
)
def test_document_reconciles_texture_publication(engine, imported_target, tmp_path, api, override, edit):
    _, guid, target_document, database = imported_target
    registry = AssetRegistry.instance()
    second = tmp_path / "Second.rendertexture"
    target_document = copy.deepcopy(target_document)
    target_document["size"] = {"width": 17, "height": 11}
    second.write_text(json.dumps(target_document), encoding="utf-8")
    imported = database.import_asset(str(second))
    assert imported, imported.error
    material_path = tmp_path / "Publication.mat"
    material_guid = None
    try:
        material = InxMaterial.create_default_lit()
        material.set_texture_guid("albedo_map", guid)
        if api == "registry":
            material_path.write_text(material.serialize(), encoding="utf-8")
            result = database.import_asset(str(material_path))
            assert result, result.error
            material_guid = result.guid
            material = registry.load_material_by_guid(material_guid)
        transient = RenderTexture(7, 5) if override else None
        if transient:
            material._set_render_texture("albedo_map", transient._native)
        engine._prepare_material_texture_assets(material)
        binding = material._get_render_texture("albedo_map")
        assert binding is not None
        assert not material._texture_assets_pending
        before = material.serialize_document()
        version = material.get_version()
        document = copy.deepcopy(before)
        if edit == "replace":
            document["properties"]["albedo_map"]["guid"] = imported.guid
        elif edit == "clear":
            document["properties"]["albedo_map"]["guid"] = ""
        elif edit == "remove":
            del document["properties"]["albedo_map"]
            document["_shader_property_order"].remove("albedo_map")
        elif edit == "float":
            document["properties"]["albedo_map"] = {"type": 0, "value": 0.375}
        else:
            document["properties"]["albedo_map"]["guid"] = imported.guid
            document["renderState"]["lineWidth"] = 0
        if api == "registry":
            material_path.write_text(json.dumps(document), encoding="utf-8")
            accepted = registry.reload_asset(material_guid)
            if edit == "invalid":
                assert "lineWidth must be positive" in database.get_import_error(material_guid)
                assert registry.load_material_by_guid(material_guid) is None
            else:
                assert registry.load_material_by_guid(material_guid) is material
        else:
            accepted = (
                material.deserialize_document(document)
                if api == "document"
                else material.deserialize(json.dumps(document))
            )
        assert accepted == (edit != "invalid")
        if edit == "invalid":
            assert material.serialize_document() == before
            assert material.get_version() == version
            assert not material._texture_assets_pending
            assert material._get_render_texture("albedo_map") is binding
            return
        assert material._texture_assets_pending
        keep_override = override and edit in ("replace", "clear")
        assert material._get_render_texture("albedo_map") is (binding if keep_override else None)
        engine._prepare_material_texture_assets(material)
        expected = (
            binding
            if keep_override
            else RenderTexture.load_by_guid(imported.guid)._native
            if edit == "replace"
            else None
        )
        assert material._get_render_texture("albedo_map") is expected
        assert not material._texture_assets_pending
        published = material.get_version()
        engine._prepare_material_texture_assets(material)
        assert material.get_version() == published
    finally:
        if material_guid:
            registry.invalidate_asset(material_guid)
            assert database.delete_asset(str(material_path))
        registry.invalidate_asset(imported.guid)
        assert database.delete_asset(str(second))


@pytest.mark.parametrize(
    "edit,stage", [("wrong_stage", "fragment"), ("stale_label", "vertex"), ("missing_guid", "fragment")]
)
def test_registry_shader_resolution_precedes_publication(rename_assets, stage, edit):
    assets = rename_assets
    registry = AssetRegistry.instance()
    guid = assets["material_guid"]
    material = registry.load_material_by_guid(guid)
    before = material.serialize_document()
    version = material.get_version()
    document = copy.deepcopy(before)
    document["properties"]["metallic"] = {"type": 0, "value": 0.75}
    reference = document["shaders"][stage]
    if edit == "wrong_stage":
        reference["guid"] = assets["fragment" if stage == "vertex" else "vertex"][1]
    elif edit == "stale_label":
        reference["shader_id"] = "Old cached display label"
    elif edit == "missing_guid":
        reference["guid"] = "deadbeef" * 4
    assets["material_path"].write_text(json.dumps(document), encoding="utf-8")
    accepted = registry.reload_asset(guid)
    assert accepted == (edit == "stale_label")
    if edit == "wrong_stage":
        assert "required fragment stage" in assets["database"].get_import_error(guid)
    if edit == "missing_guid":
        assert reference["guid"] in assets["database"].get_import_error(guid)
    if not accepted:
        assert material.serialize_document() == before
        assert material.get_version() == version
        assert not registry.is_loaded(guid)
        assert registry.load_material_by_guid(guid) is None
        assets["material_path"].write_text(json.dumps(before), encoding="utf-8")
        assert assets["database"].reimport_asset(str(assets["material_path"]))
        repaired = registry.load_material_by_guid(guid)
        assert repaired is not None and repaired.serialize_document() == before
        return
    assert material.get_float("metallic") == 0.75
    assert material.serialize_document()["shaders"][stage] == before["shaders"][stage]
    assert material.guid == guid
    assert registry.load_material_by_guid(guid) is material


@pytest.mark.parametrize("edit,stage", [("wrong_stage", "fragment"), ("stale_label", "vertex")])
def test_first_load_validates_resolved_shader_identity(rename_assets, stage, edit):
    assets = rename_assets
    registry = AssetRegistry.instance()
    guid = assets["material_guid"]
    original = assets["material_path"].read_text(encoding="utf-8")
    document = json.loads(original)
    reference = document["shaders"][stage]
    if edit == "wrong_stage":
        reference["guid"] = assets["fragment" if stage == "vertex" else "vertex"][1]
    else:
        reference["shader_id"] = "Old cached display label"
    assets["material_path"].write_text(json.dumps(document), encoding="utf-8")
    if edit == "stale_label":
        material = registry.load_material_by_guid(guid)
        assert material is not None
        assert material.serialize_document()["shaders"][stage]["shader_id"] == assets[stage][2]
    else:
        assert registry.load_material_by_guid(guid) is None
        assert "required fragment stage" in assets["database"].get_import_error(guid)
        assets["material_path"].write_text(original, encoding="utf-8")
        assert assets["database"].reimport_asset(str(assets["material_path"]))
        assert registry.load_material_by_guid(guid) is not None
