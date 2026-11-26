"""Scene saves resolve saved sources without merging independent material values."""
import json
from pathlib import Path

from infernux.core.material import Material
from infernux.engine.runtime_scene_transaction import SceneDocumentTransaction


def _slots(document):
    return {obj['name']: component['data']['materials'][0]
            for obj in document['objects'] for component in obj['components']
            if component['type_id'] == 'native:infernux.MeshRenderer'}


def test_scene_save_imports_saved_material_and_restores_shared_guid(engine, scene, tmp_path):
    database = engine.get_asset_database()
    folder = Path(database.assets_root) / tmp_path.name
    folder.mkdir()
    material = Material.create_lit('Shared source')
    material_path = folder / 'Palette.mat'
    assert material.save(str(material_path))
    assert not database.get_guid_from_path(str(material_path))
    for name in ('First', 'Second'):
        renderer = scene.create_game_object(name).add_component('MeshRenderer')
        renderer.shared_material = material
    assert all(isinstance(slot, dict) for slot in _slots(scene.serialize_asset_document()).values())
    target = folder / 'Saved.scene'
    assert scene.save_to_file(str(target))
    guid = database.get_guid_from_path(str(material_path))
    assert guid and _slots(json.loads(target.read_text(encoding='utf-8'))) == {'First': guid, 'Second': guid}
    assert SceneDocumentTransaction(scene, path=str(target)).run_to_completion()
    first = scene.find('First').get_component('MeshRenderer').shared_material
    second = scene.find('Second').get_component('MeshRenderer').shared_material
    assert first.guid == second.guid == guid
    assert first.native is second.native


def test_scene_save_preserves_transient_clone_and_unsaved_source_values(engine, scene, tmp_path):
    database = engine.get_asset_database()
    folder = Path(database.assets_root) / tmp_path.name
    folder.mkdir()
    material = Material.create_lit('Unsaved edit')
    path = folder / 'Source.mat'
    assert material.save(str(path))
    before = path.read_bytes()
    material.native.set_float('metallic', .7)
    clone = material.clone()
    temporary = Material.create_lit('Transient')
    for name, value in (('Edited source', material), ('Clone', clone), ('Transient', temporary)):
        scene.create_game_object(name).add_component('MeshRenderer').shared_material = value
    target = folder / 'Values.scene'
    assert scene.save_to_file(str(target))
    slots = _slots(json.loads(target.read_text(encoding='utf-8')))
    assert all(isinstance(slot, dict) for slot in slots.values())
    assert slots['Edited source']['material']['properties']['metallic']['value'] > .69
    assert path.read_bytes() == before
