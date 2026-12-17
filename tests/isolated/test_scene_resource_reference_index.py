"""Imported scene references survive reopening without retaining a second DOM."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

if __name__ != '__main__':
    from tests.isolated import engine_python_path


def test_scene_reference_index_reopen_external_edit_and_additive(tmp_path):
    project = tmp_path / 'ReferenceIndex'
    for phase in ('create', 'reopen', 'external', 'verify'):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(project), phase],
            env=dict(os.environ, PYTHONPATH=engine_python_path()),
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=90)
        assert result.returncode == 0, phase + '\n' + result.stdout + result.stderr
    evidence = json.loads((project / 'reference-index-results.json').read_text(encoding='utf-8'))
    assert evidence['reopen']['first_read_index_hit']
    assert not evidence['reopen']['first_read_dom_cache_hit']
    assert not evidence['external']['unimported_index_hit']
    assert evidence['external']['reimported_index_hit']
    assert evidence['verify']['first_read_index_hit']


def exercise(project, phase):
    import numpy as np
    from infernux.engine.engine import Engine
    from infernux.engine.scene_manager import SceneFileManager
    from infernux.lib import LogLevel, RuntimeMode, SceneManager, _Infernux as native

    (project / 'Assets').mkdir(parents=True, exist_ok=True)
    (project / 'ProjectSettings').mkdir(exist_ok=True)
    engine = Engine(LogLevel.Warn, RuntimeMode.Headless)
    results_path = project / 'reference-index-results.json'
    results = json.loads(results_path.read_text(encoding='utf-8')) if results_path.exists() else {}
    report = {}
    source = project / 'Assets/A.scene'

    def read():
        started = time.perf_counter()
        ticket = native._schedule_scene_document_read(str(source))
        deadline = time.monotonic() + 30
        while not ticket.is_complete:
            assert time.monotonic() < deadline
            time.sleep(.001)
        assert ticket.is_ready, ticket.error
        snapshot = ticket._take_snapshot()
        dependencies = snapshot._resource_dependencies()
        # The imported projection must retain exactly the dependencies of the
        # full source traversal, including unchanged inline mesh projection.
        assert dependencies == native._collect_scene_resource_dependencies(snapshot._to_dict())
        authored = json.loads(source.read_text(encoding='utf-8'))
        unprojected = native._decode_scene_authoring_document(authored)
        assert dependencies == native._collect_scene_resource_dependencies(unprojected)
        return ticket, snapshot, dependencies, (time.perf_counter() - started) * 1000

    try:
        engine.init_headless(str(project), gpu=False)
        assert not engine.get_native_engine().has_gpu_compute
        database = engine.get_asset_database()
        manager = SceneManager.instance()
        if phase == 'create':
            materials = []
            for label in ('One', 'Two'):
                material = project / f'Assets/{label}.physicMaterial'
                material.write_text(json.dumps(dict(friction=.6, bounciness=.1,
                                                   friction_combine=0, bounce_combine=0)), encoding='utf-8')
                imported = database.import_asset(str(material))
                assert imported.succeeded, imported.error
                materials.append(imported.guid)
            scene = manager.create_scene('A')
            for index in range(1600):
                scene.create_game_object(f'Object-{index}')
            collider = scene.create_game_object('Collider').add_component('BoxCollider')
            renderer = scene.create_game_object('Inline').add_component('MeshRenderer')
            renderer.set_inline_mesh_data(
                np.array([[-1,-1,0],[0,1,0],[1,-1,0]], dtype=np.float32),
                np.zeros((3,3), dtype=np.float32), np.zeros((3,2), dtype=np.float32),
                np.array([0,1,2], dtype=np.uint32))
            document = scene.serialize_asset_document()
            for obj in document['objects']:
                for component in obj['components']:
                    if component['type_id'] == 'native:infernux.BoxCollider':
                        component['data']['physic_material_guid'] = materials[0]
            source.write_text(json.dumps(document), encoding='utf-8')
            imported = database.import_asset(str(source))
            assert imported.succeeded, imported.error
            results['materials'] = materials
            results['scene_guid'] = imported.guid
            second = manager.create_scene('B')
            second.create_game_object('Additive')
            path = project / 'Assets/B.scene'
            path.write_text(second.serialize_asset(), encoding='utf-8')
            assert database.import_asset(str(path)).succeeded
            manager.unload_scene(second)
            manager.unload_scene(scene)
        if phase == 'external':
            previous = source.stat()
            # Equal-length, restored-mtime external edit must not consume the
            # durable reference index before the new source is imported.
            source.write_bytes(source.read_bytes().replace(results['materials'][0].encode(),
                                                           results['materials'][1].encode()))
            os.utime(source, ns=(previous.st_atime_ns, previous.st_mtime_ns))
            ticket, snapshot, dependencies, elapsed = read()
            assert not ticket.resource_reference_index_hit
            assert (results['materials'][1], 'PhysicMaterial') in dependencies
            assert (results['materials'][0], 'PhysicMaterial') not in dependencies
            assert database.reimport_asset(str(source)).succeeded
            ticket, snapshot, dependencies, imported_elapsed = read()
            assert ticket.resource_reference_index_hit
            report.update(unimported_index_hit=False, unimported_ms=elapsed,
                          reimported_index_hit=True, reimported_ms=imported_elapsed)
        else:
            ticket, snapshot, dependencies, elapsed = read()
            assert ticket.resource_reference_index_hit
            assert not ticket.cache_hit
            expected = results['materials'][1 if phase == 'verify' else 0]
            assert (expected, 'PhysicMaterial') in dependencies
            report.update(first_read_index_hit=True, first_read_dom_cache_hit=ticket.cache_hit,
                          first_read_ms=elapsed, source_bytes=source.stat().st_size)
            repeated, _, _, report['repeat_ms'] = read()
            assert repeated.cache_hit and repeated.resource_reference_index_hit
        if phase in ('reopen', 'verify'):
            files = SceneFileManager.instance()
            assert files.open_scene(str(source), discard_changes=True)
            deadline = time.monotonic() + 30
            while files.is_loading:
                assert time.monotonic() < deadline
                engine.tick(0)
            assert files.open_scene_additive(str(project / 'Assets/B.scene'))
            while files.is_loading:
                assert time.monotonic() < deadline
                engine.tick(0)
            assert manager.scene_count == 2
            assert {manager.get_scene_at(i).name for i in range(2)} == {'A', 'B'}
            report['additive_scene_count'] = manager.scene_count
        database.flush_derived_index()
        index = json.loads((project / 'Library/AssetIndex.json').read_text(encoding='utf-8'))
        entry = next(item for item in index['entries'] if item['guid'] == results['scene_guid'])
        expected = results['materials'][1 if phase in ('external', 'verify') else 0]
        assert expected in entry['dependencies']
        results[phase] = report
        results_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
        print('SCENE_REFERENCE_INDEX_OK', phase, json.dumps(report), flush=True)
    finally:
        engine.exit()


if __name__ == '__main__':
    exercise(Path(sys.argv[1]), sys.argv[2])
