"""Scene read projections preserve live file and cooked mount boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __name__ != '__main__':
    from tests.isolated import engine_python_path


def test_scene_document_read_cache_preserves_source_and_runtime_boundaries(tmp_path):
    child = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        env=dict(os.environ, PYTHONPATH=engine_python_path()), capture_output=True,
        text=True, encoding='utf-8', errors='replace', timeout=90)
    assert child.returncode == 0, child.stdout + child.stderr
    assert 'SCENE_READ_CACHE_BOUNDARIES_OK' in child.stdout


def exercise(project):
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
    from infernux.engine.engine import Engine
    from infernux.engine.scene_authoring import encode_runtime_scene_artifact
    from infernux.lib import LogLevel, RuntimeMode, SceneManager, _Infernux as native

    project.mkdir(exist_ok=True)
    (project/'Assets').mkdir()
    (project/'ProjectSettings').mkdir()
    engine = Engine(LogLevel.Warn, RuntimeMode.Headless)
    engine.init_headless(str(project))
    registry = VfsRegistry.instance()

    def read(path):
        ticket = native._schedule_scene_document_read(str(path))
        deadline = time.monotonic() + 20
        while not ticket.is_complete:
            assert time.monotonic() < deadline, ticket.status
            time.sleep(.001)
        assert ticket.is_ready, ticket.error
        return ticket, ticket._take_snapshot()._to_dict()

    try:
        scene = SceneManager.instance().create_scene('ReadCache')
        scene.create_game_object('Original')
        document = scene.serialize_asset_document()
        source = project/'Assets/cache.scene'
        source.write_text(json.dumps(document), encoding='utf-8')
        database = engine.get_asset_database()
        result = database.import_asset(str(source))
        assert result.succeeded, result.error
        first, original = read(source)
        assert first.ran_on_worker and not first.cache_hit
        second, same = read(source)
        assert second.cache_hit and same == original
        assert second.file_state.file_revision == first.file_state.file_revision
        assert second.file_state.content_hash == first.file_state.content_hash
        assert second.file_state.size == first.file_state.size
        same['objects'][0]['name'] = 'Consumer-owned edit'
        assert read(source)[1] == original

        previous = source.stat()
        source.write_text(source.read_text(encoding='utf-8').replace('Original','Modified'), encoding='utf-8')
        os.utime(source, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        edited, current = read(source)
        assert not edited.cache_hit and current['objects'][0]['name'] == 'Modified'
        assert read(source)[0].cache_hit
        replacement = source.with_suffix('.replacement')
        replacement.write_bytes(source.read_bytes().replace(b'Modified', b'Replaced'))
        os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        replacement.replace(source)
        replaced, current = read(source)
        assert not replaced.cache_hit and current['objects'][0]['name'] == 'Replaced'

        assert read(source)[0].cache_hit

        # Runtime author identities belong to each load, including cached host files.
        cooked = encode_runtime_scene_artifact(scene.serialize_document())
        runtime = project/'Assets/runtime.scene'
        runtime.write_text(json.dumps(cooked), encoding='utf-8')
        assert database.import_asset(str(runtime)).succeeded
        before, runtime_first = read(runtime)
        after, runtime_second = read(runtime)
        assert not before.cache_hit and after.cache_hit
        assert runtime_first['objects'] == runtime_second['objects']
        assert runtime_first['authoring_identity'] != runtime_second['authoring_identity']

        for index, label in enumerate(('Original', 'Modified')):
            cooked['objects'][0]['name'] = label
            archive = project/('runtime'+str(index)+'.inxpack')
            write_streaming_inxpack([('main.inxdoc', native._encode_asset_document(cooked))], archive, force_store=True)
            mount = registry.mount_inxpack('scene-cache-boundary',archive)
            try:
                ticket, loaded = read('scene-cache-boundary/main.inxdoc')
                assert not ticket.cache_hit and loaded['objects'][0]['name'] == label
                repeated, same = read('scene-cache-boundary/main.inxdoc')
                assert repeated.cache_hit and same['objects'] == loaded['objects']
                assert same['authoring_identity'] != loaded['authoring_identity']
            finally:
                registry.unmount(mount)

        # An unimported geometry edit keeps its source arrays and must not
        # retain them as a reusable compact projection. Reimport publishes the
        # new metadata, allowing the next read to prepare the new product.
        import numpy as np
        renderer = scene.create_game_object('Mesh').add_component('MeshRenderer')
        renderer.set_inline_mesh_data(
            np.array([[-1, -1, 0], [0, 1, 0], [1, -1, 0]], dtype=np.float32),
            np.zeros((3, 3), dtype=np.float32), np.zeros((3, 2), dtype=np.float32),
            np.array([0, 1, 2], dtype=np.uint32))
        mesh_source = project/'Assets/mesh.scene'
        authored = scene.serialize_asset_document()
        mesh_source.write_text(json.dumps(authored), encoding='utf-8')
        assert database.import_asset(str(mesh_source)).succeeded

        def mesh_data(document):
            return next(component['data'] for obj in document['objects']
                        for component in obj['components']
                        if component['type_id'] == 'native:infernux.MeshRenderer')

        first_mesh, loaded_mesh = read(mesh_source)
        old_artifact = mesh_data(loaded_mesh)['inlineMeshArtifact']
        assert not first_mesh.cache_hit and read(mesh_source)[0].cache_hit
        mesh_data(authored)['inlineVertices'][0]['pos'][0] = -3
        mesh_source.write_text(json.dumps(authored), encoding='utf-8')
        for _ in range(2):
            uncooked, edited_mesh = read(mesh_source)
            assert not uncooked.cache_hit
            assert mesh_data(edited_mesh)['inlineVertices'][0]['pos'][0] == -3
            assert 'inlineMeshArtifact' not in mesh_data(edited_mesh)
        assert database.reimport_asset(str(mesh_source)).succeeded
        imported, new_mesh = read(mesh_source)
        assert not imported.cache_hit and read(mesh_source)[0].cache_hit
        assert mesh_data(new_mesh)['inlineMeshArtifact'] != old_artifact
        print('SCENE_READ_CACHE_BOUNDARIES_OK', flush=True)
    finally:
        engine.exit()


if __name__ == '__main__':
    exercise(Path(sys.argv[1]))
