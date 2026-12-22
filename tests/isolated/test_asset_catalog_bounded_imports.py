"""Cold imports reuse released capacity without publishing partial frontiers."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import zlib

import pytest

if __name__ != '__main__':
    from tests.isolated import engine_python_path


@pytest.mark.parametrize('mode', ['drain', 'incremental', 'incremental_drain', 'oversize', 'shutdown', 'skeleton'])
def test_native_catalog_imports_remain_bounded_and_transactional(tmp_path, mode):
    result = subprocess.run(
        [sys.executable, '-B', str(Path(__file__).resolve()), str(tmp_path), mode],
        env={**os.environ, 'PYTHONPATH': engine_python_path(), 'INFERNUX_PROFILE_STARTUP': '1'},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def png(path, color):
    def chunk(kind, payload):
        return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload))

    row = b'\0' + bytes((*color, 255)) * 256
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 256, 256, 8, 6, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(row * 256)) + chunk(b'IEND', b''))


def refresh(database, incremental):
    if not incremental:
        database.refresh()
        return
    database.begin_refresh()
    deadline = time.monotonic() + 20
    while not database.try_commit_refresh():
        assert time.monotonic() < deadline, 'catalog refresh did not finish'
        time.sleep(.001)


def exercise(project, mode, report_only=False):
    from infernux import resources
    from infernux.engine.engine import Engine
    from infernux.lib import LogLevel, RuntimeMode

    assets = project / 'Assets'
    assets.mkdir(parents=True)
    (project / 'ProjectSettings').mkdir()
    (project / 'EmptyBuiltin').mkdir()
    resources.resources_path = str(project / 'EmptyBuiltin')
    engine = Engine(LogLevel.Warn, RuntimeMode.Headless)
    monitor = None
    stop = threading.Event()
    peak = [0]
    result = {'mode': mode}
    try:
        engine.init_headless(str(project))
        database = engine.get_asset_database()
        owner = engine._frame_work
        limit = 2 * 1024 * 1024
        owner.configure_cpu_storage(limit)

        def sample():
            while not stop.is_set():
                peak[0] = max(peak[0], owner.cpu_storage_reserved_bytes)
                stop.wait(.0005)

        monitor = threading.Thread(target=sample)
        monitor.start()
        if mode == 'skeleton':
            skeleton_frontier(database, assets, result)
        else:
            files = [assets / f'{index:02}.png' for index in range(16)]
            for index, path in enumerate(files):
                png(path, (80 + index, 90, 100))
            if mode == 'oversize':
                owner.configure_cpu_storage(128 * 1024)
                refresh(database, False)
                errors = database.get_import_failures()
                assert len(errors) == len(files)
                assert all('exceeding the configured capacity' in row['error'] for row in errors)
                assert owner.cpu_storage_reserved_bytes == 0
            elif mode == 'shutdown':
                database.begin_refresh()
                deadline = time.monotonic() + 20
                while owner.cpu_storage_reserved_bytes < 512 * 1024:
                    assert not database.try_commit_refresh(), 'fixture completed before an accepted cook was observed'
                    assert time.monotonic() < deadline
                    time.sleep(.0005)
                assert database.refresh_pending
                result['reserved_at_shutdown'] = owner.cpu_storage_reserved_bytes
            else:
                started = time.perf_counter()
                started_cpu = time.thread_time()
                if mode == 'incremental_drain':
                    database.begin_refresh()
                    deadline = time.monotonic() + 20
                    while owner.cpu_storage_reserved_bytes < 512 * 1024:
                        assert not database.try_commit_refresh()
                        assert time.monotonic() < deadline
                        time.sleep(.0005)
                    database.complete_pending_refresh()
                else:
                    refresh(database, mode == 'incremental')
                rows = database.last_refresh_import_profile
                texture_rows = [row for row in rows if row['resource_type'] == 'ResourceType.Texture']
                assert len(texture_rows) == len(files) and all(row['succeeded'] for row in texture_rows)
                assert sum(row['storage_bytes'] for row in texture_rows) > limit
                waves = sorted({row['wave'] for row in texture_rows})
                result.update(waves=waves, import_ms=database.last_refresh_import_ms,
                              texture_storage_sum=sum(row['storage_bytes'] for row in texture_rows),
                              refresh_wall_ms=(time.perf_counter() - started) * 1000,
                              refresh_owner_cpu_ms=(time.thread_time() - started_cpu) * 1000)
                if not report_only:
                    assert waves == [0], 'memory availability must not create a new dependency frontier'
                assert owner.cpu_storage_reserved_bytes == 0
                products = {}
                for path in files:
                    guid = database.get_guid_from_path(str(path))
                    assert guid and not database.get_import_error(guid)
                    products[path.name] = (project / f'Library/Artifacts/Texture/{guid}.inxtex').read_bytes()
                # An unchanged refresh neither imports nor replaces a published artifact.
                refresh(database, mode == 'incremental')
                assert database.last_refresh_import_profile == []
                for path in files:
                    guid = database.get_guid_from_path(str(path))
                    assert (project / f'Library/Artifacts/Texture/{guid}.inxtex').read_bytes() == products[path.name]
                png(files[0], (10, 20, 30))
                refresh(database, mode == 'incremental')
                rows = database.last_refresh_import_profile
                assert [Path(row['path']).name for row in rows] == [files[0].name]
                guid = database.get_guid_from_path(str(files[0]))
                assert (project / f'Library/Artifacts/Texture/{guid}.inxtex').read_bytes() != products[files[0].name]
                assert owner.cpu_storage_reserved_bytes == 0
            assert owner.cpu_storage_limit == (128 * 1024 if mode == 'oversize' else limit)
        result['peak_reserved_bytes'] = peak[0]
        assert peak[0] <= limit
    finally:
        stop.set()
        if monitor is not None:
            monitor.join()
        engine.exit()
    print(json.dumps(result), flush=True)


def skeleton_frontier(database, assets, result):
    fixture = Path(__file__).resolve().parents[2] / 'external/assimp/test/models/FBX/animation_with_skeleton.fbx'
    owner, consumer = assets / 'Definition.fbx', assets / 'Copy.fbx'
    for path in (owner, consumer):
        path.write_bytes(fixture.read_bytes())
    database.refresh()
    definition_guid = database.get_guid_from_path(str(owner))
    sidecar = Path(str(consumer) + '.meta')
    doc = json.loads(sidecar.read_text(encoding='utf-8'))
    for key, value in (('skeleton_definition_mode', 'copy'), ('skeleton_definition_guid', definition_guid),
                       ('skeleton_definition_id', 'skeleton')):
        doc['metadata'][key] = {'type': 'string', 'value': value}
    sidecar.write_text(json.dumps(doc), encoding='utf-8')
    # Both sources change in the same refresh, so the consumer must use the new
    # definition, not a previously published companion already on disk.
    for path in (owner, consumer):
        path.write_bytes(path.read_bytes() + b'\n')
    database.refresh()
    rows = {Path(row['path']).name: row for row in database.last_refresh_import_profile}
    first, second = rows[owner.name], rows[consumer.name]
    assert first['succeeded'] and second['succeeded']
    assert first['wave'] < second['wave']
    assert first['completion_observed_ms'] <= second['admitted_ms']
    definition_artifact = assets.parent / f'Library/Artifacts/SkinnedMesh/{definition_guid}.inxskin'
    assert definition_artifact.is_file()
    consumer_guid = database.get_guid_from_path(str(consumer))
    old_product = (assets.parent / f'Library/Artifacts/Mesh/{consumer_guid}.inxmesh').read_bytes()
    owner.write_bytes(b'invalid fbx')
    consumer.write_bytes(consumer.read_bytes() + b'\n')
    database.refresh()
    assert database.get_import_error(definition_guid)
    assert 'copied skeleton definition import failed' in database.get_import_error(consumer_guid)
    assert (assets.parent / f'Library/Artifacts/Mesh/{consumer_guid}.inxmesh').read_bytes() == old_product
    result['skeleton_waves'] = [first['wave'], second['wave']]


if __name__ == '__main__':
    exercise(Path(sys.argv[1]), sys.argv[2], '--report-only' in sys.argv)
