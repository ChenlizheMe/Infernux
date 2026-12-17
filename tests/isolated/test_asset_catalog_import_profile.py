"""Opt-in native cold import timings use the normal CPU catalog path."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

if __name__ != '__main__':
    from tests.isolated import engine_python_path


@pytest.mark.parametrize('profile', ['0', '1'])
def test_native_cpu_catalog_profile_is_opt_in_and_resets(tmp_path, profile):
    result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), str(tmp_path), profile],
                            env={**os.environ, 'PYTHONPATH': engine_python_path(),
                                 'INFERNUX_PROFILE_STARTUP': profile},
                            capture_output=True, text=True, timeout=60)
    if result.returncode == 77:
        pytest.skip('requires the native cold-import profile binding')
    assert result.returncode == 0, result.stdout + result.stderr


def exercise(project, profile):
    from infernux import resources
    from infernux.engine.engine import Engine
    from infernux.lib import AssetDatabase, LogLevel, RuntimeMode

    if not hasattr(AssetDatabase, 'last_refresh_import_profile'):
        raise SystemExit(77)
    (project / 'Assets').mkdir()
    (project / 'ProjectSettings').mkdir()
    (project / 'EmptyBuiltin').mkdir()
    resources.resources_path = str(project / 'EmptyBuiltin')
    source = project / 'Assets/tiny.svg'
    text = '<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"><rect width="2" height="2" fill="red"/></svg>'
    source.write_text(text, encoding='utf-8')
    engine = Engine(LogLevel.Warn, RuntimeMode.Headless)
    try:
        engine.init_headless(str(project))
        database = engine.get_asset_database()
        rows = database.last_refresh_import_profile
        if profile == '0':
            assert rows == []
        else:
            row, = [row for row in rows if Path(row['path']).name == source.name]
            assert row['succeeded'] and row['resource_type'] == 'ResourceType.Texture'
            assert row['source_bytes'] == len(text.encode())
            assert 0 <= row['admitted_ms'] <= row['worker_start_ms'] <= row['worker_end_ms']
            assert row['completion_observed_ms'] >= row['worker_end_ms']
            segments = [row[key] for key in ('source_ms', 'importer_ms', 'validation_ms', 'stage_submit_ms')]
            assert all(ms >= 0 for ms in segments)
            assert sum(segments) <= row['worker_end_ms'] - row['worker_start_ms'] + .001
        os.environ['INFERNUX_PROFILE_STARTUP'] = '0'
        source.write_text(text.replace('red', 'blue'), encoding='utf-8')
        database.refresh()
        assert database.last_refresh_import_profile == []
    finally:
        engine.exit()


if __name__ == '__main__':
    exercise(Path(sys.argv[1]), sys.argv[2])
