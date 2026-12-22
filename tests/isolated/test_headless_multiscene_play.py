"""Multi-scene Play uses actual isolated CPU hosts, never the Vulkan fixture."""
from pathlib import Path
import json
import os
import subprocess
import sys

import pytest
from tests.isolated import engine_python_path


@pytest.mark.parametrize('case', ['active_a', 'active_b', 'mixed_load', 'mixed_play'])
def test_headless_multiscene_play_preserves_authoring(tmp_path, case):
    worker = Path(__file__).resolve().parents[1] / 'fixtures/headless_multiscene_play.py'
    project = tmp_path / 'HeadlessMultiScene'
    result = subprocess.run([sys.executable, str(worker), case, str(project)],
                            env=dict(os.environ, PYTHONPATH=engine_python_path()),
                            capture_output=True, text=True, encoding='utf-8', timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    if case == 'mixed_load':
        assert 'different physics backend' in result.stdout + result.stderr
    evidence = json.loads((project / 'result.json').read_text(encoding='utf-8'))
    assert evidence['passed']
    assert evidence.get('before_dirty') == evidence.get('after_dirty')
