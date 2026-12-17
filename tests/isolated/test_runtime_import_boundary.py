"""Ordinary scene imports do not prepare optional tensor execution services."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap


def run_fresh(source):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2] / 'python')
    env['_INFERNUX_PLAYER_MODE'] = '1'
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(source)], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_ordinary_components_and_ui_do_not_import_neural_execution():
    run_fresh('''
        import sys
        import infernux as inx
        from infernux.components.fields import resolve_annotation
        from infernux.ui import TensorImageSource

        class Ordinary(inx.InxComponent):
            speed: float = 1.0
            count: int = 3

        assert resolve_annotation(float).precision == 'float32'
        assert resolve_annotation(int).precision == 'int32'
        assert 'float16' in dir(inx) and 'float16' not in inx.__all__
        assert 'infernux.nn' not in sys.modules
        assert 'infernux.compute' not in sys.modules
    ''')


def test_precision_exports_and_first_tensor_image_use_keep_their_identity():
    run_fresh('''
        from typing import Annotated
        import infernux as inx
        from infernux.components.fields import get_serialized_fields, resolve_annotation
        from infernux import nn
        from infernux.nn import dtypes
        from infernux.ui import TensorImageSource

        for name in inx._DTYPE_EXPORTS:
            assert getattr(inx, name) is getattr(dtypes, name)
            namespace = {}
            exec('from infernux import ' + name, namespace)
            assert namespace[name] is getattr(dtypes, name)

        class Precise(inx.InxComponent):
            exact: Annotated[float, inx.float64] = 0.1
            small: inx.uint8 = 4

        fields = get_serialized_fields(Precise)
        assert fields['exact'].precision == 'float64'
        assert fields['small'].precision == 'uint8'
        assert resolve_annotation(inx.float16).precision == 'float16'
        value = nn.zeros(2, 3, device='cpu')
        source = TensorImageSource(value)
        assert source.tensor is value and (source.width, source.height, source.channels) == (3, 2, 1)
        replacement = nn.zeros(3, 4, device='cpu')
        source.update(replacement)
        assert source.tensor is replacement and (source.width, source.height) == (4, 3)
    ''')
