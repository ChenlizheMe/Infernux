"""Exercise the small particle sorter on the GPU, with a sparse visible list."""
from pathlib import Path
import re
import struct

import numpy as np
import pytest

from infernux.lib import _Infernux


@pytest.fixture(scope="module")
def sort_kernel(engine):
    folder = Path(__file__).resolve().parents[2] / "cpp/infernux/function/renderer/particle/shader_sources"
    text = (folder / "ParticleGpuSorterSources.h").read_text(encoding="utf-8")
    common = re.search(r'CommonBindings\s*=\s*R"slang\((.*?)\)slang";', text, re.S)[1]
    body = re.search(r'GpuParticleSortShaderSources::Small\(\).*?BuildShader\(R"slang\((.*?)\)slang"', text, re.S)[1]
    program = _Infernux._compile_shader_program(
        common + body, "<particle-sort-small>", "small_sort", targets=["spirv", "wgsl"], root_constants=True,
    )
    host = engine._acquire_compute_host()
    kernel = host.create_kernel(bytes(program["targets"][0]["entries"][0]["code"]),
                                buffer_binding_count=11, push_constant_bytes=80)
    state = [host, kernel]
    yield state
    kernel.wait()
    state.clear()
    kernel = host = None


@pytest.mark.parametrize("capacity", [1, 47, 511, 1024])
def test_visible_prefix_and_depth_ties(sort_kernel, capacity):
    host, kernel = sort_kernel
    rng = np.random.default_rng(701)
    visibility = np.zeros((capacity, 4), np.float32)
    # Repeated signed depths make the ID tie break observable in both directions.
    visibility[:, 2] = rng.integers(-8, 9, capacity)
    order = rng.permutation(capacity).astype(np.uint32)
    sentinel = np.full(capacity, 0xDEADBEEF, np.uint32)
    arrays = [visibility.ravel(), np.zeros(4, np.uint32), sentinel, sentinel,
              *(np.zeros(4, np.uint32) for _ in range(5)), order, np.ones(3, np.uint32)]
    accesses = ["read", "read", *(["read_write"] * 7), "read", "read"]
    buffers = []
    try:
        for array in arrays:
            buffer = host.create_buffer(array.size, str(array.dtype))
            buffer.set_bytes(array.tobytes())
            buffers.append(buffer)
        sizes = {0, capacity, *(2 ** bit + offset for bit in range(11) for offset in (-1, 0, 1))}
        for count in sorted(n for n in sizes if 0 <= n <= capacity):
            buffers[1].set_bytes(struct.pack("<4I", 6, count, 0, 0))
            for descending in (False, True):
                buffers[3].set_bytes(sentinel.tobytes())
                pc = struct.pack("<16f4I", *np.eye(4).ravel(), capacity, 1, 0, descending)
                host.dispatch_batch([(kernel, buffers, accesses, pc, 1, 1, 1, None)])
                result = np.frombuffer(buffers[3].get_bytes(capacity * 4), np.uint32)
                visible = order[:count]
                depth = visibility[visible, 2]
                expected = visible[np.lexsort((visible, -depth if descending else depth))]
                np.testing.assert_array_equal(result[:count], expected)
                np.testing.assert_array_equal(result[count:], sentinel[count:])
    finally:
        kernel.wait()
        buffers.clear()
        buffer = kernel = host = None
