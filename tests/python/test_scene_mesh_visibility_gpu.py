"""Validate stable GPU visibility lists and the indexed indirect byte layout."""

from pathlib import Path

import numpy as np
import pytest

from infernux.lib import _Infernux


SHADER = (Path(__file__).resolve().parents[2] /
          "cpp/infernux/function/renderer/shaders/scene_mesh_visibility.slang")
STAGES = {
    "classify_tiles": ((0, 1, 3, 4, 5), ("uniform", "read_only_storage", "read_only_storage", "storage", "storage")),
    "classify_pose_tiles": ((0, 1, 3, 4, 5, 8, 9),
                            ("uniform", "read_only_storage", "read_only_storage", "storage", "storage",
                             "read_only_storage", "read_only_storage")),
    "prepare_draws": ((0, 2, 5, 7), ("uniform", "read_only_storage", "storage", "storage")),
    "scatter_visible_sources": ((0, 1, 3, 4, 5, 6),
                                ("uniform", "read_only_storage", "read_only_storage", "storage", "storage", "storage")),
}
SENTINEL = 0xCFAD1293


def visibility_input(view_center, mask):
    sizes = [0, 1, 63, 64, 65, 1027] + [3] * 65
    count = sum(sizes)
    ids = np.arange(count, dtype=np.uint32)[::-1]
    layers = np.left_shift(np.uint32(1), np.arange(count, dtype=np.uint32) % 3)
    positions = np.arange(count) % 11 - 5
    has_bounds = np.arange(count) % 13 != 0
    candidates = np.zeros((count, 12), dtype=np.uint32)
    candidates[:, (0, 4)] = np.column_stack((positions - 0.5, positions + 0.5)).astype(np.float32).view(np.uint32)
    candidates[:, 8:11] = np.column_stack((ids, layers, has_bounds))

    # Only the two x planes are active. The others would reject every box.
    # A tangent AABB remains visible, and unknown bounds are conservative.
    planes = np.tile((0.0, 0.0, 0.0, -1.0), (6, 1)).astype(np.float32)
    planes[:2] = [(1.0, 0.0, 0.0, 1.5 - view_center), (-1.0, 0.0, 0.0, view_center + 1.5)]
    visible = ((layers & mask) != 0) & (~has_bounds | (abs(positions - view_center) <= 2))

    batches, tiles, args = [], [], []
    expected_visible = np.full(count, SENTINEL, dtype=np.uint32)
    first = 0
    for batch, size in enumerate(sizes):
        batch_tiles = [(start, min(64, first + size - start)) for start in range(first, first + size, 64)]
        batches.append((len(tiles), len(batch_tiles), first, batch + 3, batch * 4, -batch))
        tiles.extend(batch_tiles)
        approved = ids[first:first + size][visible[first:first + size]]
        expected_visible[first:first + len(approved)] = approved
        args.append((batch + 3, len(approved), batch * 4, -batch, 0))
        first += size

    # Pad the second tile dimension and exercise more than one batch group.
    tile_groups_x = 7
    tile_groups = (tile_groups_x, (len(tiles) + tile_groups_x - 1) // tile_groups_x, 1)
    batch_groups = (1, (len(batches) + 63) // 64, 1)
    view = np.r_[planes.reshape(-1).view(np.uint32),
                 np.array([mask, 3, len(tiles), len(batches), tile_groups_x, 1, 1, 0, 0, 0, 0, 0], dtype=np.uint32)]
    pose_first = sum(sizes[:4])
    pose_count = sum(sizes[4:6])
    pose_rows = slice(pose_first, pose_first + pose_count)
    pose_bounds = np.zeros((pose_count + 1, 8), dtype=np.uint32)
    pose_bounds[1:] = candidates[pose_rows, :8]
    invalid_bounds = np.flatnonzero(~has_bounds[pose_rows]) + 1
    pose_bounds[invalid_bounds, 0] = np.float32(1).view(np.uint32)
    pose_bounds[invalid_bounds, 4] = np.float32(-1).view(np.uint32)
    candidates[pose_rows, :8] = 0
    candidates[pose_rows, 10] = 2
    candidates[pose_rows, 11] = np.arange(1, pose_count + 1, dtype=np.uint32)
    first_tile = batches[4][0]
    pose_tiles = batches[6][0] - first_tile
    pose_grid = (5, (pose_tiles + 4) // 5, 1)
    pose_range = np.array([first_tile, pose_tiles, pose_grid[0], 0], dtype=np.uint32)
    buffers = [view, candidates, np.array(batches, dtype=np.int32).view(np.uint32), np.array(tiles, dtype=np.uint32),
               np.full(count, SENTINEL, dtype=np.uint32), np.full(len(tiles) * 2, SENTINEL, dtype=np.uint32),
               np.full(count, SENTINEL, dtype=np.uint32), np.full(len(batches) * 5, SENTINEL, dtype=np.uint32),
               pose_range, pose_bounds]
    expected_args = np.array(args, dtype=np.int32).view(np.uint32).flatten()
    return buffers, (tile_groups, pose_grid, batch_groups, tile_groups), expected_visible, expected_args


@pytest.mark.parametrize("view_center,mask", [(-2, 3), (2, 6)])
def test_gpu_mesh_visibility_matches_ordered_cpu_reference(engine, view_center, mask):
    result = _Infernux._compile_shader_program(SHADER.read_text(encoding="utf-8"), str(SHADER),
                                               "inx_scene_mesh_visibility", targets=("spirv",), precise=True)
    code = {entry["name"]: entry["code"] for entry in result["targets"][0]["entries"]}
    arrays, dispatches, expected_visible, expected_args = visibility_input(view_center, mask)
    host = engine._acquire_compute_host()
    buffers = [host.create_buffer(array.size, "uint32", indirect=index == 7) for index, array in enumerate(arrays)]
    for buffer, array in zip(buffers, arrays):
        buffer.set_bytes(array.tobytes())

    kernels = []
    try:
        for (name, (slots, binding_types)), groups in zip(STAGES.items(), dispatches):
            kernel = host._create_kernel_from_compiler(code[name], list(zip(slots, binding_types)), entry_point=name)
            kernels.append(kernel)
            kernel.dispatch([buffers[slot] for slot in slots], b"", *groups)
        for slot, expected in ((6, expected_visible), (7, expected_args)):
            actual = np.frombuffer(buffers[slot].get_bytes(expected.nbytes), dtype=np.uint32)
            np.testing.assert_array_equal(actual, expected)
    finally:
        for kernel in kernels:
            kernel.wait()


def test_gpu_initializes_affine_instances_with_exact_shader_layout(engine):
    result = _Infernux._compile_shader_program(SHADER.read_text(encoding="utf-8"), str(SHADER),
                                               "inx_scene_mesh_visibility", targets=("spirv",), precise=True)
    code = next(entry["code"] for entry in result["targets"][0]["entries"]
                if entry["name"] == "initialize_instances")
    count = 129
    current = np.arange(count * 12, dtype=np.float32).reshape(count, 3, 4) * -0.125
    previous = current + np.float32(5.25)
    metadata = np.arange(count * 8, dtype=np.uint32).reshape(count, 8) ^ np.uint32(0xDEAD0000)
    seeds = np.concatenate((current.reshape(count, 12).view(np.uint32),
                            previous.reshape(count, 12).view(np.uint32), metadata), axis=1)
    view = np.zeros(36, dtype=np.uint32)
    view[31:33] = count, 2

    def affine(rows):
        matrix = np.zeros((count, 4, 4), dtype=np.float32)
        matrix[:, :3, :] = rows
        matrix[:, 3, 3] = 1
        return matrix.transpose(0, 2, 1).reshape(count, 16).view(np.uint32)

    host = engine._acquire_compute_host()
    arrays = [view, seeds, np.full(count * 16, SENTINEL, np.uint32), np.full(count * 4, SENTINEL, np.uint32),
              np.full(count * 24, SENTINEL, np.uint32)]
    buffers = [host.create_buffer(array.size, "uint32") for array in arrays]
    for buffer, array in zip(buffers, arrays):
        buffer.set_bytes(array.tobytes())
    kernel = host._create_kernel_from_compiler(
        code, [(0, "uniform"), (10, "read_only_storage"), (11, "storage"), (12, "storage"), (13, "storage")],
        entry_point="initialize_instances")
    try:
        kernel.dispatch(buffers, b"", 2, 2, 1)
        expected = [affine(current), np.zeros(count * 4, dtype=np.uint32),
                    np.concatenate((affine(previous), metadata), axis=1)]
        for buffer, data in zip(buffers[2:], expected):
            np.testing.assert_array_equal(np.frombuffer(buffer.get_bytes(data.nbytes), dtype=np.uint32), data.ravel())
    finally:
        kernel.wait()
