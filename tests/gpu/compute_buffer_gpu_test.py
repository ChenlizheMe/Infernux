"""Real Vulkan round-trip for the engine-owned public compute buffer."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import infernux as inx
from infernux.lib import _Infernux as native_api


def verify_async_readback() -> None:
    expected = np.arange(8192, dtype=np.float32)
    values = inx.buffer(shape=len(expected), dtype=np.float32, device="gpu", data=expected)
    try:
        values.get_data_async().get_data()
        before = inx.compute.statistics()
        for offset in range(12):
            np.testing.assert_array_equal(
                values.get_data_async(offset=offset, count=257).get_data().numpy(), expected[offset:offset + 257],
            )
        after = inx.compute.statistics()
        # Sequential requests can reuse a staging buffer after its last reader.
        assert after.readback_request_count - before.readback_request_count == 12
        assert after.staging_allocation_count - before.staging_allocation_count <= 1

        # Completed but unconsumed snapshots remain independent, even if newer
        # writes and readbacks have passed through the same source buffer.
        first = values.get_data_async()
        values.set_data(expected + 10)
        second = values.get_data_async()
        values.set_data(expected + 20)
        np.testing.assert_array_equal(values.get_data_async().get_data().numpy(), expected + 20)
        np.testing.assert_array_equal(second.get_data().numpy(), expected + 10)
        np.testing.assert_array_equal(first.get_data().numpy(), expected)
        values.set_data(expected)
        for _ in range(12):
            abandoned = values.get_data_async()
            before = inx.compute.statistics()
            assert abandoned.cancel()
            assert abandoned.done and abandoned.cancelled
            assert not abandoned.cancel()
            after = inx.compute.statistics()
            assert after.wait_count == before.wait_count
            assert after.host_map_count == before.host_map_count
            try:
                abandoned.get_data()
            except RuntimeError as error:
                assert "cancelled" in str(error)
            else:
                raise AssertionError("Cancelled result remained readable")
        retained = values.get_data_async(offset=17, count=257)
        values.close()
        np.testing.assert_array_equal(retained.get_data().numpy(), expected[17:274])
        assert retained.done and not retained.cancelled
        assert not retained.cancel()
    finally:
        values.close()


def verify_transform_write_tracking() -> None:
    transform = SimpleNamespace(
        position=inx.vector3(0, 0, 0), rotation=inx.quaternion.identity,
        local_scale=inx.vector3(1, 1, 1),
    )
    class Owner:
        game_object = SimpleNamespace(id=42, handle=object())

    owner = Owner()
    data = np.array([[3, 4, 5, 1], [0, 0, 0, 1], [1, 1, 1, 1]], dtype=np.float32)
    pose = inx.buffer(shape=3, dtype=inx.vector4, device="gpu", data=data)
    changes = []
    binding = inx.compute.bind_transform(
        owner, pose=pose, on_transform=lambda old, new: changes.append((old, new)),
    )
    try:
        with patch.object(inx.compute, "_resolve_bound_transform", return_value=transform):
            binding._poll()
            binding._readback.get_data()  # Complete the real Vulkan transfer.
            binding._poll()
            assert tuple(transform.position) == (3, 4, 5)
            before = inx.compute.statistics()
            for _ in range(100):
                binding._poll()
            after = inx.compute.statistics()
            assert after.submission_count == before.submission_count
            assert after.readback_request_count == before.readback_request_count
            assert after.staging_allocation_count == before.staging_allocation_count
            assert after.host_map_count == before.host_map_count
            assert after.wait_count == before.wait_count

            # A queued writer must become visible before the serial comparison.
            data[0, :3] = (7, 8, 9)
            with inx.compute.recording():
                pose.set_data(data)
                binding._poll()
            binding._readback.get_data()
            binding._poll()
            assert tuple(transform.position) == (7, 8, 9)
            assert not changes

            # Editing an idle anchor still updates position, rotation and scale.
            transform.position = inx.vector3(10, 11, 12)
            transform.rotation = inx.quaternion.euler(10, 20, 30)
            transform.local_scale = inx.vector3(2, 3, 4)
            binding._poll()
            binding._readback.get_data()
            binding._poll()
            assert len(changes) == 1
            np.testing.assert_allclose(pose.get_data().numpy(), inx.compute._pose_array(changes[0][1]))
            assert tuple(transform.position) == (10, 11, 12)
            assert tuple(transform.local_scale) == (2, 3, 4)

            # A new write arriving while an earlier snapshot is pending must
            # schedule another read instead of losing that newer revision.
            data[0, :3] = (20, 21, 22)
            pose.set_data(data)
            binding._poll()
            data[0, :3] = (30, 31, 32)
            pose.set_data(data)
            binding._readback.get_data()
            binding._poll()
            assert tuple(transform.position) == (20, 21, 22)
            binding._readback.get_data()
            binding._poll()
            assert tuple(transform.position) == (30, 31, 32)
    finally:
        binding.close()
        pose.close()


def verify_transform_resident_vector_state() -> None:
    """Compile and execute the real vector3 resident-state transform kernels."""
    transform = SimpleNamespace(
        position=inx.vector3(10, 20, 30), rotation=inx.quaternion.identity,
        local_scale=inx.vector3(2, 3, 4),
    )

    class Owner:
        game_object = SimpleNamespace(id=43, handle=object())

    owner = Owner()
    initial = inx.compute.TransformPose(
        position=(0.0, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0, 1.0),
        scale=(1.0, 1.0, 1.0),
    )
    pose = inx.buffer(
        shape=3,
        dtype=inx.vector4,
        device="gpu",
        data=np.asarray(
            ((0, 0, 0, 1), (0, 0, 0, 1), (1, 1, 1, 1)),
            dtype=np.float32,
        ),
    )
    domain = inx.buffer(
        shape=2, dtype=np.int32, device="gpu", data=np.asarray((0, 1), dtype=np.int32),
    )
    point_source = np.asarray(((1, 2, 3), (-1, -2, -3)), dtype=np.float32)
    vector_source = np.asarray(((1, 2, 3), (-1, -2, -3)), dtype=np.float32)
    points = inx.buffer(shape=2, dtype=inx.vector3, device="gpu", data=point_source)
    vectors = inx.buffer(shape=2, dtype=inx.vector3, device="gpu", data=vector_source)
    binding = None
    try:
        with patch.object(inx.compute, "_resolve_bound_transform", return_value=transform):
            binding = inx.compute.bind_transform(
                owner,
                pose=pose,
                initial_pose=initial,
                domain=domain,
                points=(points,),
                vectors=(vectors,),
            )
        np.testing.assert_allclose(
            points.get_data().numpy(),
            np.asarray(((12, 26, 42), (8, 14, 18)), dtype=np.float32),
        )
        np.testing.assert_allclose(
            vectors.get_data().numpy(),
            np.asarray(((2, 6, 12), (-2, -6, -12)), dtype=np.float32),
        )
    finally:
        if binding is not None:
            binding.close()
        vectors.close()
        points.close()
        domain.close()
        pose.close()


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="infernux-compute-buffer-") as root:
        project = Path(root)
        (project / "Assets").mkdir()
        (project / "ProjectSettings").mkdir()

        frontend = inx.Engine()
        native = frontend.get_native_engine()
        values = None
        scalar_values = None
        kernel = None
        host = None
        dispatch = None
        try:
            try:
                frontend.init_renderer(64, 64, str(project))
            except (OSError, RuntimeError) as exception:
                print(f"Compute buffer Vulkan test skipped: {exception}")
                return 77

            verify_async_readback()
            verify_transform_write_tracking()
            verify_transform_resident_vector_state()
            expected = np.arange(36, dtype=np.float32).reshape(12, 3)
            values = inx.buffer(shape=12, dtype=inx.vector3, device="gpu", data=expected)
            assert values.nbytes == expected.nbytes
            description = values.description
            assert description.shape == (12,)
            assert description.dtype == "vector3"
            assert description.scalar_dtype == "float32"
            assert description.lanes == 3
            assert description.attribute_offsets == (0, 4, 8)
            assert description.capacity == 12
            assert description.element_stride == 12
            assert description.byte_offset == 0
            assert description.byte_length == expected.nbytes
            assert description.nbytes == expected.nbytes
            assert description.device == "gpu"
            assert description.ownership == "owned"
            assert description.resource_index is not None
            assert description.resource_index >= 0
            assert description.resource_generation is not None
            assert description.resource_generation > 0
            assert values.description == description
            np.testing.assert_array_equal(values.get_data().numpy(), expected)

            expected *= -0.5
            values.set_data(expected)
            reusable = inx.buffer(shape=12, dtype=inx.vector3, device="cpu")
            assert values.get_data(reusable) is reusable
            np.testing.assert_array_equal(reusable.numpy(), expected)

            replacement = np.array([[90, 91, 92], [93, 94, 95]], dtype=np.float32)
            values.set_data(replacement, offset=5)
            expected[5:7] = replacement
            partial = values.get_data(offset=5, count=2)
            np.testing.assert_array_equal(partial.numpy(), replacement)

            source = """
[[vk::binding(0, 0)]] RWStructuredBuffer<float> values;
struct Constants { uint count; float scale; };
[[vk::push_constant]] ConstantBuffer<Constants> pc;
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID) {
    uint index = dispatch_id.x;
    if (index < pc.count) values[index] *= pc.scale;
}
"""
            program = native_api._compile_shader_program(source, "<compute-buffer-scale>", "scale", targets=["spirv"])
            spirv = bytes(program["targets"][0]["entries"][0]["code"])
            scalar_source = np.arange(257, dtype=np.float32)
            scalar_values = inx.buffer(
                shape=len(scalar_source), dtype=np.float32, device="gpu", data=scalar_source
            )
            host = native._acquire_compute_host()
            kernel = host.create_kernel(spirv, buffer_binding_count=1, push_constant_bytes=8)
            dispatch = (
                kernel,
                [scalar_values._native],
                ["read_write"],
                struct.pack("If", len(scalar_source), 2.5),
                (len(scalar_source) + 63) // 64,
                1,
                1,
                None,
            )
            # Multiple solver launches share one command buffer and one queue
            # submission while retaining the same resident binding.
            write_serial = scalar_values._native.last_write_serial
            host.dispatch_batch([dispatch, dispatch])
            assert scalar_values._native.last_write_serial > write_serial
            write_serial = scalar_values._native.last_write_serial
            np.testing.assert_array_equal(
                scalar_values.get_data().numpy(), scalar_source * np.float32(6.25)
            )
            assert scalar_values._native.last_write_serial == write_serial

            sparse_source = """
[[vk::binding(0, 0)]] StructuredBuffer<float> args;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> payload;
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID) {
    uint index = dispatch_id.x;
    if (index < 257) payload[index] *= args[0];
}
"""
            program = native_api._compile_shader_program(sparse_source, "<compute-sparse-bindings>", "sparse", targets=["spirv"])
            sparse_spirv = bytes(program["targets"][0]["entries"][0]["code"])
            scale = inx.buffer(shape=1, dtype=np.float32, device="gpu", data=np.array([4], np.float32))
            sparse_kernel = host.create_kernel_with_bindings(sparse_spirv, [0, 2])
            assert sparse_kernel.buffer_bindings == [0, 2]
            scale_serial = scale._native.last_write_serial
            host.dispatch_batch([
                (sparse_kernel, [scale._native, scalar_values._native], ["read", "read_write"], b"", 5, 1, 1, None),
            ])
            assert scale._native.last_write_serial == scale_serial
            np.testing.assert_array_equal(
                scalar_values.get_data().numpy(), scalar_source * np.float32(25)
            )
            sparse_kernel.wait()
            sparse_kernel = None
            scale.close()
            # An abandoned request also retires correctly when shutdown, not a
            # subsequent frame, is the next queue completion boundary.
            shutdown_source = inx.buffer(shape=32, dtype=np.int32, device="gpu", data=np.arange(32, dtype=np.int32))
            shutdown_request = shutdown_source.get_data_async()
            shutdown_source.close()
            assert shutdown_request.cancel()
        finally:
            if kernel is not None:
                kernel.wait()
                dispatch = None
                kernel = None
            if scalar_values is not None:
                scalar_values.close()
            if values is not None:
                values.close()
                assert values.description == description
            host = None
            inx.compute._release_engine_resources()
            native.cleanup()

    print("Compute buffer Vulkan test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
