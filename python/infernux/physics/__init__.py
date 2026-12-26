"""
infernux.physics — Physics query API (Unity: UnityEngine.Physics).

Provides ``Physics.raycast()``, ``Physics.raycast_all()``,
``Physics.overlap_sphere()``, ``Physics.overlap_box()``, ``Physics.overlap_capsule()``,
``Physics.sphere_cast()``, ``Physics.box_cast()``, ``Physics.capsule_cast()``,
and gravity / layer-collision control.

Example::

    from infernux.physics import Physics
    from infernux.math import Vector3

    hit = Physics.raycast(Vector3(0, 10, 0), Vector3.down)
    if hit is not None:
        print(f"Hit {hit.game_object.name} at distance {hit.distance}")
"""

from __future__ import annotations

from typing import Optional, List

from infernux.math.coerce import coerce_quat, coerce_vec3
from infernux.lib import Physics as _CppPhysics
from infernux.lib import PhysicsBackend
from infernux.lib import _wrap_native_builtin_component


def _query_layer_mask(value: Optional[int]) -> Optional[int]:
    return None if value is None else int(value)


def _rigidbody_state_sources(rigidbodies):
    sources = []
    for body in rigidbodies:
        handle = body._native_handle
        if handle is None:
            raise ReferenceError(f"{type(body).__name__} is not bound to a live native component")
        sources.append(handle)
    return sources


class RigidbodyStateSelection:
    """An ordered body and field selection returned by Physics.prepare_rigidbody_states."""

    __slots__ = ("_native",)

    def __init__(self, native):
        self._native = native


_GPU_FIELD_LANES = {
    "position": 3,
    "center_of_mass": 3,
    "linear_velocity": 3,
    "angular_velocity": 3,
    "inverse_mass": 3,
    "rotation": 4,
    "inverse_inertia": 1,
    "body_index": 1,
    "center": 3,
    "half_extents": 3,
    "friction": 1,
    "bounciness": 1,
    "point": 3,
    "normal": 3,
    "distance": 1,
    "hit": 1,
}

_GPU_FIELD_SCALAR_DTYPES = {
    "body_index": "int32",
    "hit": "uint32",
}


def _unwrap_tensor_or_tb(value):
    from infernux.lib import _Infernux

    tb_cls = getattr(_Infernux, "_TensorBuffer", None)
    if tb_cls is not None and isinstance(value, tb_cls):
        from infernux.nn._tensor import as_tensor

        return as_tensor(value)
    return value


def _is_physics_storage(value) -> bool:
    from infernux.compute import Buffer, _is_tensor

    return isinstance(value, Buffer) or _is_tensor(value)


def _is_gpu_physics_container(value) -> bool:
    import numpy as np

    if isinstance(value, np.ndarray):
        return False
    value = _unwrap_tensor_or_tb(value)
    return _is_physics_storage(value) and value.device == "gpu"


def _extract_gpu_physics_view(value, name: str, expected_lanes: int, *, writable: bool = True):
    from infernux.compute import Buffer, _is_tensor

    value = _unwrap_tensor_or_tb(value)
    expected_dt = _GPU_FIELD_SCALAR_DTYPES.get(name, "float32")
    stride = expected_lanes * 4

    if _is_tensor(value):
        if value.device != "gpu":
            return None
        if writable and (
            value._shared_input
            or getattr(value._data, "_readonly", False)
            or value.requires_grad
            or value._owner is not None
        ):
            raise ValueError(f"GPU physics output '{name}' must be a writable detached GPU Tensor")
        if not value.is_contiguous():
            raise ValueError(f"GPU physics tensor '{name}' must be contiguous")
        if value._dtype_desc.name != expected_dt:
            raise ValueError(f"GPU physics tensor '{name}' has dtype {value.dtype}, expected {expected_dt}")
        if name == "inverse_inertia":
            if not (
                (value.ndim == 3 and value.shape[1:] == (3, 3))
                or (value.ndim == 2 and value.shape[1] == 9)
                or (value.ndim == 1 and value.numel() % 9 == 0)
            ):
                raise ValueError("GPU physics tensor 'inverse_inertia' must have shape (N, 3, 3), (N, 9), or (9*N,)")
        elif expected_lanes > 1:
            if value.ndim < 2 or value.shape[-1] != expected_lanes:
                raise ValueError(f"GPU physics tensor '{name}' must have trailing dimension {expected_lanes}")
        byte_offset = int(value._data._byte_offset) + int(value._storage_offset) * 4
        nbytes = int(value.numel()) * 4
        if byte_offset % stride != 0 or nbytes % stride != 0:
            raise ValueError(f"GPU physics tensor '{name}' has misaligned byte offset or size")
        return value._data._native, byte_offset, nbytes // stride, value._data._host

    if isinstance(value, Buffer):
        if value.device != "gpu":
            return None
        if writable:
            value._require_writable()
        else:
            value._require_open()
        if value._dtype.lanes == expected_lanes:
            return value._native, value._byte_offset, value.element_count, value._host
        if value._dtype.lanes == 1:
            if name == "inverse_inertia":
                if not (
                    (len(value.shape) == 3 and value.shape[1:] == (3, 3))
                    or (len(value.shape) == 2 and value.shape[1] == 9)
                    or (len(value.shape) == 1 and value.element_count % 9 == 0)
                ):
                    raise ValueError("GPU physics buffer 'inverse_inertia' must have shape (N, 3, 3), (N, 9), or (9*N,)")
            elif expected_lanes > 1:
                if len(value.shape) < 2 or value.shape[-1] != expected_lanes:
                    raise ValueError(f"GPU physics buffer '{name}' must have trailing dimension {expected_lanes}")
            if value._byte_offset % stride != 0 or value.nbytes % stride != 0:
                raise ValueError(f"GPU physics buffer '{name}' has misaligned byte offset or size")
            return value._native, value._byte_offset, value.nbytes // stride, value._host
        return value._native, value._byte_offset, value.element_count, value._host

    return None


def _cpu_physics_array(value, *, writable: bool, gpu_error: str):
    # Ordinary fixed-step snapshots must not initialize compute or autograd.
    import numpy as np

    if isinstance(value, np.ndarray):
        return value

    from infernux.compute import Buffer, _is_tensor

    value = _unwrap_tensor_or_tb(value)
    if _is_tensor(value):
        if value.device != "cpu":
            raise TypeError(gpu_error)
        return value._writable_cpu_numpy() if writable else value.detach().numpy()
    if isinstance(value, Buffer):
        if value.device != "cpu":
            raise TypeError(gpu_error)
        if writable:
            value._require_writable()
        return value.numpy(copy=False)
    return value


_SLANG_PACK_IMPULSE_6F = r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> lin_src;
[[vk::binding(1, 0)]] StructuredBuffer<float> ang_src;
[[vk::binding(2, 0)]] StructuredBuffer<uint> meta;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> dst;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    uint count = meta[0];
    if (idx >= count * 6u) return;
    uint row = idx / 6u;
    uint lane = idx % 6u;
    if (lane < 3u)
        dst[idx] = lin_src[meta[1] + row * 3u + lane];
    else
        dst[idx] = ang_src[meta[2] + row * 3u + (lane - 3u)];
}
"""
_PACK_IMPULSE_KERNEL = None


def _get_pack_impulse_kernel():
    global _PACK_IMPULSE_KERNEL
    if _PACK_IMPULSE_KERNEL is None:
        from infernux.compute import Kernel

        _PACK_IMPULSE_KERNEL = Kernel._from_inline_slang(
            "physics_pack_impulse_6f",
            _SLANG_PACK_IMPULSE_6F,
            "main",
            "dst",
            complete_writes=("dst",),
        )
    return _PACK_IMPULSE_KERNEL


def _gpu_state_output(out, names, *, flush: bool = True):
    from infernux.compute import _flush_commands

    values = [out.get(name) for name in names]
    if not any(_is_gpu_physics_container(value) for value in values):
        return None
    if not all(_is_gpu_physics_container(value) for value in values):
        raise TypeError("GPU physics state outputs must all be resident GPU Buffer or Tensor values")
    extracted = {}
    hosts = []
    for name, value in zip(names, values):
        lanes = _GPU_FIELD_LANES.get(name, 1)
        native_buf, byte_offset, capacity, host = _extract_gpu_physics_view(value, name, lanes, writable=True)
        extracted[name] = (native_buf, byte_offset, capacity)
        hosts.append(host)
    first_host = hosts[0]
    if any(int(h.identity) != int(first_host.identity) for h in hosts[1:]):
        raise ValueError("GPU physics state outputs must use the same compute host")
    if flush:
        _flush_commands(first_host)
    return extracted


class _PhysicsMeta(type):
    @property
    def body_count(cls) -> int:
        """Number of native physics bodies currently owned by the world."""
        return int(_CppPhysics.body_count)

    @property
    def query_generation(cls) -> int:
        """Monotonic token for the currently published physics query world."""
        return int(_CppPhysics.query_generation)

    @property
    def gravity(cls):
        return _CppPhysics.get_gravity()

    @gravity.setter
    def gravity(cls, value):
        _CppPhysics.set_gravity(coerce_vec3(value))


class Physics(metaclass=_PhysicsMeta):
    """Static physics query interface (mirrors Unity's Physics class).

    All methods delegate to the C++ ``PhysicsWorld`` singleton via pybind11.
    Omitted or ``None`` query masks use ``EngineConfig.default_query_layer_mask``
    at the query boundary. Explicit masks are literal: zero selects no layers,
    and ``0xFFFFFFFF`` selects all 32 layers.
    """

    @staticmethod
    def apply_result(request, targets, apply, *, required=False):
        """Apply a managed result once at a physics boundary.

        ``apply(resolved_targets, result)`` receives the current component wrappers.
        Pending work leaves physics advancing by default. Set ``required=True``
        when the next integration depends on this result.
        A Rigidbody binding starts blocking at the first eligible fixed step
        with a published body. It retires if the Rigidbody is disabled, its
        actor or published shape changes, or its motion state is reset.
        The returned consumer exposes status/reason and can be explicitly cancelled.
        """
        from infernux.application import Application
        engine = Application._current_engine()
        if engine is None:
            raise RuntimeError('physics result application requires an active Engine')
        return engine._apply_result(request, targets, apply, boundary='physics', required=required)

    @staticmethod
    def sync_transforms():
        """Publish pending Transform edits to physics before same-frame queries."""
        _CppPhysics.sync_transforms()

    @staticmethod
    def configure_rigidbody_batch(
        objects,
        local_positions,
        local_rotations,
        box_sizes,
        masses,
        drags,
        angular_drags,
        velocities,
        angular_velocities,
        names=None,
        return_body_ids=False,
    ):
        """Batch-configure local pose, BoxCollider size, Rigidbody parameters/velocities, and activate GameObjects."""
        return _CppPhysics.configure_rigidbody_batch(
            objects,
            local_positions,
            local_rotations,
            box_sizes,
            masses,
            drags,
            angular_drags,
            velocities,
            angular_velocities,
            names,
            return_body_ids,
        )

    @staticmethod
    def prepare_rigidbody_states_ids(component_ids, fields=None):
        """Include a one-shot CPU state observation in the next fixed step using a 1D uint64 Rigidbody component_id array."""
        return RigidbodyStateSelection(
            _CppPhysics.prepare_rigidbody_states_ids(component_ids, fields)
        )

    @staticmethod
    def get_rigidbody_states_ids(component_ids, out=None, fields=None):
        """Read current solver state for a 1D uint64 Rigidbody component_id array without Python wrapper unboxing."""
        output = None
        if out is not None:
            if not isinstance(out, dict):
                raise TypeError("Rigidbody state output must be a dictionary")
            output = {
                name: _cpu_physics_array(
                    value, writable=True, gpu_error="CPU Rigidbody state outputs cannot mix with GPU storage"
                )
                for name, value in out.items()
            }
        result = _CppPhysics.get_rigidbody_states_ids(component_ids, output, fields)
        return result if out is None else out

    @staticmethod
    def prepare_rigidbody_states(rigidbodies, *, fields=None):
        """Include a one-shot CPU state observation in the next fixed step.

        Request this before the fixed step is admitted, then read the published
        state with :meth:`get_rigidbody_states`. Requests made before the
        same step are combined, including across worlds sharing a GPU batch.
        Fields follow the synchronous getter. CPU physics has its state ready
        at the fixed boundary and needs no extra transfer.

        Keep the returned selection for repeated steps. Pass it back here to
        request the same bodies and fields, and to get_rigidbody_states to
        read them in their original order. A selection is bound to the
        registered bodies of the current physics session.
        """
        if isinstance(rigidbodies, RigidbodyStateSelection):
            if fields is not None:
                raise TypeError("Rigidbody state selection already defines its fields")
            rigidbodies._native.prepare()
            return rigidbodies
        if isinstance(rigidbodies, (list, tuple)):
            return RigidbodyStateSelection(
                _CppPhysics._prepare_rigidbody_states_seq(rigidbodies, fields)
            )
        return RigidbodyStateSelection(
            _CppPhysics.prepare_rigidbody_states(_rigidbody_state_sources(rigidbodies), fields)
        )

    @staticmethod
    def get_rigidbody_states(rigidbodies, out=None, *, fields=None):
        """Read current solver state for a sequence of Rigidbody components.

        Returns owned, C-contiguous float32 NumPy arrays in input order by
        default. ``out`` may provide reusable CPU/GPU ``inx.buffer`` values or
        matching NumPy arrays under the returned keys. In a GPU scene, GPU
        Buffer destinations receive the requested motion fields on the device.
        position, center_of_mass, linear_velocity, angular_velocity and
        inverse_mass have shape (N, 3); rotation is (N, 4), xyzw;
        inverse_inertia is (N, 3, 3), row-major and world-space about the COM.
        Reusable outputs may have a first-axis capacity greater than N; only
        the first N rows are written, so broad-phase candidate-count changes
        do not require new arrays.
        Field overlap checks cover only these written prefixes. Capacity tails
        are untouched and may share an arena with another field's written rows.
        ``fields`` selects a subset instead of allocating/copying all seven.
        Names follow the keys above; ``body_id`` adds uint32 (N,) Jolt index+
        sequence, and ``shape_revision`` adds uint64 (N,) shared actor shape
        identity. These two identity fields require CPU destinations.
        A prepared selection supplies its own fields and accepts CPU outputs.

        inverse_mass contains the three diagonal entries after translation
        locks. Kinematic/static bodies have zero inverse mass and inertia.

        Call from the engine thread at the intended fixed-step phase. This
        reads physical poses, not display interpolation, and does not step or
        synchronize authored transforms. The Rigidbody must be initialized in
        its physics world; Collider components are optional. Arrays are snapshots;
        modifying them does not modify the physics world.
        """
        if isinstance(rigidbodies, RigidbodyStateSelection):
            if fields is not None:
                raise TypeError("Rigidbody state selection already defines its fields")
            if out is None:
                return rigidbodies._native.read()
            if not isinstance(out, dict):
                raise TypeError("Rigidbody state output must be a dictionary")
            native_output = {
                name: _cpu_physics_array(
                    value,
                    writable=True,
                    gpu_error="Prepared Rigidbody state selections require CPU outputs",
                )
                for name, value in out.items()
            }
            rigidbodies._native.read(native_output)
            return out
        output = None
        if out is not None:
            if not isinstance(out, dict):
                raise TypeError("Rigidbody state output must be a dictionary")
            if any(_is_gpu_physics_container(value) for value in out.values()):
                if isinstance(fields, str):
                    raise TypeError("Rigidbody state fields must be a sequence of field names")
                names = ("position", "center_of_mass", "linear_velocity", "angular_velocity",
                         "inverse_mass", "rotation", "inverse_inertia") if fields is None else tuple(fields)
                if not names or set(out) != set(names):
                    raise ValueError("GPU Rigidbody outputs must match the requested fields")
                gpu_output = _gpu_state_output(out, names)
                _CppPhysics._write_rigidbody_state_buffers(
                    _rigidbody_state_sources(rigidbodies), gpu_output, fields=None if fields is None else names,
                )
                return out
            output = {
                name: _cpu_physics_array(value, writable=True, gpu_error="CPU Rigidbody state outputs cannot mix with GPU storage")
                for name, value in out.items()
            }
        if isinstance(rigidbodies, (list, tuple)):
            result = _CppPhysics._get_rigidbody_states_seq(rigidbodies, output, fields=fields)
        else:
            result = _CppPhysics.get_rigidbody_states(_rigidbody_state_sources(rigidbodies), output, fields=fields)
        return result if out is None else out

    @staticmethod
    def reset_rigidbodies(rigidbodies, state):
        """Reset live bodies between fixed steps, outside collision callbacks.

        ``state`` has exactly position[N,3], rotation[N,4] (xyzw),
        linear_velocity[N,3] and angular_velocity[N,3], contiguous float32 CPU
        arrays, CPU Tensors, or CPU Buffers. Read them with ``get_rigidbody_states(fields=...)``
        or author them directly. Input is validated before any body changes.

        Keeps body/shape/joint identities and collision rules; clears forces,
        movement targets, joint warm starts and contacts for these bodies.
        Publishes physical/display poses together without advancing time.
        Pending ``apply_result`` bindings to these bodies retire. The caller
        controls the lifetime of the producing request and its policy state.
        """
        arrays = {
            name: _cpu_physics_array(
                value,
                writable=False,
                gpu_error="body reset requires CPU state; transfer GPU results explicitly",
            )
            for name, value in state.items()
        }
        _CppPhysics.reset_rigidbodies([body._require_cpp_component() for body in rigidbodies], arrays)

    @staticmethod
    def get_rigidbody_states_and_box_states(rigidbodies, state_out, box_out, *, query_triggers: bool = False):
        """Gather solver state and BoxCollider descriptors in one GPU submission."""
        if not isinstance(state_out, dict) or not isinstance(box_out, dict):
            raise TypeError("Rigidbody and BoxCollider state outputs must be dictionaries")
        state_names = ("position", "center_of_mass", "linear_velocity", "angular_velocity",
                       "inverse_mass", "rotation", "inverse_inertia")
        box_names = ("body_index", "center", "rotation", "half_extents", "friction", "bounciness")
        state_gpu = _gpu_state_output(state_out, state_names)
        box_gpu = _gpu_state_output(box_out, box_names, flush=False)
        if state_gpu is None or box_gpu is None:
            raise TypeError("Combined rigidbody state upload requires resident GPU Buffer or Tensor outputs")
        state_host = _extract_gpu_physics_view(state_out[state_names[0]], state_names[0], 3, writable=True)[3]
        box_host = _extract_gpu_physics_view(box_out[box_names[0]], box_names[0], 1, writable=True)[3]
        if int(state_host.identity) != int(box_host.identity):
            raise ValueError("Combined rigidbody state outputs must use the same compute host")
        box_count = _CppPhysics._write_rigidbody_state_and_box_state_buffers(
            _rigidbody_state_sources(rigidbodies), state_gpu, box_gpu, bool(query_triggers)
        )
        box_out["count"] = int(box_count)
        return state_out, box_out

    @staticmethod
    def query_rigidbodies_in_bounds(minimum, maximum,
                                    layer_mask: Optional[int] = None,
                                    query_triggers: bool = False):
        """Return Rigidbody broad-phase candidates inside a world AABB.

        This query traverses Jolt's broad-phase tree, so distant bodies do not
        add Python work. Results are candidates whose body bounds overlap the
        box; custom solvers must still perform their exact shape/contact test.
        A compound body appears once. Static collider-only objects are omitted.
        """
        from infernux.components.builtin import Rigidbody

        native = _CppPhysics.query_rigidbodies_in_bounds(
            coerce_vec3(minimum), coerce_vec3(maximum), _query_layer_mask(layer_mask), bool(query_triggers)
        )
        return [Rigidbody._get_or_create_wrapper(body, body.game_object) for body in native]

    @staticmethod
    def get_rigidbody_box_states(rigidbodies, out=None, *, query_triggers: bool = False):
        """Batch world-space BoxCollider descriptors for candidate rigidbodies.

        The returned structure is SoA data suitable for a compute kernel:
        ``body_index`` maps each box to the input body; ``center``, ``rotation``
        (xyzw), and ``half_extents`` match the shape submitted to Jolt;
        ``friction`` and ``bounciness`` carry material values. ``count`` is the
        valid prefix length. An ``out`` dictionary may use larger reusable CPU
        or GPU buffers/NumPy arrays, avoiding allocation when the candidate
        count moves. In a GPU scene the native projection writes a complete
        GPU output set directly on the device.

        This deliberately describes boxes only. Other collider families receive
        their own typed batches instead of an untyped union with guessed fields.
        Disabled boxes and, by default, triggers are omitted.
        """
        sources = _rigidbody_state_sources(rigidbodies)
        if out is None:
            return _CppPhysics.get_rigidbody_box_states(
                sources, query_triggers=bool(query_triggers)
            )
        if not isinstance(out, dict):
            raise TypeError("Box collider state output must be a dictionary")
        names = ("body_index", "center", "rotation", "half_extents", "friction", "bounciness")
        gpu_output = _gpu_state_output(out, names)
        if gpu_output is not None:
            out["count"] = int(_CppPhysics._write_rigidbody_box_state_buffers(
                sources, gpu_output, bool(query_triggers)
            ))
            return out
        native_output = {
            name: _cpu_physics_array(value, writable=True, gpu_error="BoxCollider CPU state outputs cannot mix with GPU storage")
            for name, value in out.items() if name != "count"
        }
        result = _CppPhysics.get_rigidbody_box_states(
            sources, native_output, bool(query_triggers)
        )
        out["count"] = int(result["count"])
        return out

    @staticmethod
    def query_rigidbody_box_states_in_bounds(minimum, maximum, out, layer_mask: Optional[int] = None,
                                             *, query_triggers: bool = False):
        """Query nearby rigidbodies and write BoxCollider descriptors in one native pass."""
        if not isinstance(out, dict):
            raise TypeError("Box collider state output must be a dictionary")
        names = ("body_index", "center", "rotation", "half_extents", "friction", "bounciness")
        gpu_output = _gpu_state_output(out, names)
        if gpu_output is None:
            raise TypeError("query_rigidbody_box_states_in_bounds requires GPU Buffer or Tensor outputs")
        native_bodies, count = _CppPhysics._query_rigidbody_box_state_buffers(
            coerce_vec3(minimum), coerce_vec3(maximum), _query_layer_mask(layer_mask), bool(query_triggers), gpu_output
        )
        out["count"] = int(count)
        from infernux.components.builtin import Rigidbody
        out["rigidbodies"] = [Rigidbody._get_or_create_wrapper(body, body.game_object) for body in native_bodies]
        return out

    @staticmethod
    def query_rigidbody_states_and_box_states_in_bounds(
        minimum, maximum, state_out, box_out,
        layer_mask: Optional[int] = None, *, query_triggers: bool = False,
    ):
        """Query Jolt broad-phase candidates and upload both GPU state sets."""
        if not isinstance(state_out, dict) or not isinstance(box_out, dict):
            raise TypeError("Rigidbody and BoxCollider state outputs must be dictionaries")
        state_names = ("position", "center_of_mass", "linear_velocity", "angular_velocity",
                       "inverse_mass", "rotation", "inverse_inertia")
        box_names = ("body_index", "center", "rotation", "half_extents", "friction", "bounciness")
        state_gpu = _gpu_state_output(state_out, state_names)
        box_gpu = _gpu_state_output(box_out, box_names, flush=False)
        if state_gpu is None or box_gpu is None:
            raise TypeError("Combined rigidbody query requires resident GPU Buffer or Tensor outputs")
        state_host = _extract_gpu_physics_view(state_out[state_names[0]], state_names[0], 3, writable=True)[3]
        box_host = _extract_gpu_physics_view(box_out[box_names[0]], box_names[0], 1, writable=True)[3]
        if int(state_host.identity) != int(box_host.identity):
            raise ValueError("Combined rigidbody query outputs must use the same compute host")
        native_bodies, count = _CppPhysics._query_rigidbody_state_and_box_state_buffers(
            coerce_vec3(minimum), coerce_vec3(maximum), _query_layer_mask(layer_mask), bool(query_triggers),
            state_gpu, box_gpu,
        )
        box_out["count"] = int(count)
        from infernux.components.builtin import Rigidbody
        box_out["rigidbodies"] = [Rigidbody._get_or_create_wrapper(body, body.game_object) for body in native_bodies]
        return state_out, box_out

    @staticmethod
    def apply_rigidbody_impulses(rigidbodies, linear_impulses, angular_impulses, *,
                                  expected_body_ids=None, expected_shape_revisions=None):
        """Submit aggregated feedback using CPU arrays, Tensors, or resident GPU buffers."""
        import numpy as np

        native_bodies = [body._require_cpp_component() for body in rigidbodies]
        linear_impulses = _unwrap_tensor_or_tb(linear_impulses)
        angular_impulses = _unwrap_tensor_or_tb(angular_impulses)
        containers = _is_physics_storage(linear_impulses), _is_physics_storage(angular_impulses)
        if any(containers):
            from infernux.compute import Buffer

            if not all(containers) or linear_impulses.device != angular_impulses.device:
                raise TypeError("Rigidbody impulse inputs must use the same CPU or GPU storage kind")
            count = len(native_bodies)
            if linear_impulses.device == "gpu":
                from infernux import compute

                lin_view = _extract_gpu_physics_view(linear_impulses, "linear_impulses", 3, writable=False)
                ang_view = _extract_gpu_physics_view(angular_impulses, "angular_impulses", 3, writable=False)
                if lin_view[2] < count or ang_view[2] < count:
                    raise ValueError("Rigidbody impulse buffers must have body-count capacity")
                host = lin_view[3]
                if int(host.identity) != int(ang_view[3].identity):
                    raise ValueError("Rigidbody impulse GPU buffers must use the same compute host")
                if count == 0:
                    _CppPhysics.apply_rigidbody_impulses(
                        native_bodies,
                        np.empty((0, 3), np.float32),
                        np.empty((0, 3), np.float32),
                        expected_body_ids=expected_body_ids,
                        expected_shape_revisions=expected_shape_revisions,
                    )
                    return
                lin_full = Buffer._wrap_native(
                    lin_view[0],
                    shape=(max(1, int(lin_view[0].byte_size) // 4),),
                    dtype=np.float32,
                    device="gpu",
                    byte_offset=0,
                    readonly=True,
                    host=host,
                )
                ang_full = Buffer._wrap_native(
                    ang_view[0],
                    shape=(max(1, int(ang_view[0].byte_size) // 4),),
                    dtype=np.float32,
                    device="gpu",
                    byte_offset=0,
                    readonly=True,
                    host=host,
                )
                packed = Buffer._empty(shape=(count * 6,), dtype=np.float32, device="gpu", host=host)
                meta = Buffer._empty(shape=(3,), dtype=np.uint32, device="gpu", host=host)
                try:
                    with compute._record_commands():
                        meta.set_data(np.array([count, lin_view[1] // 4, ang_view[1] // 4], dtype=np.uint32))
                        compute.launch(_get_pack_impulse_kernel(), params=(lin_full, ang_full, meta, packed))
                    compute._flush_commands(host)
                    _CppPhysics._apply_rigidbody_packed_impulse_buffer(
                        native_bodies,
                        packed._native,
                        0,
                        expected_body_ids=expected_body_ids,
                        expected_shape_revisions=expected_shape_revisions,
                    )
                finally:
                    lin_full._close(flush=False)
                    ang_full._close(flush=False)
                    meta._close(flush=False)
                    packed._close(flush=False)
                return
            else:
                def _validate_cpu_impulse(val):
                    if isinstance(val, Buffer):
                        val._require_open()
                        if val.dtype == "vector3":
                            if val.element_count < count:
                                raise ValueError("Rigidbody impulse buffers must be vector3 with body-count capacity")
                            return val.numpy(copy=False)[:count]
                        if val.dtype == "float32" and len(val.shape) == 2 and val.shape[1] == 3 and val.shape[0] >= count:
                            return val.numpy(copy=False)[:count]
                        raise ValueError("Rigidbody impulse buffers must be vector3 or (N, 3) float32 with body-count capacity")
                    arr = val.detach().numpy()
                    if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < count:
                        raise ValueError("Rigidbody impulse Tensors must be float32 (N, 3) with body-count capacity")
                    return np.ascontiguousarray(arr[:count])

                linear_impulses = _validate_cpu_impulse(linear_impulses)
                angular_impulses = _validate_cpu_impulse(angular_impulses)
        _CppPhysics.apply_rigidbody_impulses(
            native_bodies, linear_impulses, angular_impulses,
            expected_body_ids=expected_body_ids, expected_shape_revisions=expected_shape_revisions,
        )

    @staticmethod
    def set_contact_event_stream_enabled(enabled: bool = True, *, include_triggers: bool = False):
        """Enable the resolved fixed-step contact stream for custom solvers.

        This setting belongs to the current World and applies at the next
        admitted fixed step. It enables arrays independently of component
        callbacks; ``include_triggers`` filters these arrays, not callbacks.
        Without either a subscriber or an enabled stream, no GPU report
        buffers, report dispatches or numerical readbacks are created.
        """
        _CppPhysics.set_contact_event_stream_enabled(bool(enabled), bool(include_triggers))

    @staticmethod
    def get_contact_events(*, min_relative_speed: float = 0.0):
        """Return resolved contacts from the most recent completed fixed step.

        A positive ``min_relative_speed`` selects rows by the magnitude of
        relative velocity in metres per second, before NumPy arrays are built.
        This includes tangential motion. Zero returns every event, including
        stationary contacts and exits. The filter applies only to this read.

        The result contains NumPy columns plus integer batch metadata:
        ``world_id``, ``simulation_epoch`` and ``fixed_step_index``. ``type`` uses
        the native event order: collision enter/stay/exit (0/1/2), then
        trigger enter/stay/exit (3/4/5). ``substep`` preserves transitions
        within a fixed step. Body, Collider/generation and complete sub-shape
        IDs identify the captured geometry; ``feature`` describes its primitive
        contact feature.
        ``contact_separation`` is a float32 vector in metres along the contact
        normal: negative overlap, positive speculative gap, and zero a captured
        touching point. NaN means no captured separation (Exit events and CPU
        CCD callbacks). It belongs to the same representative point as
        ``contact_point``/``feature``; it is not the manifold maximum. Events
        retain the first manifold's first point, and a Stay is emitted at most
        once per pair per Fixed. This is not an all-point, all-substep contact
        distribution or a final-pose penetration query. GPU CCD reports the
        captured impact separation; CPU CCD does not provide this quantity.
        Reading does not advance physics. An empty completed batch still has
        metadata. Component callbacks aggregate sub-shapes by Collider pair.
        This stream contains no solver impulse; use :meth:`get_contact_impulses`
        for the solved response, including contacts with zero response.
        """
        return _CppPhysics.get_contact_events(min_relative_speed)

    @staticmethod
    def set_contact_impulse_stream_enabled(enabled: bool = True):
        """Enable the actual Jolt velocity-solver impulse snapshot.

        Each solver contact point reports its normal impulse and an equal share
        of the manifold's tangential friction impulse. These shares preserve
        the net linear impulse and its angular impulse, but are not separately
        solved pointwise friction forces. Independent torsional friction is
        not included. This snapshot is opt-in and separate from callbacks.
        """
        _CppPhysics.set_contact_impulse_stream_enabled(bool(enabled))

    @staticmethod
    def get_contact_impulses():
        """Return actual solved contact impulses from the latest fixed step.

        NumPy columns carry body, Collider/generation, complete sub-shape IDs,
        ``substep``, ``feature``, ``point_index``, solver contact points and normals.
        Integer World/epoch/fixed-step metadata identifies the entire batch.
        Each impulse acts on body B (its negative acts on A). Geometry and
        incoming relative velocities are captured before warm start; impulses
        are read after the velocity solve, before integration or position
        correction. Reading does not advance physics or flush queued commands.
        """
        return _CppPhysics.get_contact_impulses()

    # ------------------------------------------------------------------
    # Raycast
    # ------------------------------------------------------------------

    @staticmethod
    def compute_penetration(collider_a, position_a, rotation_a, collider_b, position_b, rotation_b):
        """Query collider geometry at predicted world origins and rotations.

        Returns None for no penetration; otherwise direction/distance move A
        out of B, and point_a/point_b are the two world-space surface points.
        Poses refer to GameObject origins. Primitive colliders use their authored
        center, scale and axis. Mesh colliders use their published convex shape
        and center, including while a replacement shape is being prepared.

        Supports Box, Sphere, Capsule, Cylinder and a published convex MeshCollider.
        Non-convex or unpublished meshes raise explicitly. No Transform
        changes, body registration, broadphase synchronization, layer/trigger
        filtering or physics stepping.
        Disabled primitive colliders can be queried; only the specified member
        of a compound is considered.
        """
        return _CppPhysics.compute_penetration(
            collider_a._require_cpp_component(), coerce_vec3(position_a), coerce_quat(rotation_a),
            collider_b._require_cpp_component(), coerce_vec3(position_b), coerce_quat(rotation_b),
        )

    @staticmethod
    def raycast(origin, direction, max_distance: float = 1000.0, layer_mask: Optional[int] = None,
                query_triggers: bool = True):
        """Cast a ray and return the closest RaycastHit, or None.

        Args:
            origin: Ray origin as ``Vector3`` or ``(x, y, z)`` tuple.
            direction: Ray direction as ``Vector3`` or ``(x, y, z)`` tuple.
            max_distance: Maximum ray distance (default 1000).
            layer_mask: 32-bit layer mask used to filter hits.
            query_triggers: Whether trigger colliders should be returned.

        Returns:
            A ``RaycastHit`` object with ``point``, ``normal``, ``distance``,
            ``game_object``, and ``collider`` attributes — or ``None``.
        """
        o = coerce_vec3(origin)
        d = coerce_vec3(direction)
        return _CppPhysics.raycast(o, d, max_distance, _query_layer_mask(layer_mask), bool(query_triggers))

    @staticmethod
    def raycast_screen(camera, screen_position, viewport_size, max_distance: float = 1000.0,
                       layer_mask: Optional[int] = None, query_triggers: bool = True):
        """Raycast from a camera viewport pixel position.

        ``screen_position`` and ``viewport_size`` use top-left-origin pixels,
        matching ``Camera.screen_point_to_ray`` and the Game View input API.
        The conversion is kept here so world-object hover, picking and gameplay
        queries share one coordinate contract instead of each reimplementing it.
        """
        if camera is None:
            raise ValueError("camera is required")
        try:
            x, y = screen_position
            width, height = viewport_size
        except (TypeError, ValueError) as exc:
            raise TypeError("screen_position and viewport_size must be 2-item sequences") from exc
        ray = camera.screen_point_to_ray(float(x), float(y), float(width), float(height))
        if ray is None:
            return None
        origin, direction = ray
        return Physics.raycast(origin, direction, max_distance, layer_mask, query_triggers)

    @staticmethod
    def raycast_batch(origins, directions, out, max_distance: float = 1000.0,
                      layer_mask: Optional[int] = None, query_triggers: bool = True,
                      profile: bool = False):
        """Cast many rays into reusable NumPy result storage.

        ``origins`` and ``directions`` are C-contiguous float32 ``(N, 3)``
        arrays. ``out`` must provide writable arrays named ``hit`` (uint8),
        ``point``/``normal`` (float32 ``(capacity, 3)``), ``distance``
        (float32), ``body_id``/``sub_shape_id``/``triangle_index`` (uint32),
        and ``collider_id``/``game_object_id`` (uint64). Capacity may exceed N;
        only the first N rows are written. ``triangle_index`` is UINT32_MAX
        unless the ray hit a non-convex MeshCollider triangle.
        Written prefixes of the result fields must not overlap in memory.

        Call on the engine owner thread. Native execution publishes pending
        authored collider state and runs the batch on the current World's
        physics backend against one retained publication. Authoring queries
        use CPU. Runtime Worlds use their Scene's selection, defaulting to CPU;
        GPU Worlds explicitly read the batch results back. The same
        dictionary and arrays are returned unchanged. Misses use
        ``hit=0``, infinite distance and zero object/component identities.
        ``Physics.query_generation`` exposes the monotonic published-world
        token for associating retained results with the snapshot they read;
        the returned dictionary also contains that scalar under
        ``query_generation``.

        ``profile=True`` adds the native profile dictionary. A later unprofiled
        call removes it from the reused output. Fields without a GPU
        measurement remain zero.
        """
        origins_arr = _cpu_physics_array(origins, writable=False, gpu_error="raycast_batch requires CPU inputs; use raycast_into for GPU")
        directions_arr = _cpu_physics_array(directions, writable=False, gpu_error="raycast_batch requires CPU inputs; use raycast_into for GPU")
        native_out = (
            {
                k: _cpu_physics_array(v, writable=True, gpu_error="raycast_batch requires CPU outputs; use raycast_into for GPU")
                for k, v in out.items()
                if k not in ("query_generation", "profile")
            }
            if isinstance(out, dict)
            else out
        )
        result = _CppPhysics.raycast_batch(
            origins_arr, directions_arr, native_out, float(max_distance), _query_layer_mask(layer_mask), bool(query_triggers), bool(profile)
        )
        if isinstance(out, dict) and isinstance(result, dict):
            out["query_generation"] = result["query_generation"]
            if "profile" in result:
                out["profile"] = result["profile"]
            else:
                out.pop("profile", None)
            return out
        return result

    @staticmethod
    def raycast_into(origins, directions, out, max_distance: float = 1000.0,
                     layer_mask: Optional[int] = None, query_triggers: bool = True):
        """Cast closest-hit rays directly into resident GPU compute buffers or Tensors."""
        origins = _unwrap_tensor_or_tb(origins)
        directions = _unwrap_tensor_or_tb(directions)
        if _is_physics_storage(origins) or _is_physics_storage(directions):
            inputs = (origins, directions)
            if all(_is_physics_storage(v) and v.device == "cpu" for v in inputs):
                origins = _cpu_physics_array(origins, writable=False, gpu_error="")
                directions = _cpu_physics_array(directions, writable=False, gpu_error="")
            else:
                if not all(_is_physics_storage(value) and value.device == "gpu" for value in inputs):
                    raise TypeError("pass two GPU vector3/(N, 3) buffers/tensors or two float32 CPU arrays")
                ov = _extract_gpu_physics_view(origins, "origins", 3, writable=False)
                dv = _extract_gpu_physics_view(directions, "directions", 3, writable=False)
                origins = (ov[0], ov[1], ov[2])
                directions = (dv[0], dv[1], dv[2])
        names = ("hit", "point", "normal", "distance")
        gpu_output = _gpu_state_output(out, names)
        if gpu_output is None:
            raise TypeError("raycast_into requires resident GPU compute buffers or Tensors")
        result = _CppPhysics.raycast_into(
            origins, directions, gpu_output, float(max_distance),
            _query_layer_mask(layer_mask), bool(query_triggers),
        )
        for name in ("count", "world_id", "simulation_epoch", "fixed_step_index", "query_generation"):
            out[name] = result[name]
        return out

    @staticmethod
    def raycast_all(origin, direction, max_distance: float = 1000.0, layer_mask: Optional[int] = None,
                    query_triggers: bool = True):
        """Cast a ray and return all hits.

        Returns:
            A list of ``RaycastHit`` objects.
        """
        o = coerce_vec3(origin)
        d = coerce_vec3(direction)
        return _CppPhysics.raycast_all(o, d, max_distance, _query_layer_mask(layer_mask), bool(query_triggers))

    # ------------------------------------------------------------------
    # Overlap queries
    # ------------------------------------------------------------------

    @staticmethod
    def overlap_sphere(center, radius: float, layer_mask: Optional[int] = None,
                       query_triggers: bool = True):
        """Find all colliders within a sphere.

        Args:
            center: World-space center of the sphere.
            radius: Radius of the sphere.
            layer_mask: 32-bit layer mask.
            query_triggers: Whether to include trigger colliders.

        Returns:
            A list of ``Collider`` objects overlapping the sphere.
        """
        c = coerce_vec3(center)
        return [_wrap_native_builtin_component(collider) for collider in
                _CppPhysics.overlap_sphere(c, float(radius), _query_layer_mask(layer_mask), bool(query_triggers))]

    @staticmethod
    def overlap_box(center, half_extents, orientation=None, layer_mask: Optional[int] = None,
                    query_triggers: bool = True):
        """Find all colliders within an oriented box.

        Args:
            center: World-space center of the box.
            half_extents: Half-extents ``(hx, hy, hz)`` of the box.
            layer_mask: 32-bit layer mask.
            query_triggers: Whether to include trigger colliders.

        Returns:
            A list of ``Collider`` objects overlapping the box.
        """
        c = coerce_vec3(center)
        he = coerce_vec3(half_extents)
        return [_wrap_native_builtin_component(collider) for collider in
                _CppPhysics.overlap_box(c, he, coerce_quat(orientation), _query_layer_mask(layer_mask), bool(query_triggers))]

    @staticmethod
    def overlap_capsule(point0, point1, radius: float, layer_mask: Optional[int] = None,
                        query_triggers: bool = True):
        """Find all colliders within a capsule defined by two segment endpoints."""
        return [_wrap_native_builtin_component(collider) for collider in _CppPhysics.overlap_capsule(
            coerce_vec3(point0), coerce_vec3(point1), float(radius), _query_layer_mask(layer_mask), bool(query_triggers)
        )]

    # ------------------------------------------------------------------
    # Shape casts
    # ------------------------------------------------------------------

    @staticmethod
    def sphere_cast(origin, radius: float, direction, max_distance: float = 1000.0,
                    layer_mask: Optional[int] = None, query_triggers: bool = True):
        """Cast a sphere along a direction and return closest RaycastHit, or None.

        Args:
            origin: Start center of the sphere.
            radius: Radius of the sphere.
            direction: Direction to cast.
            max_distance: Maximum cast distance.

        Returns:
            A ``RaycastHit`` or ``None``.
        """
        o = coerce_vec3(origin)
        d = coerce_vec3(direction)
        return _CppPhysics.sphere_cast(o, float(radius), d, max_distance, _query_layer_mask(layer_mask), bool(query_triggers))

    @staticmethod
    def box_cast(center, half_extents, direction, orientation=None, max_distance: float = 1000.0,
                 layer_mask: Optional[int] = None, query_triggers: bool = True):
        """Cast a box along a direction and return closest RaycastHit, or None.

        Args:
            center: Start center of the box.
            half_extents: Half-extents ``(hx, hy, hz)`` of the box.
            direction: Direction to cast.
            max_distance: Maximum cast distance.

        Returns:
            A ``RaycastHit`` or ``None``.
        """
        c = coerce_vec3(center)
        he = coerce_vec3(half_extents)
        d = coerce_vec3(direction)
        return _CppPhysics.box_cast(
            c, he, d, coerce_quat(orientation), max_distance, _query_layer_mask(layer_mask), bool(query_triggers)
        )

    @staticmethod
    def sweep_box(collider, position, rotation, displacement):
        """Sweep a BoxCollider from a world pose and return the first blocking hit.

        The query uses the collider's current size, scale and collision filtering.
        It ignores the owning body and contacts the box can move away from.
        """
        return _CppPhysics.sweep_box(
            collider._require_cpp_component(), coerce_vec3(position),
            coerce_quat(rotation), coerce_vec3(displacement),
        )

    @staticmethod
    def capsule_cast(point0, point1, radius: float, direction, max_distance: float = 1000.0,
                     layer_mask: Optional[int] = None, query_triggers: bool = True):
        """Cast a capsule and return the closest RaycastHit, or None."""
        return _CppPhysics.capsule_cast(
            coerce_vec3(point0), coerce_vec3(point1), float(radius), coerce_vec3(direction), max_distance,
            _query_layer_mask(layer_mask), bool(query_triggers)
        )

    # ------------------------------------------------------------------
    # Layer collision control
    # ------------------------------------------------------------------

    @staticmethod
    def ignore_layer_collision(layer1: int, layer2: int, ignore: bool = True):
        """Set whether two layers should ignore collisions with each other.

        Args:
            layer1: First layer index (0-31).
            layer2: Second layer index (0-31).
            ignore: If True, disable collisions; if False, enable them.
        """
        _CppPhysics.ignore_layer_collision(int(layer1), int(layer2), bool(ignore))

    @staticmethod
    def get_ignore_layer_collision(layer1: int, layer2: int) -> bool:
        """Check if two layers are set to ignore collisions.

        Returns:
            True if the layers ignore collisions with each other.
        """
        return _CppPhysics.get_ignore_layer_collision(int(layer1), int(layer2))

    @staticmethod
    def ignore_collision(collider1, collider2, ignore: bool = True):
        """Enable or disable contacts for one exact Collider pair."""
        first = collider1._require_cpp_component() if hasattr(collider1, "_require_cpp_component") else collider1
        second = collider2._require_cpp_component() if hasattr(collider2, "_require_cpp_component") else collider2
        _CppPhysics.ignore_collision(first, second, bool(ignore))

    @staticmethod
    def get_ignore_collision(collider1, collider2) -> bool:
        """Return whether one exact Collider pair currently ignores contacts."""
        first = collider1._require_cpp_component() if hasattr(collider1, "_require_cpp_component") else collider1
        second = collider2._require_cpp_component() if hasattr(collider2, "_require_cpp_component") else collider2
        return bool(_CppPhysics.get_ignore_collision(first, second))

    @staticmethod
    def get_articulation_states(links, output=None):
        """Read generalized joint positions ``qpos`` and velocities ``qvel`` for ``ArticulationBody`` links.

        With ``output="gpu"``, returns GPU float32 tensors backed by a device copy.
        A dict of writable GPU Buffers can supply the destination allocations.
        With ``output=None``, returns host float32 NumPy arrays.
        """
        from infernux import compute
        from infernux.nn._tensor import Tensor, zeros
        from infernux.nn.dtypes import float32 as _f32

        handles = []
        for link in links:
            h = link._require_cpp_component() if hasattr(link, "_require_cpp_component") else link
            handles.append(h)

        if output is None:
            qpos_np, qvel_np = _CppPhysics._read_articulation_states(handles)
            return {"qpos": qpos_np, "qvel": qvel_np}

        if output == "gpu":
            counts = dict(zip(("qpos", "qvel"), _CppPhysics._get_articulation_counts(handles)))
            storage = {}
            try:
                for name, count in counts.items():
                    if count:
                        storage[name] = compute.Buffer._empty(shape=int(count), dtype=float, device="gpu")
                qp = storage.get("qpos")
                qv = storage.get("qvel")
                _CppPhysics._write_articulation_state_buffers(
                    handles, qp._native if qp is not None else None, 0, qv._native if qv is not None else None, 0,
                )
                return {name: Tensor._from_buffer(storage[name], (int(count),), dtype_desc=_f32) if count
                        else zeros((0,), dtype=_f32, device="gpu") for name, count in counts.items()}
            finally:
                for value in storage.values():
                    value.close()
        if not isinstance(output, dict):
            raise TypeError("output must be None, 'gpu', or a dict mapping 'qpos'/'qvel' to GPU storage")
        out_dict = output

        qp_view = _extract_gpu_physics_view(out_dict.get("qpos"), "qpos", 1, writable=True) if out_dict.get("qpos") is not None else None
        qv_view = _extract_gpu_physics_view(out_dict.get("qvel"), "qvel", 1, writable=True) if out_dict.get("qvel") is not None else None
        if (out_dict.get("qpos") is not None and isinstance(out_dict.get("qpos"), Tensor) and qp_view is None) or (
            out_dict.get("qvel") is not None and isinstance(out_dict.get("qvel"), Tensor) and qv_view is None
        ):
            raise ValueError("Articulation output tensors must reside on GPU when passing Tensor outputs")

        compute.flush()
        _CppPhysics._write_articulation_state_buffers(
            handles,
            qp_view[0] if qp_view is not None else None,
            int(qp_view[1]) if qp_view is not None else 0,
            qv_view[0] if qv_view is not None else None,
            int(qv_view[1]) if qv_view is not None else 0,
        )
        return out_dict

    @staticmethod
    def apply_articulation_forces(links, forces) -> None:
        """Apply generalized joint torques/forces ``qfrc`` to ``ArticulationBody`` links.

        GPU ``Tensor`` / ``Buffer`` inputs copy directly into ``InxPhyGpuStep::AppliedForces()``
        on device with zero GPU->CPU synchronization.
        """
        import numpy as np

        handles = []
        for link in links:
            h = link._require_cpp_component() if hasattr(link, "_require_cpp_component") else link
            handles.append(h)
        if not handles:
            return

        forces = _unwrap_tensor_or_tb(forces)
        if _is_gpu_physics_container(forces):
            from infernux import compute
            if hasattr(forces, "is_contiguous") and not forces.is_contiguous():
                forces = forces.contiguous()
            view = _extract_gpu_physics_view(forces, "qfrc", 1, writable=False)
            if view is None:
                raise ValueError("Expected float32 GPU Tensor or Buffer for articulation forces")
            compute.flush()
            _CppPhysics._apply_articulation_force_buffer(handles, view[0], int(view[1]))
            return

        arr = np.ascontiguousarray(forces, dtype=np.float32).reshape(-1)
        _CppPhysics._apply_articulation_forces_host(handles, arr)


_NUMERICAL_EXPORTS = {
    "Participant": ".participant",
    "PhysicsBuildPlan": ".participant",
    "DifferentiablePhysicsStep": ".diff",
    "diff_step": ".diff",
    "RecordedConstraintStep": "._rigid_adjoint",
    "ConstraintGradients": "._rigid_adjoint",
    "differentiable_rigid_step": "._rigid_adjoint",
    "differentiable_contact_force": "._rigid_adjoint",
}


def __getattr__(name):
    module = _NUMERICAL_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


__all__ = ["Physics", "PhysicsBackend", *_NUMERICAL_EXPORTS]
