"""ParticleSystem GPU resource bindings: outputs, materials, meshes and data interfaces.

Mixed into :class:`infernux.components.particle_system.ParticleSystem`; methods use its state."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from infernux.core.asset_ref import ParticleGraphRef
from infernux.core.shader import Shader
from infernux.debug import Debug
from infernux.graph import (
    AssetReference,
    ValueType,
    builtin_mesh_name,
)
from infernux.graph.types import PORTABLE_TYPE_SYSTEM
from infernux.particle import (
    ParticleArtifactRegistry,
    SdfVolume,
    VectorField,
)
from infernux.particle.data_interface import MeshResourceBinding
from .fields import get_raw_field_value
from ._particle_system_support import (  # noqa: F401
    _RUNTIME_BATCH_IDS,
    _RUNTIME_BATCH_ID_LOCK,
    _particle_numpy,
    _is_skinned_mesh_source_document,
    _normalize_mesh_source_value,
    _resolve_skinned_mesh_source,
    _allocate_runtime_batch_id,
    ParticleBoundsMode,
    ParticleOffscreenPolicy,
    _decode_gpu_state_value,
)


class _ParticleGpuBindingMixin:
    """Resolve GPU material, mesh and data-interface bindings for emitters."""

    @staticmethod
    def _particle_source_path(graph_ref: ParticleGraphRef) -> str:
        if graph_ref is None:
            return ""
        guid = str(getattr(graph_ref, "guid", "") or "").strip()
        if not guid:
            return ""
        try:
            from infernux.core.asset_ref import _get_asset_database

            database = _get_asset_database()
            return str(database.get_path_from_guid(guid) or "") if database else ""
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return ""

    def _gpu_emitter_id(self, stable_id: str) -> int:
        identity = f"{int(self._batch_id) & 0xFFFFFFFFFFFFFFFF}:{stable_id}"
        value = int.from_bytes(
            hashlib.blake2b(identity.encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        return value or 1

    def _gpu_output_id(self, emitter_stable_id: str, output_stable_id: str) -> int:
        identity = (
            f"{int(self._batch_id) & 0xFFFFFFFFFFFFFFFF}:"
            f"{emitter_stable_id}:{output_stable_id}"
        )
        value = int.from_bytes(
            hashlib.blake2b(identity.encode("utf-8"), digest_size=8).digest(),
            "little",
        )
        return value or 1

    @staticmethod
    def _particle_texture_guid(value) -> str:
        """Preserve the asset reference, including an unassigned shader input."""
        if isinstance(value, AssetReference):
            reference = value
        elif isinstance(value, dict):
            reference = AssetReference.from_dict(value)
        else:
            if type(value) is str and value.strip() in {"", "white", "black", "normal"}:
                return value.strip()
            raise TypeError("particle surface texture requires an asset reference or a builtin token")

        return str(reference.guid or "").strip()

    @staticmethod
    def _create_gpu_output_material(output, emitter_id: str):
        from infernux.core.material import Material

        template = None if output.output_type == "mesh" else Material.get("ParticleSpriteMaterial")
        if template is None:
            material = Material.from_shader(output.shader, f"ParticleOutput:{emitter_id}:{output.output_id}")
        else:
            material = template.clone()
            material.vert_shader_name = ""
            material.frag_shader_name = str(output.shader)
        Shader._apply_published_surface(material)
        return material

    @classmethod
    def _prepare_scene_graphics(cls, scene, engine) -> None:
        outputs = {}
        get_py_objects = getattr(scene, "_get_py_component_objects", None)
        candidates = get_py_objects() if callable(get_py_objects) else scene.get_all_objects()
        for owner in candidates:
            if not owner.is_active_in_hierarchy():
                continue
            for component in owner.get_py_components():
                if not isinstance(component, cls) or not component.enabled:
                    continue
                graph = get_raw_field_value(component, "graph")
                artifact = ParticleArtifactRegistry.get(guid=getattr(graph, "guid", ""))
                if artifact is None:
                    continue
                metadata, _, _ = ParticleArtifactRegistry.decode_runtime_artifact(artifact)
                for emitter in metadata.emitters:
                    for output in emitter.outputs:
                        key = (output.output_type, output.shader, output.receive_scene_lighting,
                               output.cast_shadows, output.soft_particles)
                        if key in outputs:
                            continue
                        try:
                            outputs[key] = cls._create_gpu_output_material(output, emitter.stable_id)
                        except (OSError, RuntimeError, ValueError) as exc:
                            Debug.log_error(f"Particle output shader preparation failed for {output.shader!r}: {exc}")
        sources = [
            (kind, material.native, lit, shadow, soft)
            for (kind, _, lit, shadow, soft), material in outputs.items()
        ]
        try:
            engine._prepare_authoring_particle_programs(sources)
        except (OSError, RuntimeError, ValueError) as exc:
            engine._prepare_authoring_particle_programs([])
            Debug.log_error(f"Particle shader preparation failed: {exc}")

    def _gpu_material_binding(
        self, output, emitter_id: str = "", parameters=(), *, parameter_overrides=None, materials=None,
        only_parameter_ids=None,
    ) -> dict[str, object]:
        overrides = self._parameter_overrides if parameter_overrides is None else parameter_overrides
        cache = self._output_materials if materials is None else materials
        is_mesh = output.output_type == "mesh"
        state: dict[str, object] = {
            "render_queue": 2000 if is_mesh else 3000,
            "blend_enabled": not is_mesh,
            "depth_test_enabled": True,
            "depth_write_enabled": is_mesh,
            "native": None,
        }
        try:
            cache_key = (str(emitter_id), str(output.output_id))
            material = cache.get(cache_key)
            if material is None and materials is not None:
                previous = self._output_materials.get(cache_key)
                if previous is not None and not previous.vert_shader_name and previous.frag_shader_name == output.shader:
                    material = previous.clone()
                    cache[cache_key] = material
            if (
                material is None
                or material.vert_shader_name
                or material.frag_shader_name != output.shader
            ):
                material = self._create_gpu_output_material(output, emitter_id)
                cache[cache_key] = material
                # A new material has no authored inputs yet.
                only_parameter_ids = None
            elif materials is not None:
                Shader._apply_published_surface(material)
            parameters_by_id = {parameter.stable_id: parameter for parameter in parameters}
            for binding in output.shader_properties:
                if only_parameter_ids is not None and binding.parameter_id not in only_parameter_ids:
                    continue
                # A connected graph parameter owns the value even before the
                # first override, and after reset. Shader defaults only apply
                # to unconnected shader inputs.
                if binding.parameter_id:
                    parameter = parameters_by_id[binding.parameter_id]
                    value = overrides.get(binding.parameter_id, parameter.default)
                    if parameter.value_type.value_type is not binding.value_type.value_type:
                        value = PORTABLE_TYPE_SYSTEM.resize_numeric_value(value, parameter.value_type, binding.value_type)
                else:
                    value = binding.default
                kind = binding.value_type.value_type
                if kind is ValueType.TEXTURE2D:
                    material.native.set_texture_guid(
                        binding.name, self._particle_texture_guid(value)
                    )
                elif kind is ValueType.F32:
                    material.native.set_float(binding.name, float(value))
                elif kind is ValueType.I32:
                    material.native.set_int(binding.name, int(value))
                elif kind is ValueType.VEC2:
                    material.native.set_vector2(binding.name, value)
                elif kind is ValueType.VEC3:
                    material.native.set_vector3(binding.name, value)
                elif kind is ValueType.COLOR:
                    material.native.set_color(binding.name, value)
                elif kind is ValueType.VEC4:
                    material.native.set_vector4(binding.name, value)
                elif kind is ValueType.MAT4:
                    material.native.set_matrix(binding.name, value)
            if material is not None:
                state.update(
                    render_queue=int(material.render_queue),
                    blend_enabled=bool(material.blend_enable),
                    depth_test_enabled=bool(material.depth_test_enable),
                    depth_write_enabled=bool(material.depth_write_enable),
                    native=material.native,
                )
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"GPU particle output {getattr(output, 'output_id', '<unknown>')!r} "
                f"could not create its {getattr(output, 'shader', '<unknown>')!r} material: {exc}"
            ) from exc
        if state["native"] is None:
            raise RuntimeError(
                f"GPU particle output {getattr(output, 'output_id', '<unknown>')!r} "
                "did not produce a native material"
            )
        if not is_mesh and bool(getattr(output, "soft_particles", False)):
            from infernux.lib import EngineConfig

            state.update(
                render_queue=max(
                    int(state["render_queue"]),
                    int(EngineConfig.get().transparent_queue_min),
                ),
                blend_enabled=True,
                depth_write_enabled=False,
            )
        return state

    def _gpu_mesh_binding(
        self,
        output,
        parameters=(),
        emitter_id: str = "",
        *,
        parameter_overrides=None,
    ) -> object:
        if output.output_type != "mesh":
            return None
        overrides = self._parameter_overrides if parameter_overrides is None else parameter_overrides
        reference = output.mesh
        if output.mesh_parameter:
            parameter = next(
                (
                    item
                    for item in parameters
                    if item.stable_id == output.mesh_parameter
                ),
                None,
            )
            if (
                parameter is None
                or parameter.value_type.value_type is not ValueType.MESH
            ):
                raise RuntimeError(
                    f"ParticleGraph Mesh Output parameter {output.mesh_parameter!r} is missing"
                )
            value = overrides.get(
                output.mesh_parameter,
                parameter.default,
            )
            if _is_skinned_mesh_source_document(value):
                raise RuntimeError(
                    "ParticleGraph Static Mesh Output cannot consume a live "
                    "SkinnedMeshRenderer; use the Mesh asset itself"
                )
            reference = AssetReference.from_dict(value)
        return self._resolve_mesh_reference(
            reference, "ParticleGraph Mesh Output"
        )

    @classmethod
    def _resolve_mesh_reference(cls, reference, purpose: str):
        from infernux.lib import AssetRegistry, get_builtin_primitive_mesh

        builtin_name = builtin_mesh_name(reference)
        if builtin_name:
            return get_builtin_primitive_mesh(builtin_name)

        registry = AssetRegistry.instance()
        native = registry.load_mesh_by_guid(reference.guid) if reference.guid else None
        if native is None:
            identity = reference.guid or "<empty reference>"
            raise RuntimeError(f"{purpose} cannot load {identity!r}")
        return native

    @classmethod
    def _resolve_mesh_shape(cls, shape):
        return cls._resolve_mesh_reference(
            shape.mesh, "ParticleGraph Mesh emitter shape"
        )

    def set_external_tensor(self, target: int | str, tensor) -> None:
        """Bind a Tensor, compute.Buffer, or _TensorBuffer snapshot to an external set=4 slot."""
        from infernux.compute import Buffer
        from infernux.lib import _Infernux
        from infernux.nn._tensor import Tensor, as_tensor

        tb_cls = getattr(_Infernux, "_TensorBuffer", None)
        store = self.__dict__.setdefault("_external_tensor_bindings", {})
        if tensor is None:
            store.pop(target, None)
        elif tb_cls is not None and isinstance(tensor, tb_cls):
            snapshot = as_tensor(tensor).detach()
            if snapshot.device == "cpu":
                snapshot = snapshot.clone()
            snapshot._shared_input = True
            store[target] = snapshot
        elif isinstance(tensor, Tensor):
            snapshot = tensor.detach()
            if snapshot.device == "cpu":
                snapshot = snapshot.clone()
            snapshot._shared_input = True
            store[target] = snapshot
        elif isinstance(tensor, Buffer):
            store[target] = tensor.view(readonly=True)
        else:
            raise TypeError(
                f"ParticleSystem.set_external_tensor expects an nn.Tensor, compute.Buffer, or _TensorBuffer, got {type(tensor).__name__}"
            )
        self._runtime_rebuild_pending = True

    def get_external_tensor(self, target: int | str):
        from infernux.nn._tensor import Tensor

        store = self.__dict__.get("_external_tensor_bindings")
        snapshot = None if store is None else store.get(target)
        if snapshot is None:
            return None
        return snapshot.detach() if isinstance(snapshot, Tensor) else snapshot

    def _resolve_external_tensor_gpu_buffer(self, encoded: dict[str, object]):
        import numpy as np
        from infernux.compute import Buffer
        from infernux import nn
        from infernux.particle.data_interface import ExternalTensorInterface

        iface = ExternalTensorInterface.from_dict(dict(encoded))
        store = self.__dict__.get("_external_tensor_bindings") or {}
        keys = (iface.stable_id, iface.name, iface.binding_slot)
        candidate = next((store[key] for key in keys if key in store), None)
        if candidate is None:
            raise ValueError(f"Particle external buffer {iface.name!r} is unbound")
        if isinstance(candidate, Buffer):
            if candidate.device != "gpu" or candidate._dtype.scalar != np.dtype(np.float32):
                converted = nn.as_tensor(candidate).to(dtype=nn.float32, device="gpu").contiguous()
                self.__dict__.setdefault("_gpu_external_tensor_cache", {})[iface.stable_id] = converted
                buf = converted._data
                return buf._native, int(buf._byte_offset), int(converted.nbytes)
            if iface.expected_float_count > 0 and candidate.nbytes < iface.expected_float_count * 4:
                raise ValueError(
                    f"Particle external buffer {iface.name!r} requires at least {iface.expected_float_count} floats"
                )
            if int(candidate._byte_offset) % 256 != 0:
                converted = nn.as_tensor(candidate).contiguous()
                self.__dict__.setdefault("_gpu_external_tensor_cache", {})[iface.stable_id] = converted
                buf = converted._data
                return buf._native, int(buf._byte_offset), int(converted.nbytes)
            self.__dict__.setdefault("_gpu_external_tensor_cache", {})[iface.stable_id] = candidate
            return candidate._native, int(candidate._byte_offset), int(candidate.nbytes)

        if iface.expected_float_count > 0 and candidate.numel() < iface.expected_float_count:
            raise ValueError(
                f"Particle external buffer {iface.name!r} requires at least {iface.expected_float_count} floats"
            )
        t_gpu = candidate.detach()
        if t_gpu.device != "gpu" or t_gpu.dtype != nn.float32 or not t_gpu.is_contiguous():
            t_gpu = t_gpu.to(dtype=nn.float32, device="gpu").contiguous()
        buf = t_gpu._data
        eff_offset = int(buf._byte_offset) + int(t_gpu.storage_offset) * 4
        if eff_offset % 256 != 0:
            t_gpu = t_gpu.contiguous()
            buf = t_gpu._data
            eff_offset = int(buf._byte_offset)
        eff_bytes = max(4, int(t_gpu.numel()) * 4)
        self.__dict__.setdefault("_gpu_external_tensor_cache", {})[iface.stable_id] = t_gpu
        return buf._native, eff_offset, eff_bytes

    def _gpu_data_interface_layout(
        self, emitter, source_emitter, parameters, *, parameter_overrides=None
    ) -> dict[str, object]:
        overrides = self._parameter_overrides if parameter_overrides is None else parameter_overrides
        layout = source_emitter.get("data_interface_layout")
        if type(layout) is not dict:
            raise RuntimeError("ParticleGraph GPU data interface layout is missing")
        volume_layouts = layout.get("volume_interfaces")
        if type(volume_layouts) is not list:
            raise RuntimeError("ParticleGraph GPU volume-interface layout is invalid")
        texture_layouts = layout.get("texture2d_parameters")
        if type(texture_layouts) is not list:
            raise RuntimeError("ParticleGraph GPU Texture2D parameter layout is invalid")
        mesh_layouts = layout.get("mesh_interfaces")
        if type(mesh_layouts) is not list:
            raise RuntimeError("ParticleGraph GPU Mesh resource layout is invalid")
        external_tensor_layouts = list(layout.get("external_tensor_interfaces") or ())
        if not volume_layouts and not texture_layouts and not mesh_layouts and not external_tensor_layouts:
            return dict(layout)

        from infernux.lib import AssetRegistry

        registry = AssetRegistry.instance()
        result = dict(layout)
        volumes = {
            interface.stable_id: interface
            for interface in emitter.data_interfaces
            if isinstance(interface, (VectorField, SdfVolume))
        }
        decoded_volumes = []
        for encoded in volume_layouts:
            if type(encoded) is not dict:
                raise RuntimeError("ParticleGraph GPU volume-interface layout is invalid")
            stable_id = encoded.get("stable_id")
            interface = volumes.get(stable_id)
            if interface is None:
                raise RuntimeError(
                    f"ParticleGraph GPU volume interface {stable_id!r} is missing"
                )
            reference = interface.texture
            if not reference.guid:
                raise RuntimeError(
                    f"ParticleGraph GPU volume interface {stable_id!r} requires an imported texture GUID"
                )
            native = registry.load_texture_by_guid(reference.guid)
            if native is None:
                raise RuntimeError(
                    f"ParticleGraph GPU volume interface {stable_id!r} cannot load {reference.guid!r}"
                )
            expected_semantic = (
                "vector_field" if isinstance(interface, VectorField) else "signed_distance_field"
            )
            if native.dimension != "3d" or native.semantic != expected_semantic:
                raise RuntimeError(
                    f"ParticleGraph GPU volume interface {stable_id!r} requires a {expected_semantic} Texture3D"
                )
            np = _particle_numpy()
            field_to_space = np.asarray(interface.field_to_space, dtype=np.float32).reshape(4, 4)
            bake_basis = np.asarray(native.bake_basis, dtype=np.float32).reshape(4, 4)
            decoded = dict(encoded)
            decoded.update(
                texture_guid=reference.guid,
                space=interface.space.value,
                field_to_space=(field_to_space @ bake_basis).reshape(-1).tolist(),
                filtering=interface.filtering.value,
                native=native,
            )
            if isinstance(interface, VectorField):
                decoded.update(
                    vector_scale=interface.vector_scale,
                    boundary=interface.boundary.value,
                )
            else:
                decoded.update(distance_scale=interface.distance_scale)
            decoded_volumes.append(decoded)
        result["volume_interfaces"] = decoded_volumes
        parameter_by_id = {
            parameter.stable_id: parameter for parameter in parameters
        }
        decoded_textures = []
        for encoded in texture_layouts:
            if type(encoded) is not dict:
                raise RuntimeError(
                    "ParticleGraph GPU Texture2D parameter layout is invalid"
                )
            stable_id = str(encoded.get("stable_id") or "")
            parameter = parameter_by_id.get(stable_id)
            if (
                parameter is None
                or parameter.value_type.value_type is not ValueType.TEXTURE2D
            ):
                raise RuntimeError(
                    f"ParticleGraph GPU Texture2D parameter {stable_id!r} is missing"
                )
            default = AssetReference.from_dict(parameter.default)
            reference = AssetReference.from_dict(
                overrides.get(stable_id, default.to_dict())
            )
            native = (
                registry.load_texture_by_guid(reference.guid)
                if reference.guid
                else None
            )
            if reference.guid and (
                native is None or str(native.dimension).lower() != "2d"
            ):
                raise RuntimeError(
                    f"ParticleGraph Texture2D parameter {parameter.name!r} cannot load a Texture2D from {reference.guid!r}"
                )
            decoded = dict(encoded)
            decoded.update(
                texture_guid=reference.guid or "white",
                native=native,
            )
            decoded_textures.append(decoded)
        result["texture2d_parameters"] = decoded_textures
        mesh_by_id = {
            interface.stable_id: interface
            for interface in emitter.data_interfaces
            if isinstance(interface, MeshResourceBinding)
        }
        decoded_meshes = []
        for encoded in mesh_layouts:
            if type(encoded) is not dict:
                raise RuntimeError("ParticleGraph GPU Mesh resource layout is invalid")
            try:
                stable_id = str(encoded["stable_id"])
                interface = mesh_by_id.get(stable_id)
                reference = (
                    interface.mesh
                    if interface is not None
                    else AssetReference.from_dict(encoded["mesh"])
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    "ParticleGraph GPU Mesh resource reference is invalid"
                ) from exc
            if stable_id != "__emitter_shape_mesh" and interface is None:
                raise RuntimeError(
                    f"ParticleGraph GPU Mesh resource binding {stable_id!r} is missing"
                )
            decoded = dict(encoded)
            if interface is not None:
                reference = interface.mesh
                if interface.mesh_parameter:
                    parameter = parameter_by_id.get(interface.mesh_parameter)
                    if (
                        parameter is None
                        or parameter.value_type.value_type is not ValueType.MESH
                    ):
                        raise RuntimeError(
                            f"ParticleGraph Mesh resource parameter "
                            f"{interface.mesh_parameter!r} is missing"
                        )
                    authored = AssetReference.from_dict(parameter.default)
                    override = overrides.get(
                        interface.mesh_parameter, authored.to_dict()
                    )
                    skinned_source = _resolve_skinned_mesh_source(
                        override,
                        "ParticleGraph GPU Mesh resource binding",
                    )
                    if skinned_source is not None:
                        decoded.update(
                            source_kind="skinned_renderer",
                            native_skinned_renderer=skinned_source,
                            native=None,
                            space="world",
                            mesh_to_space=list(interface.mesh_to_space),
                            mesh=authored.to_dict(),
                            mesh_parameter=interface.mesh_parameter,
                        )
                        decoded_meshes.append(decoded)
                        continue
                    overridden = AssetReference.from_dict(override)
                    if overridden.guid:
                        reference = overridden
                decoded.update(
                    source_kind="asset",
                    space=interface.space.value,
                    mesh_to_space=list(interface.mesh_to_space),
                    mesh=reference.to_dict(),
                    mesh_parameter=interface.mesh_parameter,
                )
            else:
                decoded["source_kind"] = "asset"
            decoded["native"] = self._resolve_mesh_reference(
                reference, "ParticleGraph GPU Mesh resource binding"
            )
            decoded_meshes.append(decoded)
        result["mesh_interfaces"] = decoded_meshes
        if external_tensor_layouts:
            decoded_ext = []
            for encoded in external_tensor_layouts:
                if type(encoded) is not dict:
                    raise RuntimeError("ParticleGraph GPU ExternalTensorInterface layout is invalid")
                native_buf, byte_offset, byte_size = self._resolve_external_tensor_gpu_buffer(encoded)
                ext_entry = dict(encoded)
                ext_entry.update(
                    native_buffer=native_buf,
                    byte_offset=byte_offset,
                    byte_size=byte_size,
                )
                decoded_ext.append(ext_entry)
            result["external_tensor_interfaces"] = decoded_ext
        return result

    def _resolve_vector_field(self, emitter_id: str, interface: VectorField):
        from infernux.lib import AssetRegistry

        reference = interface.texture
        if not reference.guid:
            raise RuntimeError(
                f"ParticleGraph Vector Field {interface.stable_id!r} requires an imported texture GUID"
            )
        native = AssetRegistry.instance().load_texture_by_guid(reference.guid)
        if native is None or native.dimension != "3d" or native.semantic != "vector_field":
            raise RuntimeError(
                f"ParticleGraph Vector Field {interface.stable_id!r} cannot load a VectorField Texture3D from {reference.guid!r}"
            )
        return native
