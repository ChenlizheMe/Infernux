"""
MeshRenderer — Python InxComponent wrapper for the C++ MeshRenderer component.

Exposes shadow settings and material access as CppProperty descriptors.
Mesh data access (vertices, normals, UVs, indices) is provided via
delegate methods.

Example::

    from infernux.components.builtin import MeshRenderer

    class MyShadowToggle(InxComponent):
        def start(self):
            mr = self.game_object.get_component(MeshRenderer)
            mr.casts_shadows = False
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from infernux.components.builtin_component import BuiltinComponent, CppProperty
from infernux.core.material import Material
from infernux.core.mesh import Mesh


def _to_native_material(value):
    """Unwrap a Python Material wrapper to native InxMaterial.

    Passes through strings (GUIDs) and None unchanged.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    native = getattr(value, "_native", None) or getattr(value, "native", None)
    if native is not None:
        return native
    return value


def _native_mesh_pivot(value):
    from infernux.lib import Vector3
    return Vector3(*value)


class MeshRenderer(BuiltinComponent):
    """Python wrapper for the C++ MeshRenderer component.

    Properties delegate to the C++ ``MeshRenderer`` via CppProperty.

    ``material`` and ``materials`` lazily instantiate renderer-local copies.
    ``shared_material`` and ``shared_materials`` read the current references
    without instantiation. Assigning any of these properties stores references;
    it does not clone them until an instancing getter is used.

    Accepts any of: Python ``Material`` wrapper, native ``InxMaterial``,
    GUID string, or ``None``.
    """

    _cpp_type_name = "MeshRenderer"
    _component_category_ = "Rendering"

    # ---- Shadow settings ----
    casts_shadows = CppProperty.from_native("MeshRenderer", "casts_shadows")
    receives_shadows = CppProperty.from_native("MeshRenderer", "receives_shadows")
    submesh_index = CppProperty.from_native("MeshRenderer", "submesh_index")
    mesh_pivot_offset = CppProperty.from_native(
        "MeshRenderer", "mesh_pivot_offset", set_converter=_native_mesh_pivot,
    )

    # ------------------------------------------------------------------
    # Material — Unity-style API
    # ------------------------------------------------------------------

    @property
    def material(self) -> Optional[Material]:
        """Lazily instantiate slot zero for this renderer, then reuse it."""
        return self.get_instanced_material(0)

    @material.setter
    def material(self, value) -> None:
        cpp = self._cpp_component
        if cpp is not None:
            cpp.set_material(0, _to_native_material(value))

    @property
    def shared_material(self):
        """Read slot zero without creating a renderer-local instance."""
        return self.get_material(0)

    @shared_material.setter
    def shared_material(self, value) -> None:
        self.material = value

    sharedMaterial = shared_material

    @property
    def materials(self) -> list[Optional[Material]]:
        """Instantiate and return each material slot, reusing prior instances."""
        cpp = self._cpp_component
        if cpp is None:
            return []
        return [self.get_instanced_material(i) for i in range(cpp.material_count)]

    @materials.setter
    def materials(self, value: list) -> None:
        self.set_materials(value)

    @property
    def shared_materials(self) -> list:
        """Copy the current slot list without instantiating its materials."""
        return [self.get_material(i) for i in range(self.material_count)]

    @shared_materials.setter
    def shared_materials(self, value: list) -> None:
        self.set_materials(value)

    sharedMaterials = shared_materials

    @property
    def material_guid(self) -> str:
        """The material GUID for slot 0 (empty string if none)."""
        cpp = self._cpp_component
        if cpp is not None:
            guids = cpp.get_material_guids()
            return guids[0] if guids else ""
        return ""

    @material_guid.setter
    def material_guid(self, value: str) -> None:
        cpp = self._cpp_component
        if cpp is not None:
            cpp.set_material(0, value)

    def has_render_material(self) -> bool:
        """Check if a custom material is assigned at slot 0."""
        return self.get_material(0) is not None

    def get_effective_material(self, slot: int = 0) -> Optional[Material]:
        """Get the effective material at slot (custom or default)."""
        cpp = self._cpp_component
        if cpp is not None:
            native = cpp.get_effective_material(slot)
            return Material.from_native(native) if native is not None else None
        return None

    # ------------------------------------------------------------------
    # Multi-material API  (Unity Renderer alignment)
    # ------------------------------------------------------------------

    @property
    def material_count(self) -> int:
        """Number of material slots."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.material_count
        return 0

    materialCount = material_count  # Unity PascalCase alias

    def get_material(self, slot: int) -> Optional[Material]:
        """Read the assigned material without implicit instantiation."""
        cpp = self._cpp_component
        if cpp is not None:
            native = cpp.get_material(slot)
            return Material.from_native(native) if native is not None else None
        return None

    def get_instanced_material(self, slot: int = 0) -> Optional[Material]:
        """Return the stable renderer-local material for a slot."""
        cpp = self._cpp_component
        if cpp is not None:
            native = cpp.get_instanced_material(slot)
            return Material.from_native(native) if native is not None else None
        return None

    def set_material(self, slot_or_material, material=None) -> None:
        """Set a material.  Two calling conventions::

            mr.set_material(0, some_material)   # slot + material
            mr.set_material(some_material)       # slot 0 shorthand

        Accepts Material wrapper, InxMaterial, GUID string, or None.
        """
        cpp = self._cpp_component
        if cpp is None:
            return
        if material is None and not isinstance(slot_or_material, int):
            cpp.set_material(0, _to_native_material(slot_or_material))
        else:
            cpp.set_material(slot_or_material, _to_native_material(material))

    def get_material_guids(self) -> List[str]:
        """Get all material slot GUIDs as a list."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.get_material_guids()
        return []

    # ---- Unity Renderer.GetMaterials / GetSharedMaterials ----

    def get_materials(self, result: Optional[list] = None) -> list:
        """Return all materials as a list.

        If *result* is provided it is cleared and filled in-place
        (Unity non-alloc pattern); otherwise a new list is returned.

        Matches Unity ``Renderer.GetMaterials``.
        """
        mats = self.materials
        if result is not None:
            result.clear()
            result.extend(mats)
            return result
        return mats

    GetMaterials = get_materials  # Unity PascalCase alias

    def get_shared_materials(self, result: Optional[list] = None) -> list:
        """Return all current slot references without instantiating them.

        Matches Unity ``Renderer.GetSharedMaterials``.
        """
        materials = self.shared_materials
        if result is not None:
            result.clear()
            result.extend(materials)
            return result
        return materials

    GetSharedMaterials = get_shared_materials  # Unity PascalCase alias

    # ---- Unity Renderer.SetMaterials / SetSharedMaterials ----

    def set_materials(self, materials_list: list) -> None:
        """Set all material slots from a list.

        Accepts Material wrappers, InxMaterial objects, GUID strings, or None.
        Matches Unity ``Renderer.SetMaterials``.
        """
        cpp = self._cpp_component
        if cpp is None:
            return
        cpp.set_materials([_to_native_material(mat) for mat in materials_list])

    SetMaterials = set_materials  # Unity PascalCase alias

    def set_shared_materials(self, materials_list: list) -> None:
        """Alias for ``set_materials`` (Unity compatibility).

        Matches Unity ``Renderer.SetSharedMaterials``.
        """
        self.set_materials(materials_list)

    SetSharedMaterials = set_shared_materials  # Unity PascalCase alias

    def set_material_slot_count(self, count: int) -> None:
        """Set the number of material slots."""
        cpp = self._cpp_component
        if cpp is not None:
            cpp.set_material_slot_count(count)

    _cached_cpp_type = None
    _cached_set_parameter = None

    def set_parameter(
        self,
        name: str,
        value,
        *,
        material_slot: int = 0,
        persistent: bool = False,
        owner: str = "script",
    ) -> None:
        """Override one reflected material parameter for this renderer.

        Runtime overrides are the default and disappear with this component's
        Play/runtime lifetime. Set ``persistent=True`` for authored scene data.
        Neither mode modifies or clones the shared material.
        Matrix parameters accept NumPy (4,4) arrays indexed [row, column].
        """
        obj_dict = self.__dict__
        cpp = obj_dict.get("_cpp_component")
        fn = MeshRenderer._cached_set_parameter
        if (
            fn is not None
            and cpp is not None
            and type(cpp) is MeshRenderer._cached_cpp_type
            and not obj_dict.get("_is_destroyed", False)
            and "_native_cleanup_binding" not in obj_dict
        ):
            scene = obj_dict.get("_native_scene")
            scene_fget = BuiltinComponent._cached_scene_structure_fget
            if scene is not None and scene_fget is not None and type(scene) is BuiltinComponent._cached_scene_cls:
                try:
                    if scene_fget(scene) == obj_dict.get("_bound_structure_version"):
                        fn(cpp, name, value, material_slot, persistent, owner)
                        return
                except RuntimeError:
                    self._require_cpp_component()
                    raise
        cpp = self._require_cpp_component()
        cpp_cls = type(cpp)
        if cpp_cls is not MeshRenderer._cached_cpp_type:
            MeshRenderer._cached_cpp_type = cpp_cls
            MeshRenderer._cached_set_parameter = cpp_cls.set_parameter
        MeshRenderer._cached_set_parameter(cpp, name, value, material_slot, persistent, owner)

    def get_parameter(
        self,
        name: str,
        *,
        material_slot: int = 0,
        persistent_only: bool = False,
        owner: str = "",
    ):
        """Return this renderer's override, or ``None`` when it inherits the material.

        With the default empty ``owner``, this reads the effective value after
        runtime writers and persistent scene data are resolved.  A non-empty
        ``owner`` inspects only that runtime writer; it does not fall through
        to another writer or to persistent data.
        """
        cpp = self._require_cpp_component()
        return cpp.get_parameter(name, material_slot, persistent_only, owner)

    def remove_parameter(
        self,
        name: str,
        *,
        material_slot: int = 0,
        persistent: bool = False,
        owner: str = "script",
    ) -> bool:
        """Remove one override without disturbing other parameter writers."""
        cpp = self._require_cpp_component()
        return bool(cpp.remove_parameter(name, material_slot, persistent, owner))

    def clear_parameters(
        self, *, material_slot: int = 0, persistent: bool = False, owner: str = "script"
    ) -> None:
        """Clear one slot's persistent values or one runtime writer.

        Runtime clearing only removes values written by ``owner``.  Other
        systems using the same renderer keep their values.
        """
        cpp = self._require_cpp_component()
        cpp.clear_parameters(material_slot, persistent, owner)

    # ------------------------------------------------------------------
    # Mesh data access (read-only, for AI / CV / inspection)
    # ------------------------------------------------------------------

    def has_inline_mesh(self) -> bool:
        """Check if the renderer has inline mesh data."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.has_inline_mesh()
        return False

    @property
    def has_mesh_asset(self) -> bool:
        """Check if the renderer references an asset-managed mesh."""
        cpp = self._cpp_component
        if cpp is not None:
            return bool(cpp.has_mesh_asset)
        return False

    @property
    def mesh_asset_guid(self) -> str:
        """GUID of the referenced mesh asset, if any."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.mesh_asset_guid
        return ""

    @property
    def mesh_name(self) -> str:
        """Display name of the referenced mesh asset, if any."""
        cpp = self._cpp_component
        if cpp is not None:
            return getattr(cpp, "mesh_name", "")
        return ""

    def get_mesh_asset(self) -> Optional[Mesh]:
        """Return the shared Python Mesh proxy, or None if no mesh is assigned."""
        cpp = self._cpp_component
        if cpp is not None:
            native = cpp.get_mesh_asset()
            return Mesh.from_native(native) if native is not None else None
        return None

    @property
    def mesh(self):
        """The shared public Mesh resource; reading never creates a copy."""
        return self.get_mesh_asset()

    @mesh.setter
    def mesh(self, value) -> None:
        cpp = self._require_cpp_component()
        if value is None:
            cpp.clear_mesh_asset()
            return
        native = getattr(value, "native", value)
        guid = str(getattr(native, "guid", "") or "")
        if not guid:
            raise ValueError("MeshRenderer.mesh requires a registered Mesh resource")
        cpp.set_mesh_asset_guid(guid)

    @property
    def shared_mesh(self):
        """Alias for :attr:`mesh`; use ``mesh.copy()`` for independent data."""
        return self.mesh

    @shared_mesh.setter
    def shared_mesh(self, value) -> None:
        self.mesh = value

    @staticmethod
    def assign_batch(
        renderers,
        mesh_guids,
        material_groups,
        group_indices,
    ) -> None:
        """Batch-assign shared material groups and registered mesh GUIDs across *renderers*.

        Elements of *renderers* may be ``MeshRenderer`` instances or ``GameObject``
        instances (resolving or adding ``MeshRenderer`` natively).
        """
        from infernux.lib import MeshRenderer as _NativeMeshRenderer

        _NativeMeshRenderer._assign_batch(
            renderers,
            mesh_guids,
            material_groups,
            group_indices,
        )

    def get_material_slot_names(self) -> List[str]:
        """Material slot names from the model file (e.g. 'Body', 'Glass')."""
        if self.model_node_missing:
            return []
        mesh = self.get_mesh_asset()
        if mesh is not None:
            names = list(mesh.material_slots)
            cpp = self._cpp_component
            submesh_index = getattr(cpp, "submesh_index", -1) if cpp is not None else -1
            if submesh_index >= 0 and submesh_index < mesh.submesh_count:
                info = mesh.get_submesh(submesh_index)
                slot = int(info.get("material_slot", 0))
                if 0 <= slot < len(names):
                    return [names[slot]]
                sub_name = info.get("name", "")
                return [sub_name] if sub_name else []
            node_group = cpp.model_node_group if cpp is not None else -1
            if node_group >= 0:
                slots = sorted({int(info["material_slot"]) for info in self.get_submesh_infos()})
                return [names[slot] if slot < len(names) else f"Material {slot}" for slot in slots]
            return names
        return []

    def get_submesh_infos(self) -> List[dict]:
        """Get info dicts for each submesh: name, vertex/index counts, material slot."""
        if self.model_node_missing:
            return []
        mesh = self.get_mesh_asset()
        if mesh is None:
            return []
        cpp = self._cpp_component
        submesh_index = getattr(cpp, "submesh_index", -1) if cpp is not None else -1
        if submesh_index >= 0 and submesh_index < mesh.submesh_count:
            return [mesh.get_submesh(submesh_index)]
        result = []
        node_group = cpp.model_node_group if cpp is not None else -1
        for i in range(mesh.submesh_count):
            info = mesh.get_submesh(i)
            if node_group < 0 or int(info["node_group"]) == node_group:
                result.append(info)
        return result

    @property
    def vertex_count(self) -> int:
        """Number of vertices in inline mesh (0 if using resource mesh)."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.vertex_count
        return 0

    @property
    def index_count(self) -> int:
        """Number of indices in inline mesh (0 if using resource mesh)."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.index_count
        return 0

    @property
    def inline_mesh_version(self) -> int:
        """Monotonic generation used to publish inline geometry."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.inline_mesh_version
        return 0

    def get_positions(self) -> List[Tuple[float, float, float]]:
        """Get all vertex positions as (x, y, z) tuples."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.get_positions()
        return []

    def get_normals(self) -> List[Tuple[float, float, float]]:
        """Get all vertex normals as (x, y, z) tuples."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.get_normals()
        return []

    def get_tangents(self) -> List[Tuple[float, float, float, float]]:
        """Get all vertex tangent frames as (x, y, z, handedness)."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.get_tangents()
        return []

    def get_uvs(self) -> List[Tuple[float, float]]:
        """Get all vertex UVs as (u, v) tuples."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.get_uvs()
        return []

    def get_indices(self) -> List[int]:
        """Get all indices as a flat list."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.get_indices()
        return []

    def set_inline_mesh_data(
        self, positions, normals, uvs, indices, name: str = "Inline Mesh", tangents=None,
    ) -> None:
        """Replace the mesh from NumPy arrays, copying data into native storage.

        Positions/normals are (N, 3), UVs are (N, 2), and indices are flat.
        Pass normals=None to generate area-weighted vertex normals in native
        code. Pass tangents=None to derive tangent frames from positions,
        normals and UVs. Shared indices are smoothed; duplicated seam vertices
        are not welded. Degenerate/unreferenced vertices receive deterministic
        zero-normal/default-tangent attributes. Explicit attributes are
        preserved.
        Native bindings validate shapes and convert to float32/uint32.
        This replaces the whole mesh; it is not a GPU-resident update API.
        Rendering uploads the new geometry on its next update. Existing
        collision stays unchanged until MeshCollider.recook() is requested.
        """
        self._require_cpp_component().set_inline_mesh_data(positions, normals, uvs, indices, name, tangents)

    def recalculate_normals(self) -> None:
        """Rebuild normals on a CPU inline mesh; resident meshes derive them on GPU."""
        self._require_cpp_component().recalculate_normals()

    def recalculate_tangents(self) -> None:
        """Rebuild tangent frames on a CPU inline mesh."""
        self._require_cpp_component().recalculate_tangents()

    def recalculate_bounds(self) -> None:
        """Rebuild local bounds on a CPU inline mesh."""
        self._require_cpp_component().recalculate_bounds()

    def create_vertex_buffer(
        self, *, device: str = "gpu", auto_normals: bool = True,
        auto_tangents: bool = True, capacity: int | None = None,
    ):
        """Create ``inx.buffer`` storage from the current inline mesh.

        The buffer uses the engine's canonical interleaved vertex layout. Its
        first six float columns are position and normal; the remaining columns
        preserve tangent, colour, UV, skin-index bits, and skin weights. Bind
        it with :meth:`set_vertex_buffer` after compute kernels are ready to
        update it in place. By default, kernels that touch this stream trigger
        one GPU normal rebuild at the end of their engine phase. Pass
        ``auto_normals=False`` only when a kernel writes deliberate normals.
        Tangents are rebuilt from the current positions and authored UVs by
        default; disable ``auto_tangents`` when a kernel supplies its own
        tangent frame or the material never consumes one. Derived attributes
        follow the authored index topology, so UV/hard-edge splits stay split.
        ``capacity`` reserves canonical vertex slots without increasing the
        effective draw range.  It must be at least the current vertex count;
        the initial authored stream occupies the prefix and spare slots remain
        zeroed.  No mesh data is read back during rendering.
        """
        if device != "gpu":
            raise ValueError("Mesh vertex buffers must use device='gpu'")
        import numpy as np
        from infernux.compute import buffer, _enable_automatic_mesh_attributes

        cpp = self._require_cpp_component()
        data = np.asarray(cpp.get_vertex_buffer_data(), dtype=np.float32)
        vertex_count = int(data.shape[0])
        if capacity is None:
            capacity = vertex_count
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("Mesh vertex buffer capacity must be an integer")
        if capacity < vertex_count:
            raise ValueError("Mesh vertex buffer capacity cannot be smaller than vertex_count")
        storage = np.zeros((capacity, data.shape[1]), dtype=np.float32)
        storage[:vertex_count] = data
        result = buffer(shape=storage.shape, dtype=np.float32, device="gpu", data=storage)
        if auto_normals or auto_tangents:
            _enable_automatic_mesh_attributes(
                result, data[:, :3], np.asarray(cpp.get_indices(), dtype=np.int32),
                normals=auto_normals, tangents=auto_tangents,
            )
        return result

    def set_pose_buffer(self, source, element=0, *, continuity=0) -> None:
        """Render one element of a resident compute PoseBuffer.

        This changes the visual pose without synchronously reading GPU state
        into Transform. Increment continuity on a teleport to reset motion.
        """
        from infernux.compute import PoseBuffer

        if not isinstance(source, PoseBuffer):
            raise TypeError("MeshRenderer.set_pose_buffer expects compute.PoseBuffer")
        self._require_cpp_component().set_pose_buffer(source._native, element, continuity)

    def clear_pose_buffer(self) -> None:
        """Use the authored Transform again and reset device pose history."""
        self._require_cpp_component().clear_pose_buffer()

    def set_vertex_buffer(self, value, bounds_min, bounds_max, *, space="local") -> None:
        """Render directly from a resident GPU vertex buffer.

        Supply a full canonical allocation, such as :meth:`create_vertex_buffer`
        or a compute result with the same interleaved layout. Local vertices
        use the GameObject Transform. World vertices already contain their final
        position. Bounds use the same coordinate space.
        """
        from infernux.compute import Buffer, _is_tensor
        from infernux.lib import _Infernux

        tb_cls = getattr(_Infernux, "_TensorBuffer", None)
        if _is_tensor(value):
            if value.device != "gpu" or not value.is_contiguous():
                raise TypeError("MeshRenderer.set_vertex_buffer expects a contiguous GPU inx.buffer or nn.Tensor")
            if value._dtype_desc.name != "float32" or value.ndim != 2 or value.shape[1] != 25:
                raise ValueError("MeshRenderer vertex storage must use float32 shape (capacity, 25)")
            if value._storage_offset != 0:
                raise ValueError("MeshRenderer vertex storage must cover the whole GPU allocation")
            value = value.as_buffer(shape=value.shape)
        elif tb_cls is not None and isinstance(value, tb_cls):
            if value.device != "gpu" or value.gpu_buffer is None or not value.is_contiguous:
                raise TypeError("MeshRenderer.set_vertex_buffer expects a contiguous GPU _TensorBuffer")
            if str(value.dtype) != "float32" or len(value.shape) != 2 or value.shape[1] != 25:
                raise ValueError("MeshRenderer vertex storage must use float32 shape (capacity, 25)")
            if int(value.effective_byte_offset) != 0:
                raise ValueError("MeshRenderer vertex storage must cover the whole GPU allocation")
            value = Buffer._wrap_native(value.gpu_buffer, shape=tuple(value.shape), dtype="float32", device="gpu")
        if not isinstance(value, Buffer) or value.device != "gpu":
            raise TypeError("MeshRenderer.set_vertex_buffer expects a GPU inx.buffer")
        value._require_open()
        if value.dtype != "float32" or len(value.shape) != 2 or value.shape[1] != 25:
            raise ValueError(
                "MeshRenderer vertex storage must use float32 shape (capacity, 25)"
            )
        if value.shape[0] < self.vertex_count:
            raise ValueError(
                "MeshRenderer vertex storage capacity cannot be smaller than vertex_count"
            )
        if space not in {"local", "world"}:
            raise ValueError("MeshRenderer vertex buffer space must be 'local' or 'world'")
        from infernux.math.coerce import coerce_vec3

        if value._byte_offset or value.nbytes != value._native.byte_size:
            raise ValueError("MeshRenderer vertex storage must cover the whole GPU allocation")
        self._require_cpp_component().set_vertex_buffer(
            value._native, coerce_vec3(bounds_min), coerce_vec3(bounds_max), space == "world"
        )


    def clear_vertex_buffer(self) -> None:
        """Return rendering to the authored CPU vertex stream."""
        self._require_cpp_component().clear_vertex_buffer()

    @property
    def vertex_buffer_capacity(self) -> int:
        """Allocated resident vertex slots; zero when no GPU stream is bound."""
        return int(self._require_cpp_component().vertex_buffer_capacity)

    def set_primitive_mesh(self, primitive_type) -> None:
        """Assign one of the built-in primitive meshes."""
        cpp = self._cpp_component
        if cpp is not None:
            cpp.set_primitive_mesh(primitive_type)

    def set_mesh_asset_guid(self, guid: str) -> None:
        """Assign a model/mesh asset by GUID."""
        cpp = self._cpp_component
        if cpp is not None and hasattr(cpp, "set_mesh_asset_guid"):
            cpp.set_mesh_asset_guid(guid or "")

    def set_model_mesh(self, guid: str, node_path: list[str]) -> None:
        """Use one source model node's local mesh, retaining its source identity."""
        self._require_cpp_component().set_model_mesh(guid, node_path)

    @property
    def model_node_path(self) -> list[str]:
        """Source node identity, empty for a whole model or an ordinary mesh."""
        return self._require_cpp_component().model_node_path

    @property
    def model_subresource_id(self) -> str:
        """Stable imported subresource identity, when this is a model node."""
        return self._require_cpp_component().model_subresource_id

    @property
    def model_node_missing(self) -> bool:
        """Whether the model node reference currently has no imported geometry."""
        return self._cpp_component is not None and self._cpp_component.model_node_missing

    def clear_mesh_asset(self) -> None:
        """Clear the assigned asset mesh."""
        cpp = self._cpp_component
        if cpp is not None and hasattr(cpp, "clear_mesh_asset"):
            cpp.clear_mesh_asset()

    def serialize(self) -> str:
        """Serialize MeshRenderer to JSON string (delegates to C++)."""
        cpp = self._cpp_component
        if cpp is not None:
            return cpp.serialize()
        return "{}"
