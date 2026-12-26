"""Public, versioned Mesh resource.

``Mesh`` is the scripting surface over the engine's canonical ``InxMesh``
resource. Imported and runtime-created meshes use the same AssetRegistry
identity, publication, sharing, and renderer invalidation path.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

from infernux.lib import AssetRegistry, InxMesh
from infernux.core._resource_proxy import ResourceProxy


class Mesh(ResourceProxy):
    """A shared Mesh resource with explicit copy and mutation semantics."""

    def __init__(self, native: InxMesh):
        if native is None:
            raise ValueError("Cannot wrap a None InxMesh")
        self._native = native

    @staticmethod
    def create(name: str = "Mesh") -> "Mesh":
        """Create an empty transient Mesh in the authoritative registry."""
        return Mesh(AssetRegistry.instance().create_runtime_mesh(name))

    @staticmethod
    def from_data(
        positions: Any,
        indices: Any,
        *,
        normals: Any = None,
        uvs: Any = None,
        tangents: Any = None,
        colors: Any = None,
        submeshes: Optional[Iterable[Mapping[str, Any]]] = None,
        material_slots: Sequence[str] = (),
        name: str = "Mesh",
    ) -> "Mesh":
        """Create and populate a transient Mesh from NumPy-compatible arrays."""
        native = AssetRegistry.instance().create_runtime_mesh_from_data(
            name,
            positions,
            indices,
            normals,
            uvs,
            tangents,
            colors,
            None if submeshes is None else list(submeshes),
            list(material_slots),
        )
        return Mesh(native)

    @staticmethod
    def from_data_batch(specs: Iterable[Mapping[str, Any]]) -> list["Mesh"]:
        """Create and populate a batch of transient Meshes with parallel geometry derivation.

        Each mapping in *specs* accepts ``indices`` together with either
        ``positions`` (or ``interleaved_vertices`` shaped ``(N, 8)`` containing
        ``[x, y, z, nx, ny, nz, u, v]``), and optional ``normals``, ``uvs``,
        ``tangents``, ``colors``, ``submeshes``, ``material_slots``, ``name``.
        """
        natives = AssetRegistry.instance().create_runtime_meshes_from_data(
            [spec if isinstance(spec, dict) else dict(spec) for spec in specs]
        )
        return [Mesh(native) for native in natives]

    @staticmethod
    def destroy_batch(meshes: Iterable[Mesh | str]) -> None:
        """Destroy a batch of transient Meshes in one native call."""
        guids = [m if isinstance(m, str) else m.guid for m in meshes]
        if guids:
            AssetRegistry.instance().destroy_runtime_meshes(guids)

    @staticmethod
    def load(path: str) -> Optional["Mesh"]:
        """Load the registered Mesh at *path*, sharing its live asset identity."""
        native = AssetRegistry.instance().load_mesh(path)
        return Mesh(native) if native is not None else None

    @staticmethod
    def load_guid(guid: str) -> Optional["Mesh"]:
        """Load a Mesh by GUID, sharing its live asset identity."""
        native = AssetRegistry.instance().load_mesh_by_guid(guid)
        return Mesh(native) if native is not None else None

    @staticmethod
    def from_native(native: InxMesh) -> "Mesh":
        return Mesh(native)

    @property
    def native(self) -> InxMesh:
        return self._native

    @property
    def name(self) -> str:
        return self._native.name

    @property
    def guid(self) -> str:
        return self._native.guid

    @property
    def file_path(self) -> str:
        return self._native.file_path

    @property
    def generation(self) -> int:
        return int(self._native.generation)

    @property
    def vertex_count(self) -> int:
        return int(self._native.vertex_count)

    @property
    def index_count(self) -> int:
        return int(self._native.index_count)

    @property
    def is_readable(self) -> bool:
        """Whether CPU vertex/index access was enabled by the Model Importer."""
        return bool(self._native.is_readable)

    @property
    def has_cpu_geometry(self) -> bool:
        """Whether CPU streams are resident; false is valid after Player GPU publication."""
        return bool(self._native.has_cpu_geometry)

    @property
    def submesh_count(self) -> int:
        return int(self._native.submesh_count)

    @property
    def morph_target_names(self) -> tuple[str, ...]:
        """Blend-shape targets imported with this mesh in stable source order."""
        return tuple(self._native.morph_target_names)

    def get_morph_target(self, index: int) -> dict[str, Any]:
        """Return independent NumPy copies of one imported blend-shape target."""
        return dict(self._native.get_morph_target_data(index))

    @property
    def material_slots(self) -> tuple[str, ...]:
        return tuple(self._native.material_slot_names)

    @property
    def model_nodes(self) -> tuple[dict[str, Any], ...]:
        """Copy the imported source hierarchy, including transform-only nodes.

        Each record contains name, parent_index (-1 for a root), node_group
        (-1 without geometry), and a row-major 4x4 local_matrix. Indices belong
        to this import, not persistent asset identities. Current vertex_buffer
        positions are already in model space: do not apply these matrices to
        them again. Procedural meshes without source hierarchy return ().
        """
        return tuple(self._native.get_model_nodes())

    @property
    def bounds(self) -> tuple[float, float, float, float, float, float]:
        return tuple(self._native.get_bounds())

    @property
    def vertex_buffer(self) -> dict[str, Any]:
        """Return independent NumPy copies of all CPU-readable vertex streams."""
        return dict(self._native.get_vertex_data())

    @property
    def index_buffer(self) -> Any:
        """Return an independent uint32 NumPy copy of the triangle indices."""
        return self._native.get_index_data()

    def get_submesh(self, index: int) -> dict[str, Any]:
        return dict(self._native.get_submesh_info(index))

    def copy(self, name: str = "") -> "Mesh":
        """Create an independently versioned copy; reading never clones implicitly."""
        return Mesh(AssetRegistry.instance().copy_mesh(self.guid, name))

    def destroy(self) -> None:
        """Destroy a transient Mesh and invalidate every renderer using it."""
        AssetRegistry.instance().destroy_runtime_mesh(self.guid)

    def set_data(
        self,
        positions: Any,
        indices: Any,
        *,
        normals: Any = None,
        uvs: Any = None,
        tangents: Any = None,
        colors: Any = None,
        submeshes: Optional[Iterable[Mapping[str, Any]]] = None,
        material_slots: Sequence[str] = (),
    ) -> None:
        """Atomically replace geometry, topology, submeshes, and material slots.

        Positions/normals/colors use ``(N, 3)``, UVs use ``(N, 2)``, tangents
        use ``(N, 4)``, and indices are a flat uint32-compatible array. Omitted
        normals and tangents are derived once during publication. The registry
        copies all inputs; later caller mutations do not affect the Mesh.
        """
        AssetRegistry.instance().set_mesh_data(
            self.guid,
            positions,
            indices,
            normals,
            uvs,
            tangents,
            colors,
            None if submeshes is None else list(submeshes),
            list(material_slots),
        )

    def update_vertices(
        self,
        first: int,
        *,
        positions: Any = None,
        normals: Any = None,
        uvs: Any = None,
        tangents: Any = None,
        colors: Any = None,
    ) -> None:
        """Atomically update equal-length vertex-stream ranges in place.

        Unspecified streams are preserved. Position edits do not silently
        rebuild normals/tangents or collider shapes; request those operations
        explicitly when needed.
        """
        AssetRegistry.instance().update_mesh_vertices(
            self.guid, first, positions, normals, uvs, tangents, colors
        )

    def recalculate_normals(self) -> None:
        AssetRegistry.instance().recalculate_mesh_normals(self.guid)

    def recalculate_tangents(self) -> None:
        AssetRegistry.instance().recalculate_mesh_tangents(self.guid)

    def serialize_source(self) -> bytes:
        """Encode the Mesh in Infernux's authoring format without writing a file."""
        return self._native.serialize_source()

    def __repr__(self) -> str:
        return (
            f"Mesh(name={self.name!r}, vertices={self.vertex_count}, "
            f"indices={self.index_count}, guid={self.guid!r})"
        )
