"""
Material wrapper.

Wraps the C++ InxMaterial with context manager support, property caching,
and a clean scripting API.

Usage::

    # Create via factory
    mat = Material.create_lit("MyPBR")
    mat.set_color("base_color", 1.0, 0.5, 0.0)
    mat.set_float("metallic", 0.9)
    mat.set_float("smoothness", 0.9)

    # Context manager for scoped lifecycle
    with Material.create_lit("Temp") as mat:
        mat.set_float("smoothness", 0.5)
        renderer.material = mat
    # mat is disposed on exit

    # Load from file
    mat = Material.load("materials/gold.mat")

    # Assign to a MeshRenderer
    mesh_renderer.material = mat
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional, Tuple

from infernux.lib import InxMaterial
from infernux.core._resource_proxy import ResourceProxy

if TYPE_CHECKING:
    from infernux.compute import Buffer

_EMBEDDED_MODEL_MAT_TOKEN = "::submat:"

# ── Vulkan blend factor constants (VkBlendFactor) ──
_VK_BLEND_SRC_ALPHA: int = 6
_VK_BLEND_ONE_MINUS_SRC_ALPHA: int = 7
_VK_BLEND_OP_ADD: int = 0

# ── Render queue constants ──
_RENDER_QUEUE_OPAQUE: int = 2000
_RENDER_QUEUE_TRANSPARENT: int = 3000

# ── Default alpha clip threshold ──
_DEFAULT_ALPHA_CLIP_THRESHOLD: float = 0.5

_RENDER_STATE_OVERRIDE_BY_FIELD = {
    "cullMode": "CULL_MODE",
    "depthWriteEnable": "DEPTH_WRITE",
    "depthTestEnable": "DEPTH_TEST",
    "depthCompareOp": "DEPTH_COMPARE_OP",
    "blendEnable": "BLEND_ENABLE",
    "srcColorBlendFactor": "BLEND_MODE",
    "dstColorBlendFactor": "BLEND_MODE",
    "colorBlendOp": "BLEND_MODE",
    "srcAlphaBlendFactor": "BLEND_MODE",
    "dstAlphaBlendFactor": "BLEND_MODE",
    "alphaBlendOp": "BLEND_MODE",
    "renderQueue": "RENDER_QUEUE",
    "alphaClipEnabled": "ALPHA_CLIP",
    "alphaClipThreshold": "ALPHA_CLIP",
}


def with_authored_render_state(document: dict, fields, *, whole_state: bool = False) -> dict:
    """Translate authored render-state fields to the material's inheritance mask."""
    from infernux.lib import RenderStateOverride

    names = {_RENDER_STATE_OVERRIDE_BY_FIELD[field] for field in fields if field in _RENDER_STATE_OVERRIDE_BY_FIELD}
    if whole_state:
        names = set(_RENDER_STATE_OVERRIDE_BY_FIELD.values()) | {"SURFACE_TYPE"}
    if not names:
        return document
    overrides = int(document.get("renderStateOverrides", 0))
    for name in names:
        overrides |= int(getattr(RenderStateOverride, name))
    return {**document, "renderStateOverrides": overrides}


class Material(ResourceProxy):
    """Pythonic wrapper around C++ InxMaterial.

    Provides:
    - Context manager for scoped lifecycle
    - Clean property setters/getters
    - Factory methods for common material workflows
    - Serialization to/from dict
    """

    # Minimum interval (seconds) between disk writes for the same material.
    _AUTOSAVE_MIN_INTERVAL: float = 0.5

    # Class-level set of Material instances with pending throttled saves.
    _pending_saves: dict[int, "Material"] = {}

    # When True, auto-save is suppressed (e.g. during Play mode).
    # Runtime material changes should be transient like Unity.
    _suppress_auto_save: bool = False

    def __init__(self, native: "InxMaterial"):
        """Wrap an existing native InxMaterial.

        Prefer using factory methods (create_lit, create_unlit, load) instead.
        """
        if native is None:
            raise ValueError("Cannot wrap a None InxMaterial")
        if "_disposed" in self.__dict__:
            return
        self._native = native
        self._disposed = False
        self._last_save_time: float = 0.0
        self._save_pending: bool = False
        self._save_error_reported: bool = False
        self._preview_active = False
        self._end_preview = None

    # ==========================================================================
    # Factory Methods
    # ==========================================================================

    @staticmethod
    def property_to_id(name: str) -> int:
        """Return the same process-local property ID as Shader.property_to_id."""
        return InxMaterial.property_to_id(name)

    @staticmethod
    def property_name(name_or_id: str | int) -> str:
        """Resolve a registered ID at setup; unknown IDs raise KeyError."""
        return InxMaterial.property_name(name_or_id)

    @staticmethod
    def create_lit(name: str = "New Material") -> "Material":
        """Create a new PBR lit material (default_lit shader)."""
        native = InxMaterial.create_default_lit()
        if name != "New Material":
            native.name = name
        return Material(native)

    @staticmethod
    def create_unlit(name: str = "Unlit Material") -> "Material":
        """Create a new unlit material (default_unlit shader)."""
        native = InxMaterial.create_default_unlit()
        if name != "Unlit Material":
            native.name = name
        return Material(native)

    @staticmethod
    def from_shader(asset: str, name: str = "New Material") -> "Material":
        """Create a material from an imported ``*.frag.py`` path or GUID.

        Mesh materials start with the standard vertex stage and can select
        their stages independently. UI and particles use their producer's
        geometry. Both keep the same logical material fields.
        This prepares an asset; it does not create a device pipeline.
        """
        from infernux.core.shader import Shader

        _, _, guid = Shader._author_source(asset)
        if not guid:
            raise FileNotFoundError(f"Shader author is not imported: {asset}")
        return Material(InxMaterial.from_shader(guid, name))

    @staticmethod
    def from_native(native: "InxMaterial | Material") -> "Material":
        """Return the canonical proxy for a native or public material."""
        if isinstance(native, Material):
            native = native.native
        return Material(native)

    def to_dict(self) -> dict:
        """Return the material document without encoding JSON text."""
        return self._native.serialize_document()

    def serialize_document(self) -> dict:
        """Return the canonical editor document for this material."""
        return self.to_dict()

    def apply_dict(self, document: dict) -> bool:
        """Apply a live edit and claim the render-state fields it changes."""
        state = document.get("renderState")
        if isinstance(state, dict):
            previous = self.serialize_document()
            old_overrides = previous.get("renderStateOverrides", 0)
            if (document.get("renderStateOverrides", old_overrides) == old_overrides
                    and document.get("shaders") == previous.get("shaders")):
                old_state = previous.get("renderState", {})
                changed = (field for field, value in state.items() if old_state.get(field) != value)
                if old_overrides and "renderStateOverrides" not in document:
                    document = {**document, "renderStateOverrides": old_overrides}
                document = with_authored_render_state(document, changed)
        return self.deserialize_document(document)

    def deserialize_document(self, document: dict) -> bool:
        """Apply the canonical editor document transactionally."""
        return bool(self._native.deserialize_document(document))

    @staticmethod
    def _parse_embedded_model_material_path(file_path: str) -> Optional[Tuple[str, int]]:
        if _EMBEDDED_MODEL_MAT_TOKEN not in file_path:
            return None
        base, _, idx_s = file_path.partition(_EMBEDDED_MODEL_MAT_TOKEN)
        if not base or not idx_s:
            return None
        try:
            slot = int(idx_s)
        except ValueError:
            return None
        if slot < 0:
            return None
        return (base, slot)

    @staticmethod
    def _load_embedded_model_material_slot(model_path: str, slot: int, virtual_path: str) -> Optional["Material"]:
        """Use the same source conversion as model rendering and material extraction."""
        from infernux.lib import AssetRegistry

        mesh = AssetRegistry.instance().load_mesh(model_path)
        if mesh is None:
            return None
        if slot >= len(mesh.get_material_slot_data()):
            return None
        native = mesh.create_material_copy(slot)
        native.is_builtin = False
        native.file_path = virtual_path
        return Material.from_native(native)

    @staticmethod
    def load(file_path: str) -> Optional["Material"]:
        """Load a material from a .mat file.

        Uses AssetRegistry.load_material() so the returned instance is the
        same shared object used by the renderer and Inspector.  This ensures
        that property changes via set_color / set_float are immediately
        visible everywhere (Unity-like behaviour).
        """
        embedded = Material._parse_embedded_model_material_path(file_path)
        if embedded:
            model_path, slot = embedded
            return Material._load_embedded_model_material_slot(model_path, slot, file_path)

        from infernux.lib import AssetRegistry

        native = AssetRegistry.instance().load_material(file_path)
        return Material(native) if native is not None else None

    @staticmethod
    def get(name: str) -> Optional["Material"]:
        """Look up a built-in material by name.

        Queries AssetRegistry's builtin material map (keyed by name,
        e.g. 'DefaultLit', 'ErrorMaterial').  Returns None if not found.
        """
        from infernux.lib import AssetRegistry

        native = AssetRegistry.instance().get_builtin_material(name)
        return Material(native) if native is not None else None

    # ==========================================================================
    # Context Manager (scoped lifecycle)
    # ==========================================================================

    def __enter__(self) -> "Material":
        _ = self._native  # A retired proxy cannot enter a new ownership scope.
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.dispose()
        return False

    def dispose(self):
        """Retire this Python proxy and release its native reference.

        Renderers and the asset registry retain their own native ownership.
        A later query creates a live proxy for that resource; this retired
        proxy remains invalid, including through other Python aliases.
        """
        if not self._disposed:
            self._save_pending = False
            Material._pending_saves.pop(id(self), None)
            self._retire_proxy()
            self._disposed = True
            self._native_handle = None

    # ==========================================================================
    # Properties
    # ==========================================================================

    @property
    def _native(self) -> "InxMaterial":
        native = self._native_handle
        if native is None:
            raise ReferenceError("Material has been disposed")
        return native

    @_native.setter
    def _native(self, value):
        self._native_handle = value

    @property
    def native(self) -> "InxMaterial":
        """Access the underlying C++ InxMaterial (for passing to C++ APIs)."""
        return self._native

    @property
    def file_path(self) -> str:
        """The registered source path, or an empty string for a transient material."""
        return self._native.file_path

    @property
    def name(self) -> str:
        return self._native.name

    @name.setter
    def name(self, value: str):
        self._native.name = value

    @property
    def guid(self) -> str:
        return self._native.guid

    @property
    def render_queue(self) -> int:
        return self._native.get_render_queue()

    @render_queue.setter
    def render_queue(self, value: int):
        from infernux.lib import RenderStateOverride

        self._native.set_render_queue(value)
        self._native.mark_override(RenderStateOverride.RENDER_QUEUE)

    @property
    def shader_name(self) -> str:
        return self._native.shader_name

    @shader_name.setter
    def shader_name(self, name: str):
        self._native.shader_name = name

    @property
    def vert_shader_name(self) -> str:
        return self._native.vert_shader_name

    @vert_shader_name.setter
    def vert_shader_name(self, name: str):
        self._native.vert_shader_name = name

    @property
    def frag_shader_name(self) -> str:
        return self._native.frag_shader_name

    @frag_shader_name.setter
    def frag_shader_name(self, name: str):
        self._native.frag_shader_name = name

    def set_shader(self, shader_name: str):
        """Set the material's shader by name (sets both vert and frag)."""
        self._native.set_shader(shader_name)

    @property
    def is_builtin(self) -> bool:
        return self._native.is_builtin

    # ==========================================================================
    # Render State Convenience Properties
    # ==========================================================================

    def _commit_render_state(self, state, *override_names: str) -> None:
        """Write back a mutated RenderState, claiming only the given overrides.

        The native set_render_state marks *every* field as authored (a full
        explicit assignment). A single-field Inspector/Python edit must only
        claim its own field so the untouched ones keep following the shader's
        annotation defaults, so restore the previous override mask and add
        just the edited bits.
        """
        from infernux.lib import RenderStateOverride
        overrides = self._native.render_state_overrides
        self._native.set_render_state(state)
        for name in override_names:
            overrides |= int(getattr(RenderStateOverride, name))
        self._native.render_state_overrides = overrides

    def _set_render_state_field(self, field: str, value, override_name: str) -> None:
        """Set one render-state field, commit it back, and mark the override."""
        state = self._native.get_render_state()
        setattr(state, field, value)
        self._commit_render_state(state, override_name)

    @property
    def render_state_overrides(self) -> int:
        """Bitmask of user-overridden RenderState fields."""
        return self._native.render_state_overrides

    @render_state_overrides.setter
    def render_state_overrides(self, value: int):
        self._native.render_state_overrides = value

    @property
    def cull_mode(self) -> int:
        """VkCullModeFlags: 0=None, 1=Front, 2=Back."""
        return self._native.get_render_state().cull_mode

    @cull_mode.setter
    def cull_mode(self, value: int):
        self._set_render_state_field("cull_mode", value, "CULL_MODE")

    @property
    def depth_write_enable(self) -> bool:
        return self._native.get_render_state().depth_write_enable

    @depth_write_enable.setter
    def depth_write_enable(self, value: bool):
        self._set_render_state_field("depth_write_enable", value, "DEPTH_WRITE")

    @property
    def depth_test_enable(self) -> bool:
        return self._native.get_render_state().depth_test_enable

    @depth_test_enable.setter
    def depth_test_enable(self, value: bool):
        self._set_render_state_field("depth_test_enable", value, "DEPTH_TEST")

    @property
    def depth_compare_op(self) -> int:
        """VkCompareOp: 0=Never, 1=Less, 2=Equal, 3=LessOrEqual, etc."""
        return self._native.get_render_state().depth_compare_op

    @depth_compare_op.setter
    def depth_compare_op(self, value: int):
        self._set_render_state_field("depth_compare_op", value, "DEPTH_COMPARE_OP")

    @property
    def blend_enable(self) -> bool:
        return self._native.get_render_state().blend_enable

    @blend_enable.setter
    def blend_enable(self, value: bool):
        self._set_render_state_field("blend_enable", value, "BLEND_ENABLE")

    @property
    def surface_type(self) -> str:
        """'opaque' or 'transparent' (derived from blend_enable)."""
        return "transparent" if self.blend_enable else "opaque"

    @surface_type.setter
    def surface_type(self, value: str):
        state = self._native.get_render_state()
        if value == "transparent":
            state.blend_enable = True
            state.src_color_blend_factor = _VK_BLEND_SRC_ALPHA
            state.dst_color_blend_factor = _VK_BLEND_ONE_MINUS_SRC_ALPHA
            state.color_blend_op = _VK_BLEND_OP_ADD
            state.depth_write_enable = False
            state.render_queue = _RENDER_QUEUE_TRANSPARENT
        else:
            state.blend_enable = False
            state.depth_write_enable = True
            state.render_queue = _RENDER_QUEUE_OPAQUE
        self._commit_render_state(
            state, "SURFACE_TYPE", "BLEND_ENABLE", "BLEND_MODE", "DEPTH_WRITE", "RENDER_QUEUE"
        )
        # Older tooling could accidentally create shader properties with the
        # same names as render-state fields. Keep a single source of truth.
        self._native.remove_property("blend_enable")
        self._native.remove_property("depth_write_enable")

    @property
    def alpha_clip_enabled(self) -> bool:
        """Whether alpha clipping is enabled."""
        return self._native.get_render_state().alpha_clip_enabled

    @alpha_clip_enabled.setter
    def alpha_clip_enabled(self, value: bool):
        state = self._native.get_render_state()
        state.alpha_clip_enabled = value
        if value and state.alpha_clip_threshold <= 0.0:
            state.alpha_clip_threshold = _DEFAULT_ALPHA_CLIP_THRESHOLD
        self._commit_render_state(state, "ALPHA_CLIP")
        self._native.sync_alpha_clip_property()

    @property
    def alpha_clip_threshold(self) -> float:
        """Alpha clip threshold (0.0–1.0)."""
        return self._native.get_render_state().alpha_clip_threshold

    @alpha_clip_threshold.setter
    def alpha_clip_threshold(self, value: float):
        state = self._native.get_render_state()
        state.alpha_clip_threshold = max(0.0, min(1.0, value))
        state.alpha_clip_enabled = True
        self._commit_render_state(state, "ALPHA_CLIP")
        self._native.sync_alpha_clip_property()

    # ==========================================================================
    # Auto-save (Unity-like dirty-flag persistence)
    # ==========================================================================

    def _auto_save(self):
        """Auto-save material to its .mat file after property changes.

        Only authoring changes persist; Player and Play changes stay in memory.
        Saves are throttled so that
        rapid-fire changes (e.g. every-frame set_texture) don't hammer
        the file system — pending writes are flushed via flush().
        """
        if self._preview_active or Material._suppress_auto_save or self._cannot_persist():
            return

        file_path = getattr(self._native, "file_path", None)
        if not file_path:
            return

        now = time.monotonic()
        if now - self._last_save_time < self._AUTOSAVE_MIN_INTERVAL:
            self._save_pending = True
            Material._pending_saves[id(self)] = self
            return

        self._flush_save()

    def _flush_save(self):
        """Submit an asynchronous DocumentStore write via AssetManager when available."""
        if self._preview_active or (
            callable(getattr(self._native, "has_preview_overlay", None))
            and self._native.has_preview_overlay()
        ):
            return
        if Material._suppress_auto_save or self._cannot_persist():
            self._save_pending = False
            Material._pending_saves.pop(id(self), None)
            return
        file_path = getattr(self._native, "file_path", None)
        if not file_path or "::submat:" in file_path:
            return
        try:
            from infernux.engine.play_mode import PlayModeManager, PlayModeState

            pm = PlayModeManager.instance()
            if pm is not None and pm.state is not PlayModeState.EDIT:
                self._save_pending = False
                Material._pending_saves.pop(id(self), None)
                return
        except ImportError:
            pass

        self._last_save_time = time.monotonic()
        try:
            # If DocumentRegistry owns a formal MATERIAL document for this asset,
            # mark it dirty and schedule its debounced DocumentStore save rather than
            # scheduling a second write outside DocumentStore.
            guid = str(getattr(self._native, "guid", "") or "").strip()
            if guid:
                try:
                    from infernux.engine.interaction import DocumentKey, DocumentKind, DocumentRegistry

                    doc_reg = DocumentRegistry._instance
                    if doc_reg is not None:
                        doc = doc_reg.get_by_key(DocumentKey.asset(DocumentKind.MATERIAL, guid))
                        if doc is not None and doc.controller is not None:
                            doc_reg.mark_changed(doc.document_id, view_id="runtime_material_api")
                            if hasattr(doc.controller, "schedule_autosave"):
                                doc.controller.schedule_autosave()
                            self._save_error_reported = False
                            self._save_pending = False
                            Material._pending_saves.pop(id(self), None)
                            return
                except Exception as exc:
                    from infernux.debug import Debug

                    Debug.log_suppressed("Material._flush_pending_save.doc_registry", exc)

            from infernux.core.assets import AssetManager
            from infernux.engine.interaction.material_authoring import dump_material_document

            if AssetManager._asset_database is not None:
                ser_doc = getattr(
                    self._native, "serialize_authoring_document", None
                ) or getattr(self._native, "serialize_document", None)
                doc = ser_doc() if callable(ser_doc) else None
                snapshot = dump_material_document(doc) if isinstance(doc, dict) else (self._native.serialize() + "\n")
                AssetManager.set_material_save_snapshot(file_path, snapshot)
                ticket = AssetManager._save_material_resource(self._native, file_path)
                if ticket is not False:
                    self._save_error_reported = False
                    self._save_pending = False
                    Material._pending_saves.pop(id(self), None)
                    return

            ok = self._native.save()
            if ok:
                self._save_error_reported = False
                self._save_pending = False
                Material._pending_saves.pop(id(self), None)
            else:
                self._save_pending = True
                Material._pending_saves[id(self)] = self
                from infernux.debug import Debug
                if not self._save_error_reported:
                    Debug.log_warning(
                        f"Material._auto_save: save() returned False for '{self.name}' "
                        f"(path={file_path})"
                    )
                    self._save_error_reported = True
        except Exception as e:
            self._save_pending = True
            Material._pending_saves[id(self)] = self
            from infernux.debug import Debug
            if not self._save_error_reported:
                Debug.log_warning(f"Material._auto_save: exception for '{self.name}': {e}")
                self._save_error_reported = True

    def _cannot_persist(self) -> bool:
        """Return whether this wrapper no longer owns a writable material."""
        from infernux.application import Application

        if Application.is_player():
            return True
        if self._disposed or self._native is None:
            return True
        try:
            return bool(self._native.is_deleted())
        except RuntimeError:
            return True

    def flush(self):
        """Force-write any pending changes to disk."""
        if self._save_pending:
            self._flush_save()

    @staticmethod
    def flush_all_pending():
        """Flush all materials that have throttled pending saves.

        Called by the engine at end-of-frame to ensure changes persist
        without blocking every property setter with synchronous I/O.
        """
        now = time.monotonic()
        for mat in list(Material._pending_saves.values()):
            if now - mat._last_save_time >= mat._AUTOSAVE_MIN_INTERVAL:
                mat._flush_save()

    # ==========================================================================
    # Shader Property Setters (Unity-compatible naming)
    # ==========================================================================

    def set_float(self, name: str | int, value: float):
        """Set a float shader property."""
        self._native.set_float(name, value)
        self._auto_save()

    def set_int(self, name: str | int, value: int):
        """Set an integer shader property."""
        self._native.set_int(name, value)
        self._auto_save()

    def set_color(self, name: str | int, r: float, g: float, b: float, a: float = 1.0):
        """Set a color shader property (RGBA)."""
        self._native.set_color(name, (r, g, b, a))
        self._auto_save()

    def set_vector2(self, name: str | int, x: float, y: float):
        """Set a vec2 shader property."""
        self._native.set_vector2(name, (x, y))
        self._auto_save()

    def set_vector3(self, name: str | int, x: float, y: float, z: float):
        """Set a vec3 shader property."""
        self._native.set_vector3(name, (x, y, z))
        self._auto_save()

    def set_vector4(self, name: str | int, x: float, y: float, z: float, w: float):
        """Set a vec4 shader property."""
        self._native.set_vector4(name, (x, y, z, w))
        self._auto_save()

    def _texture_transform(self, name: str | int):
        if isinstance(name, int):
            name = InxMaterial.property_name(name)
        if not isinstance(name, str) or not name:
            raise TypeError("texture property name must be a nonempty string")
        if not self.has_property(name):
            raise ValueError(f"material has no texture property {name!r}")
        texture = self._native.get_property(name)
        if texture is not None and not isinstance(texture, str):
            raise TypeError(f"material property {name!r} is not a texture")
        transform = self._native.get_property(name + "_st")
        return (1.0, 1.0, 0.0, 0.0) if transform is None else tuple(transform)

    def get_texture_offset(self, name: str | int):
        """Texture offset stored in the companion ``<name>_st.zw`` uniform."""
        from infernux.math import Vector2
        return Vector2(*self._texture_transform(name)[2:])

    def set_texture_offset(self, name: str | int, offset) -> None:
        """Set UV offset without overwriting independently animated tiling."""
        import math
        if isinstance(name, int):
            name = InxMaterial.property_name(name)
        offset = tuple(offset)
        if len(offset) != 2 or not all(math.isfinite(x) for x in offset):
            raise ValueError("texture offset requires two finite numbers")
        transform = self._texture_transform(name)
        self.set_vector4(name + "_st", *transform[:2], *offset)

    def get_texture_scale(self, name: str | int):
        """Texture tiling stored in the companion ``<name>_st.xy`` uniform."""
        from infernux.math import Vector2
        return Vector2(*self._texture_transform(name)[:2])

    def set_texture_scale(self, name: str | int, scale) -> None:
        """Set UV tiling without overwriting independently animated offset."""
        import math
        if isinstance(name, int):
            name = InxMaterial.property_name(name)
        scale = tuple(scale)
        if len(scale) != 2 or not all(math.isfinite(x) for x in scale):
            raise ValueError("texture scale requires two finite numbers")
        transform = self._texture_transform(name)
        self.set_vector4(name + "_st", *scale, *transform[2:])

    def set_texture_guid(self, name: str | int, texture_guid: str):
        """Set a texture shader property by asset GUID."""
        self._native.set_texture_guid(name, texture_guid)
        self._auto_save()

    def set_bool(self, name: str | int, value: bool) -> None:
        """Set a declared boolean shader property."""
        self._native.set_bool(name, value)
        self._auto_save()

    def set_uint(self, name: str | int, value: int) -> None:
        """Set an unsigned 32-bit shader property."""
        self._native.set_uint(name, value)
        self._auto_save()

    def set_matrix(self, name: str | int, value):
        """Set a (3,3) or (4,4) matrix indexed [row, column].

        Camera matrices can be passed directly, with no transpose or flatten.
        """
        self._native.set_matrix(name, value)
        self._auto_save()

    def set_param(self, name: str | int, value):
        """Set a non-texture property using its declared shader type.

        Examples:
            material.set_param("metallic", 0.9)
            material.set_param("base_color", (1.0, 0.5, 0.2, 1.0))
            material.set_param("tiling", (2.0, 2.0))
        """
        self._native.set_param(name, value)
        self._auto_save()

    def set_buffer(self, name: str, buffer: Buffer | None) -> None:
        """Bind a GPU Buffer, Tensor, or TensorBuffer to a shader material field."""
        if buffer is None:
            self._native.set_buffer(name, None)
            return
        from infernux.compute import Buffer
        from infernux.lib import _Infernux
        from infernux.nn._tensor import Tensor

        if isinstance(buffer, Tensor):
            if buffer.device != "gpu" or not buffer.is_contiguous():
                raise TypeError("Material buffers require a contiguous GPU Tensor or Buffer")
            raw_buf = buffer._data
            if raw_buf._native is None:
                raise TypeError("Material buffers require an open GPU Buffer or Tensor")
            aligned_bytes = max(4, ((int(buffer.nbytes) + 3) // 4) * 4) if buffer.numel() > 0 else int(raw_buf.nbytes)
            if buffer._storage_offset != 0 or raw_buf._byte_offset != 0 or aligned_bytes != int(raw_buf._native.byte_size):
                raise ValueError("Material buffers require the whole typed allocation")
            self._native.set_buffer(name, raw_buf._native)
            return
        tb_cls = getattr(_Infernux, "_TensorBuffer", None)
        if tb_cls is not None and isinstance(buffer, tb_cls):
            backing = buffer.gpu_buffer
            if backing is None or not buffer.is_contiguous:
                raise TypeError("Material buffers require a contiguous GPU TensorBuffer")
            aligned_bytes = max(4, ((int(buffer.nbytes) + 3) // 4) * 4) if int(buffer.numel) > 0 else int(backing.byte_size)
            if int(buffer.effective_byte_offset) != 0 or aligned_bytes != int(backing.byte_size):
                raise ValueError("Material buffers require the whole typed allocation")
            self._native.set_buffer(name, backing)
            return
        if not isinstance(buffer, Buffer) or buffer.device != "gpu" or buffer._native is None:
            raise TypeError("Material buffers require an open GPU Buffer or Tensor")
        if buffer._byte_offset or buffer.nbytes != buffer._native.byte_size:
            raise ValueError("Material buffers require the whole typed allocation")
        self._native.set_buffer(name, buffer._native)

    def set_texture(self, name: str | int, value):
        """Bind a RenderTexture, texture asset, builtin token, or None.

        Supported values:
            - ``None``: clears the texture
            - texture asset GUID string or builtin texture token
            - object with a non-empty ``guid``
            - imported ``RenderTexture``: saved by GUID like a texture asset
            - runtime-created ``RenderTexture``: unsaved override of the asset slot
        """
        from .render_texture import RenderTexture
        if isinstance(value, RenderTexture):
            if value.guid:
                self.set_texture_guid(name, value.guid)
            else:
                self._native._set_render_texture(name, value._native)
            return
        self._native.set_texture(name, value)
        self._auto_save()

    def clear_texture(self, name: str | int):
        """Clear a texture shader property (remove texture reference)."""
        self._native.clear_texture(name)
        self._auto_save()

    def remove_property(self, name: str | int) -> bool:
        """Remove a shader property and any asset dependency it owns."""
        removed = bool(self._native.remove_property(name))
        if removed:
            self._auto_save()
        return removed

    # ==========================================================================
    # Shader Property Getters
    # ==========================================================================

    def get_float(self, name: str | int) -> float:
        """Read a declared float field; missing or mismatched fields raise."""
        return self._native.get_float(name)

    def get_bool(self, name: str | int) -> bool:
        """Read a declared boolean shader property."""
        return self._native.get_bool(name)

    def get_uint(self, name: str | int) -> int:
        """Read an unsigned 32-bit shader property without signed conversion."""
        return self._native.get_uint(name)

    def get_int(self, name: str | int) -> int:
        """Read a declared integer field without truncating a float field."""
        return self._native.get_int(name)

    def get_color(self, name: str | int) -> Tuple[float, float, float, float]:
        """Get a color shader property as (r, g, b, a)."""
        val = self._native.get_color(name)
        return (val.x, val.y, val.z, val.w)

    def get_vector2(self, name: str | int) -> Tuple[float, float]:
        """Get a vec2 shader property."""
        val = self._native.get_vector2(name)
        return (val.x, val.y)

    def get_vector3(self, name: str | int) -> Tuple[float, float, float]:
        """Get a vec3 shader property."""
        val = self._native.get_vector3(name)
        return (val.x, val.y, val.z)

    def get_vector4(self, name: str | int) -> Tuple[float, float, float, float]:
        """Get a vec4 shader property."""
        val = self._native.get_vector4(name)
        return (val.x, val.y, val.z, val.w)

    def get_texture(self, name: str | int) -> Optional[str]:
        """Get a texture shader property GUID (or None if not set)."""
        return self._native.get_texture(name) or None

    def get_matrix(self, name: str | int):
        """Read a mat3 or mat4 array indexed [row, column]."""
        return self._native.get_matrix(name)

    def has_property(self, name: str | int) -> bool:
        """Check if the material has a property with the given name."""
        return self._native.has_property(name)

    def get_property(self, name: str | int):
        """Read a logical value, with vectors as tuples and matrices as row lists.

        The value can be passed directly to set_param. Missing names return None.
        """
        return self._native.get_property(name)

    def get_all_properties(self) -> dict:
        """Read named logical values using the same shapes as get_property."""
        return self._native.get_all_properties()

    def save(self, file_path: str) -> bool:
        """Save material to a .mat file."""
        if self._end_preview is not None:
            self._end_preview()
        try:
            return bool(self._native.save_to(file_path))
        except (OSError, RuntimeError, ValueError):
            return False

    # ==========================================================================
    # Dunder methods
    # ==========================================================================

    def __repr__(self):
        if self._disposed:
            return "<Material (disposed)>"
        return f"Material(name='{self.name}', queue={self.render_queue})"

    def __eq__(self, other):
        if isinstance(other, Material):
            return self is other
        return NotImplemented

    def __hash__(self):
        return object.__hash__(self)

    # ==========================================================================
    # Clone / Instantiate (Unity-style)
    # ==========================================================================

    def clone(self) -> "Material":
        """Create a deep copy of this material (Unity: ``new Material(original)``).

        All properties, shader names, and render state are copied.
        Texture references remain shared (same as Unity).
        The clone is a runtime-only instance with no GUID or file path.
        """
        cloned_native = self._native.clone()
        return Material(cloned_native)
