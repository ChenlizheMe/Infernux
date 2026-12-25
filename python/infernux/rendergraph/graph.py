"""
RenderGraph builder API.

Pure Python graph builder that constructs a RenderGraphDescription.
The description is then sent to C++ for DAG compilation and execution.

Design: builder pattern with a fluent API for straightforward authoring.

    graph = RenderGraph("ForwardPipeline")
    graph.create_texture("color", camera_target=True)
    graph.create_texture("depth", format=Format.D32_SFLOAT, camera_target=True)

    with graph.add_pass("Opaque") as p:
        p.write_color("color")
        p.write_depth("depth")
        p.set_clear(color=(0.1, 0.1, 0.1, 1.0), depth=0.0)
        p.draw_renderers(queue_range=(0, 2500), sort_mode="front_to_back")

    graph.set_output("color")
    desc = graph.build()  # -> RenderGraphDescription (C++ POD)
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from functools import partial
from itertools import count
from operator import index
from typing import Mapping, Optional, Tuple, List, Dict, Sequence
from .renderer_selection import RendererSelection

ShaderParameter = bool | int | float | Sequence[float] | Sequence[Sequence[float]]

# Graph descriptions use the same native schema in tests, Editor and Player.
from infernux.lib import (
    RenderGraphDescription,
    GraphPassDesc,
    GraphCommandDesc,
    GraphCommandType,
    GraphMaterialFilter,
    GraphPassType,
    GraphBufferDesc,
    GraphWorkBindingDesc,
    GraphBufferUsage,
    GraphBufferAccessDesc,
    GraphBufferAccessType,
    GraphEventDesc,
    GraphTextureDesc,
    GraphTextureRole,
    GraphTextureAttachment,
    MaterialPassType,
    PixelFormat,
    DepthCompare,
    _Infernux,
)
_SOURCE_REVISION_COUNTER = count(1)
_GraphFrameBuffer = _Infernux._GraphFrameBuffer

_PASS_TYPES = {
    "raster": (GraphPassType.RASTER, {
        "none": None,
        "custom": None,
        "draw_renderers": GraphCommandType.DRAW_RENDERERS,
        "draw_skybox": GraphCommandType.DRAW_SKYBOX,
        "draw_shadow_casters": GraphCommandType.DRAW_SHADOW_CASTERS,
        "draw_world_ui": GraphCommandType.DRAW_WORLD_UI,
        "draw_screen_ui": GraphCommandType.DRAW_SCREEN_UI,
        "fullscreen_quad": GraphCommandType.FULLSCREEN_QUAD,
    }),
    "copy": (GraphPassType.COPY, {
        "copy_texture": GraphCommandType.COPY_TEXTURE,
        "copy_buffer": GraphCommandType.COPY_BUFFER,
        "copy_texture_to_buffer": GraphCommandType.COPY_TEXTURE_TO_BUFFER,
        "copy_buffer_to_texture": GraphCommandType.COPY_BUFFER_TO_TEXTURE,
    }),
    "compute": (GraphPassType.COMPUTE, {
        "compute_work": GraphCommandType.COMPUTE_WORK,
    }),
    "present": (GraphPassType.PRESENT, {"present": GraphCommandType.PRESENT}),
}
_BUFFER_ACCESSES = {
    "storage_read": (GraphBufferAccessType.STORAGE_READ, GraphBufferUsage.STORAGE),
    "uniform_read": (GraphBufferAccessType.UNIFORM_READ, GraphBufferUsage.UNIFORM),
    "storage_write": (GraphBufferAccessType.STORAGE_WRITE, GraphBufferUsage.STORAGE),
    "indirect_read": (GraphBufferAccessType.INDIRECT_READ, GraphBufferUsage.INDIRECT),
    "transfer_read": (GraphBufferAccessType.TRANSFER_READ, GraphBufferUsage.TRANSFER_SOURCE),
    "transfer_write": (GraphBufferAccessType.TRANSFER_WRITE, GraphBufferUsage.TRANSFER_DESTINATION),
}


# ============================================================================
# Public format type
# ============================================================================

Format = PixelFormat


class _RenderTextureImportError(ValueError):
    def __init__(self, message, textures):
        super().__init__(message)
        self.textures = textures


def _rejected_render_texture_inputs(error, previous):
    owners = list(error.textures) if isinstance(error, _RenderTextureImportError) else []
    if previous is not None and not previous._render_texture_layouts_current():
        owners.extend(texture.render_texture for texture in previous.textures if texture.render_texture is not None)
    return tuple((owner, owner.revision) for owner in owners)


# ============================================================================
# TextureHandle — lightweight handle to a graph texture resource
# ============================================================================

class TextureHandle(GraphTextureDesc):
    """Opaque handle to a texture resource in the RenderGraph.

    Not meant to be constructed directly — use ``RenderGraph.create_texture()``.
    """

    def __init__(self, name: str, format: Format, is_camera_target: bool = False,
                 size: "Optional[Tuple[int, int]]" = None,
                 size_divisor: int = 0,
                 samples: int = 1,
                 temporal_role=GraphTextureRole.TRANSIENT,
                 temporal_key: str = ""):
        super().__init__()
        self.name = name
        self.format = format
        self.size = size
        self.size_divisor = size_divisor
        self.samples = samples
        self.role = GraphTextureRole.CAMERA if is_camera_target else temporal_role
        self.temporal_key = temporal_key
        self._render_texture = None

    @property
    def temporal_role(self):
        return self.role

    @property
    def render_texture(self):
        return self._render_texture

    @property
    def size(self):
        if self._render_texture is not None:
            return self._render_texture.width, self._render_texture.height
        return (self.width, self.height) if self.width else None

    @size.setter
    def size(self, value):
        self.width, self.height = value if value is not None else (0, 0)

    def __repr__(self) -> str:
        tag = " [camera_target]" if self.is_camera_target else ""
        return f"<TextureHandle '{self.name}' {self.format.name}{tag}>"

    def __eq__(self, other):
        if isinstance(other, TextureHandle):
            return self.name == other.name
        return NotImplemented

    def __hash__(self):
        return hash(self.name)


def _unwrap_gpu_buffer_candidate(value):
    """Accept a GPU compute.Buffer, contiguous GPU nn.Tensor, or GPU _TensorBuffer."""
    from infernux.nn._tensor import Tensor

    if isinstance(value, Tensor):
        if value.device != "gpu" or not value.is_contiguous():
            raise ValueError("RenderGraph buffer import requires a contiguous GPU Tensor or compute.Buffer")
        return value.as_buffer(shape=value.shape or (1,))
    tb_cls = getattr(_Infernux, "_TensorBuffer", None)
    if tb_cls is not None and isinstance(value, tb_cls):
        backing = value.gpu_buffer
        if backing is None or not value.is_contiguous:
            raise ValueError("RenderGraph buffer import requires a contiguous GPU _TensorBuffer")
        import numpy as np
        from infernux.compute import Buffer

        dt_map = {
            "float32": np.float32,
            "tf32": np.float32,
            "int32": np.int32,
            "uint32": np.uint32,
            "int64": np.int64,
        }
        dt_name = str(value.dtype)
        if dt_name in dt_map:
            np_dt = dt_map[dt_name]
            shp = tuple(value.shape) or (1,)
        else:
            nbytes = int(value.nbytes)
            if nbytes % 4 != 0:
                raise ValueError("RenderGraph sub-32-bit _TensorBuffer import requires a 4-byte-multiple byte length")
            np_dt = np.uint32
            shp = (max(1, nbytes // 4),)
        return Buffer._wrap_native(
            backing,
            shape=shp,
            dtype=np_dt,
            device="gpu",
            byte_offset=int(value.effective_byte_offset),
            readonly=bool(value.is_readonly),
        )
    return value


def _describe_imported_buffer(buffer):
    buffer = _unwrap_gpu_buffer_candidate(buffer)
    description = getattr(buffer, "description", None)
    if (getattr(buffer, "device", None) != "gpu"
            or description is None
            or description.scalar_dtype not in {"float32", "int32", "uint32"}
            or description.lanes not in (1, 2, 3, 4)
            or getattr(buffer, "closed", True)
            or getattr(buffer, "_native", None) is None):
        raise ValueError("import_buffer requires an open 32-bit scalar or vector GPU compute.Buffer or Tensor")
    return description


class BufferInput:
    """A read-only RenderGraph input whose accepted GPU value can be replaced.

    Import this slot once. Publish a new value on the owner thread, for example
    in apply_result. Each view captures the slot during frame preparation.
    The graph retains the captured value through actual GPU use.
    """

    __slots__ = ("_layout", "_native", "_requirement")

    def __init__(self, initial):
        initial = _unwrap_gpu_buffer_candidate(initial)
        self._layout = self._describe_value(initial)
        self._native = _Infernux._GraphBufferInput(initial._native, self._layout.byte_offset, self._layout.byte_length)
        self._requirement = None

    def publish(self, value) -> None:
        """Publish an accepted value with the same logical layout, without a copy."""
        if self._has_requirement():
            raise RuntimeError("Cancel the current render input requirement before publishing a different value")
        self._publish(value)

    def require(self, request, *, output=None):
        """Publish a managed GPU result before a view using this input submits.

        Select a zero-based output for a request returning a tuple. The
        selected GPU Tensor or Buffer must match this slot's layout. A view
        waits while a live pass reads the required input.
        Cancel the returned edge to remove an outstanding or failed dependency.
        """
        from infernux.application import Application

        if self._has_requirement():
            raise RuntimeError("This render input already has a result requirement")
        if output is not None and (type(output) is not int or output < 0):
            raise ValueError("render input output must be a nonnegative result index")
        engine = Application._current_engine()
        if engine is None:
            raise RuntimeError("render input requirements need an active Engine")
        publish = partial(self._publish_result, output=output)
        return engine._apply_result(request, (self,), publish, boundary="render_input", required=True)

    def _has_requirement(self):
        if self._requirement is None:
            return False
        from infernux.lib import SceneManager

        return self._requirement._current(SceneManager.instance())

    @staticmethod
    def _publish_result(targets, result, *, output=None):
        from infernux.nn import Tensor

        if isinstance(result, tuple):
            if output is None or output >= len(result):
                raise ValueError("select a result index from the model output tuple")
            result = result[output]
        elif output is not None:
            raise ValueError("an output index requires a tuple result")
        slot, = targets
        if isinstance(result, Tensor):
            buffer = result.as_buffer(shape=slot._layout.shape)
            try:
                slot._publish(buffer)
            finally:
                buffer._close(flush=False)
        else:
            slot._publish(result)

    def _publish(self, value):
        value = _unwrap_gpu_buffer_candidate(value)
        layout = self._describe_value(value)
        if (layout.shape, layout.byte_offset) != (self._layout.shape, self._layout.byte_offset):
            raise ValueError("Render buffer input publication must preserve its shape and byte offset")
        self._native.publish(value._native)

    @staticmethod
    def _describe_value(value):
        from infernux.compute import _accepted_buffer_version, _flush_coalesced

        layout = _describe_imported_buffer(value)
        value._require_open()
        _flush_coalesced(getattr(value, "_host", None))
        _accepted_buffer_version(value)
        return layout


class BufferHandle:
    """Opaque handle to a graph buffer."""

    def __init__(self, name: str, byte_size: int, usage: int):
        self.name = name
        self.byte_size = byte_size
        self.byte_offset = 0
        self.usage = usage
        self._imported_buffer = None
        self._frame_buffer = _GraphFrameBuffer.NONE
        self._work_binding = None
        self._work_slot = 0
        self._export_layout = None
        self._export_shape = ()

    @property
    def view_light_list(self) -> bool:
        return self._frame_buffer == _GraphFrameBuffer.VIEW_LIGHTS

    @property
    def _read_only(self) -> bool:
        if self._imported_buffer is not None or self._frame_buffer != _GraphFrameBuffer.NONE:
            return True
        binding = self._work_binding
        if binding is None:
            return False
        source = binding._input_sources.get(self._work_slot)
        return (source._read_only if source is not None
                else binding._native.slots[self._work_slot][3] is not None)

    @property
    def compute_buffer(self):
        # Logical graphs can participate in Python reference cycles. Retain the
        # Python owner, whose close() drops native storage deterministically;
        # only a built native description borrows the allocation itself.
        owner = self._imported_buffer
        if owner is None:
            return None
        if isinstance(owner, BufferInput):
            return owner._native.value
        if owner.closed or owner._native is None:
            raise ValueError(f"Imported buffer '{self.name}' is closed")
        return owner._native

    def __repr__(self) -> str:
        return f"<BufferHandle '{self.name}' {self.byte_size} bytes>"

    def __eq__(self, other):
        if isinstance(other, BufferHandle):
            return self.name == other.name
        return NotImplemented

    def __hash__(self):
        return hash(self.name)


# ============================================================================
# RenderPassBuilder — configures a single pass in the graph
# ============================================================================

def _validate_texture_buffer_copy(texture, buffer, to_buffer, size, buffer_offset):
    # A camera depth declaration selects the attachment, while the native
    # view supplies its pixel format and verifies the complete copy range.
    texel_bytes = None if texture.is_camera_target else texture.format.buffer_copy_texel_bytes
    if (texel_bytes == 0 or texture.is_volume or texture.samples not in (0, 1)
            or (texture.is_camera_target and not texture.is_depth)
            or texture._is_sampled_import):
        raise ValueError("texture-buffer copy requires a single-sample 2D texture with a packed color or depth layout")
    if to_buffer and buffer._read_only:
        raise ValueError(f"Buffer '{buffer.name}' is read-only")
    extent = texture.size
    if texture.render_texture is not None:
        extent = texture.render_texture.width, texture.render_texture.height
    if not to_buffer and extent is None:
        raise ValueError("buffer-to-texture copy requires an explicit texture size")
    if to_buffer and extent is not None and (size[0] > extent[0] or size[1] > extent[1]):
        raise ValueError("texture-to-buffer copy exceeds the source rectangle")
    region = size if to_buffer else extent
    alignment = max(4, texel_bytes or 0)
    if (buffer_offset < 0 or (buffer.byte_offset + buffer_offset) % alignment or buffer_offset >= buffer.byte_size
            or (texel_bytes is not None and region[0] * region[1] * texel_bytes > buffer.byte_size - buffer_offset)):
        raise ValueError(f"texture-buffer copy requires a {alignment}-byte-aligned, sufficiently large buffer")


class WorkBinding:
    """Graph-local resource ports of one common prepared work recipe.

    Ports are buffer ranges, not completed results or ordinary compute Buffers.
    Private resources are instantiated independently for each rendering view.
    """

    def __init__(self, name, graph, native, input_bindings):
        self.name, self._graph, self._native = name, graph, native
        self._input_bindings = dict(input_bindings)
        self._input_sources = {}
        self._slots = []
        self._ports = {}

    def input(self, name: str) -> BufferHandle:
        return self._port(name, True)

    def output(self, name: str) -> BufferHandle:
        return self._port(name, False)

    def _port(self, name, is_input):
        try:
            return self._ports[(str(name), is_input)]
        except KeyError:
            raise ValueError(f"Work '{self.name}' has no {'input' if is_input else 'output'} port '{name}'") from None


class RenderPassBuilder:
    """Builder for configuring a single render pass.

    Provides a fluent API for declaring inputs, outputs, clear settings,
    and the render action for a pass. Also usable as a context manager::

        with graph.add_pass("OpaquePass") as p:
            p.write_color("color")
            p.draw_renderers(queue_range=(0, 2500))

    All resource arguments (``read``, ``write_color``, ``write_depth``,
    ``set_input``) accept **either** a string alias (resolved via
    ``graph.get_texture()``) or a ``TextureHandle`` directly.
    """

    def __init__(self, name: str, graph: "RenderGraph | None" = None,
                 pass_type: str = "raster"):
        self._name = name
        self._graph = graph
        self._pass_type = pass_type
        self._reads: List[str] = []
        self._buffer_accesses: List[Tuple[str, str]] = []
        self._write_colors: Dict[int, str] = {}  # slot -> texture_name (MRT)
        self._write_depth: Optional[str] = None
        self._resolve_color: Optional[str] = None
        self._clear_color: Optional[Tuple[float, float, float, float]] = None
        self._clear_depth: Optional[float] = None
        self._action = "none"
        self._material_pass = "forward"
        self._material_filter = "all"
        self._queue_min = 0
        self._queue_max = 5000
        self._sort_mode = "none"
        self._pass_tag = ""
        self._override_material = ""
        self._renderer_selection = None
        self._input_bindings: Dict[str, str] = {}  # shader resource -> graph resource
        self._complete_texture_writes: tuple[str, ...] = ()
        self._light_index = 0
        self._screen_ui_list = 0
        self._world_ui_layer_mask = 0xffffffff
        self._shader_name: str = ""
        self._depth_test: Optional[DepthCompare] = None
        self._depth_write = False
        self._alpha_blend = False
        self._parameter_block: str = ""
        self._parameters: Dict[str, ShaderParameter] = {}
        self._source_resource = ""
        self._destination_resource = ""
        self._copy_bytes = 0
        self._copy_width = self._copy_height = 0
        self._copy_buffer_offset = 0
        self._work_binding = ""
        self._side_effect = False
        self._async_compute = True
        self._events: list[GraphEventDesc] = []

    @property
    def name(self) -> str:
        return self._name

    # ---- String / handle resolution ----

    def _resolve(self, texture) -> "TextureHandle":
        """Resolve a string alias or ``TextureHandle`` to ``TextureHandle``."""
        if isinstance(texture, str):
            if self._graph is None:
                raise ValueError(
                    f"Cannot resolve alias '{texture}' without graph reference"
                )
            handle = self._graph.get_texture(texture)
            if handle is None:
                raise ValueError(
                    f"Texture '{texture}' not found in graph "
                    f"'{self._graph.name}'"
                )
            return handle
        if not isinstance(texture, TextureHandle):
            raise TypeError("Expected a texture alias or TextureHandle")
        if self._graph is None or not self._graph._owns_texture(texture):
            raise ValueError("TextureHandle does not belong to this RenderGraph")
        return texture

    def _resolve_buffer(self, buffer) -> "BufferHandle":
        if isinstance(buffer, str):
            if self._graph is None:
                raise ValueError(
                    f"Cannot resolve buffer alias '{buffer}' without graph reference"
                )
            handle = self._graph.get_buffer(buffer)
            if handle is None:
                raise ValueError(
                    f"Buffer '{buffer}' not found in graph '{self._graph.name}'"
                )
            return handle
        if not isinstance(buffer, BufferHandle):
            raise TypeError("Expected a buffer alias or BufferHandle")
        if self._graph is None or not self._graph._owns_buffer(buffer):
            raise ValueError("BufferHandle does not belong to this RenderGraph")
        return buffer

    # ---- Resource declarations ----

    def read(self, texture) -> "RenderPassBuilder":
        """Declare a texture input dependency.

        Args:
            texture: Texture alias (``str``) or ``TextureHandle``.
        """
        handle = self._resolve(texture)
        if handle.name not in self._reads:
            self._reads.append(handle.name)
        return self

    def write_color(self, texture, slot: int = 0) -> "RenderPassBuilder":
        """Declare a color output attachment.

        Args:
            texture: Texture alias (``str``) or ``TextureHandle``.
            slot: Color attachment slot (0 = primary, higher = MRT).
        """
        handle = self._resolve(texture)
        self._write_colors[slot] = handle.name
        return self

    def write_depth(self, texture) -> "RenderPassBuilder":
        """Declare the depth output attachment.

        Args:
            texture: Texture alias (``str``) or ``TextureHandle``.
        """
        handle = self._resolve(texture)
        self._write_depth = handle.name
        return self

    def write_resolve(self, texture) -> "RenderPassBuilder":
        """Resolve multisampled color slot 0 into a single-sample texture.

        The pass must declare exactly one multisampled color output.  The
        resolve target must have the same format and extent with ``samples=1``.
        """
        handle = self._resolve(texture)
        self._resolve_color = handle.name
        return self

    def read_buffer(self, buffer, usage: str = "storage") -> "RenderPassBuilder":
        """Declare a storage, uniform, indirect, or transfer buffer read."""
        handle = self._resolve_buffer(buffer)
        access = f"{str(usage).strip().lower()}_read"
        if access not in _BUFFER_ACCESSES:
            raise ValueError(f"Unknown buffer read usage '{usage}'")
        self._buffer_accesses.append((handle.name, access))
        return self

    def write_buffer(self, buffer, usage: str = "storage") -> "RenderPassBuilder":
        """Declare a storage or transfer buffer write."""
        handle = self._resolve_buffer(buffer)
        if handle._read_only:
            raise ValueError(f"Imported buffer '{handle.name}' is read-only in the render graph")
        access = f"{str(usage).strip().lower()}_write"
        if access not in _BUFFER_ACCESSES:
            raise ValueError(f"Unknown buffer write usage '{usage}'")
        self._buffer_accesses.append((handle.name, access))
        return self

    def set_side_effect(self, enabled: bool = True) -> "RenderPassBuilder":
        """Retain this pass for externally observable work."""
        self._side_effect = bool(enabled)
        return self

    def emit_event(self, label: str, *, buffers=None, buffer=None, metadata=None) -> "RenderPassBuilder":
        """Declare an event for each accepted execution of this pass.

        Optional metadata uses JSON values. Map input names to exported buffers
        to retain their final values from this execution in one event.
        The single-buffer shorthand names its source "value".
        Use a distinct export for an intermediate value that will be overwritten.
        Use set_side_effect() to retain an otherwise unused pass deliberately.
        """
        if not isinstance(label, str) or not label:
            raise ValueError("a render graph event needs a nonempty string label")
        if buffer is not None:
            if buffers is not None:
                raise TypeError("choose buffers or the single-buffer shorthand")
            buffers = {"value": buffer}
        exports = {}
        if buffers is not None:
            if not isinstance(buffers, Mapping):
                raise TypeError("render graph event buffers must map source names to exports")
            for name, resource in buffers.items():
                if not isinstance(name, str) or not name:
                    raise ValueError("a render graph event source needs a nonempty string name")
                handle = self._resolve_buffer(resource)
                if handle._export_layout is None:
                    raise ValueError("render graph event buffers must be exported")
                exports[name] = handle.name
        event = GraphEventDesc()
        event.label = label
        event.metadata = json.dumps(metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        event.buffers = exports
        self._events.append(event)
        return self

    def set_texture(
        self,
        sampler_name: str,
        texture,
    ) -> "RenderPassBuilder":
        """Bind a graph texture or its sampler to a shader resource.

        Compute Work takes sampled and storage texture access from Slang
        reflection. Give each reflected image or sampler its own binding name.

        Declare a ``shader.Color2DMS``, ``shader.Depth2DMS``, or
        ``shader.UInt2DMS`` input to access an individual sample with
        ``shader.load(image, pixel, sample_index)``. Single-sample color
        and depth inputs receive resolved data. Use the effective sample count
        from ``set_msaa_samples`` to select the matching shader for each camera.
        Bind unsigned integer textures to ``shader.UInt2D`` at one sample
        and ``shader.UInt2DMS`` at multiple samples to read the stored IDs.

        Args:
            sampler_name: Sampler name in the shader
                          (e.g. ``"shadowMap"``).
            texture: Texture alias (``str``) or ``TextureHandle``.
        """
        handle = self._resolve(texture)
        self._input_bindings[sampler_name] = handle.name
        if self._pass_type != "compute" and handle.name not in self._reads:
            self._reads.append(handle.name)
        return self

    def set_textures(
        self,
        bindings: Mapping[str, object],
    ) -> "RenderPassBuilder":
        """Bind multiple graph textures to shader samplers in one call.

        This removes repeated ``set_texture()`` boilerplate in multi-input
        passes such as deferred lighting and post-processing.

        Args:
            bindings: Mapping of ``sampler_name -> texture`` where *texture*
                is either a string alias or ``TextureHandle``.
        """
        for sampler_name, texture in bindings.items():
            self.set_texture(sampler_name, texture)
        return self

    def set_buffer(self, resource_name: str, buffer) -> "RenderPassBuilder":
        """Bind a read-only graph buffer to a reflected graphics or compute input.

        Logical input names select resources; the compiler owns their layout.
        """
        handle = self._resolve_buffer(buffer)
        if resource_name in self._input_bindings:
            raise ValueError(f"Shader input '{resource_name}' is already bound")
        self._input_bindings[resource_name] = handle.name
        self.read_buffer(handle)
        return self

    # ---- Clear settings ----

    def set_clear(
        self,
        color: Optional[Tuple[float, float, float, float]] = None,
        depth: Optional[float] = None,
    ) -> "RenderPassBuilder":
        """Set clear values for this pass.

        Args:
            color: RGBA clear color tuple, or None to not clear color.
            depth: Reversed device depth (0 clears to far), or None to preserve depth.
        """
        self._clear_color = color
        self._clear_depth = depth
        return self

    # ---- Render actions ----

    def draw_renderers(
        self,
        queue_range: Tuple[int, int] = (0, 5000),
        sort_mode: str = "none",
        pass_tag: str = "",
        override_material: str = "",
        material_pass: str = "forward",
        material_filter: str = "all",
        renderer_selection: RendererSelection | None = None,
    ) -> "RenderPassBuilder":
        """Configure this pass to draw scene renderers.

        Args:
            queue_range: (min, max) inclusive render queue range for filtering.
                         Opaque = (0, 2500), Transparent = (2501, 5000).
            sort_mode: Sorting strategy — "front_to_back", "back_to_front",
                       or "none".
            pass_tag: Filter draw calls by shader pass tag (empty = no filter).
            override_material: Force accepted objects to use a built-in material
                key or a project material GUID.
                               (empty = per-object material).
            material_pass: Linked material program used by this pass. Supported
            values are ``forward``, ``forward_plus``, ``gbuffer``, ``depth``,
                           ``picking``, ``motion``, ``normal``, ``base_color``, and ``ray_surface``.
            material_filter: Select all materials, only Deferred-compatible
                             materials, or only models that declare
                             ``Unsupported [Deferred]``.
            renderer_selection: Explicit Renderer/submesh selection with its
                own material and captured parameters. Intersects camera
                visibility and source queue/tag filters. Cannot be combined
                with ``override_material``.
        """
        if renderer_selection is not None:
            if not isinstance(renderer_selection, RendererSelection):
                raise TypeError("renderer_selection must be a RendererSelection")
            if override_material:
                raise ValueError("renderer_selection already supplies its material")
        normalized_pass = str(material_pass).strip().lower()
        if normalized_pass not in {
            "forward",
            "forward_plus",
            "gbuffer",
            "depth",
            "picking",
            "motion",
            "normal",
            "base_color",
            "ray_surface",
        }:
            raise ValueError(f"Unknown material pass '{material_pass}'")
        self._action = "draw_renderers"
        self._material_pass = normalized_pass
        normalized_filter = str(material_filter).strip().lower()
        if normalized_filter not in {
            "all", "deferred_compatible", "deferred_unsupported", "dynamic_motion",
        }:
            raise ValueError(f"Unknown material filter '{material_filter}'")
        self._material_filter = normalized_filter
        self._queue_min, self._queue_max = queue_range
        self._sort_mode = sort_mode
        self._pass_tag = pass_tag
        self._override_material = override_material
        self._renderer_selection = renderer_selection
        return self

    def draw_skybox(self) -> "RenderPassBuilder":
        """Configure this pass to draw the procedural skybox."""
        self._action = "draw_skybox"
        return self

    def draw_shadow_casters(
        self,
        queue_range: Tuple[int, int] = (0, 2999),
        light_index: int = 0,
    ) -> "RenderPassBuilder":
        """Configure this pass to render shadow casters into a depth-only shadow map.

        Each material uses its own vertex shader with a per-material shadow
        fragment variant (auto-generated).  Front-face culling and depth bias
        are applied for shadow acne prevention.

        The pass stores light-space depth. Lighting selects the depth
        comparison filter from each light's ``shadows`` mode. Soft directional
        shadows estimate their penumbra from the blocker distance scaled by the
        light's ``shadow_softness``; local lights use it in shadow-map texels.

        Args:
            queue_range: (min, max) inclusive render queue range for shadow casters.
                         Default (0, 2999) covers all opaque geometry regardless of queue.
            light_index: Index of the shadow-casting light (0 = first directional).
        """
        self._action = "draw_shadow_casters"
        self._material_pass = "shadow"
        self._queue_min, self._queue_max = queue_range
        self._light_index = light_index
        return self

    def draw_screen_ui(
        self,
        list: str = "camera",
    ) -> "RenderPassBuilder":
        """Configure this pass to draw screen-space UI.

        The runtime submission service accumulates UI commands through
        InxScreenUIRenderer at camera submission, then this pass renders the
        immutable command snapshot inside the scene render graph.

        Args:
            list: ``"camera"`` (before post-process, affected by post-processing)
                  or ``"overlay"`` (after post-process, on top of everything).
        """
        _str_to_int = {"camera": 0, "overlay": 1}
        value = _str_to_int.get(list.lower())
        if value is None:
            raise ValueError(
                f"Unknown screen UI list '{list}'. "
                f"Expected 'camera' or 'overlay'."
            )
        self._action = "draw_screen_ui"
        self._screen_ui_list = value
        return self

    def draw_world_ui(self, *, layer_mask: int = 0xffffffff) -> "RenderPassBuilder":
        """Draw world UI on the selected GameObject layers.

        The unsigned 32-bit mask is intersected with the Camera's culling mask.
        UI keeps its normal depth test against this pass's depth attachment.
        Disjoint masks can place ordinary UI and late labels in separate passes.
        """
        if isinstance(layer_mask, bool):
            raise TypeError("layer_mask must be an unsigned 32-bit integer")
        mask = index(layer_mask)
        if not 0 <= mask <= 0xffffffff:
            raise ValueError("layer_mask must be an unsigned 32-bit integer")
        self._action = "draw_world_ui"
        self._world_ui_layer_mask = mask
        return self

    def set_param(
        self,
        name: str,
        value: ShaderParameter,
    ) -> "RenderPassBuilder":
        """Set a named shader parameter for this pass.

        Values follow the shader's declared type. Vectors use sequences;
        matrices use rows of sequences. Call once per parameter::

            p.set_param("intensity", 0.8)
            p.set_param("threshold", 1.0)

        Args:
            name: Declared shader parameter name.
            value: Scalar, vector, color or square matrix.
        """
        self._parameters[name] = value
        return self

    def bind_parameter_block(
        self,
        block_id: str,
        parameters: Mapping[str, ShaderParameter],
    ) -> "RenderPassBuilder":
        """Bind revisioned runtime values without making them graph topology.

        Ordered parameter names become part of the compiled command contract.
        Values may later be updated through the render context without
        rebuilding the graph.
        """
        normalized_id = str(block_id or "").strip()
        if not normalized_id:
            raise ValueError("parameter block id cannot be empty")
        if self._parameter_block and self._parameter_block != normalized_id:
            raise ValueError("a render command can bind only one parameter block")
        if not isinstance(parameters, Mapping):
            raise TypeError("parameter block values must be a mapping")
        self._parameter_block = normalized_id
        self._parameters.clear()
        for name, value in parameters.items():
            parameter_name = str(name or "").strip()
            if not parameter_name:
                raise ValueError("parameter block names cannot be empty")
            self._parameters[parameter_name] = value
        return self

    def fullscreen_quad(
        self,
        shader: str,
        *,
        depth_test: Optional[DepthCompare] = None,
        depth_write: bool = False,
        alpha_blend: bool = False,
    ) -> "RenderPassBuilder":
        """Configure this pass to draw a fullscreen triangle with a named shader.

        The author program supplies its fullscreen stages. ``shader`` accepts
        the asset's source path, GUID or registered shader id.

        Use ``set_param()`` to pass typed values and ``set_texture()``
        to bind input textures before calling this method.

        Args:
            shader: Fragment shader id (e.g. ``"infernux/post/bloom_prefilter"``).
            depth_test: Comparison against ``write_depth()``; None disables it.
            depth_write: Write shader/fixed fragment depth. Requires depth_test;
                use DepthCompare.ALWAYS for unconditional writes.
            alpha_blend: Straight-alpha source-over blending. Blending and
                depth-tested passes load previous color unless set_clear() is
                explicit. A new transient attachment must first be cleared.

        Sampled scene depth must be a separate resource from the attachment;
        copy it first if this pass also updates the scene depth.
        """
        if depth_test is not None and not isinstance(depth_test, DepthCompare):
            raise TypeError("depth_test must be a DepthCompare or None")
        if depth_write and depth_test is None:
            raise ValueError("depth_write requires depth_test (use DepthCompare.ALWAYS)")
        self._action = "fullscreen_quad"
        self._shader_name = shader
        self._depth_test = depth_test
        self._depth_write = bool(depth_write)
        self._alpha_blend = bool(alpha_blend)
        return self

    def copy_texture(self, source, destination) -> "RenderPassBuilder":
        """Copy one graph texture into another in a copy pass."""
        if self._pass_type != "copy":
            raise ValueError("copy_texture() requires graph.add_copy_pass()")
        self._action = "copy_texture"
        self._source_resource = self._resolve(source).name
        self._destination_resource = self._resolve(destination).name
        return self

    def copy_buffer(self, source, destination, byte_count: int = 0) -> "RenderPassBuilder":
        """Copy bytes between graph buffers in a copy pass."""
        if self._pass_type != "copy":
            raise ValueError("copy_buffer() requires graph.add_copy_pass()")
        if byte_count < 0:
            raise ValueError("byte_count must be >= 0")
        source_handle = self._resolve_buffer(source)
        destination_handle = self._resolve_buffer(destination)
        if destination_handle._read_only:
            raise ValueError(f"Imported buffer '{destination_handle.name}' cannot be a copy destination")
        source_handle.usage |= int(GraphBufferUsage.TRANSFER_SOURCE)
        destination_handle.usage |= int(GraphBufferUsage.TRANSFER_DESTINATION)
        self._action = "copy_buffer"
        self._source_resource = source_handle.name
        self._destination_resource = destination_handle.name
        self._copy_bytes = int(byte_count)
        return self

    def copy_texture_to_buffer(self, source, destination, *, size: Tuple[int, int],
                               buffer_offset: int = 0) -> "RenderPassBuilder":
        """Copy the packed native texels of a base-level, single-sample 2D rectangle.

        Color and depth retain their bytes. This is an explicit GPU transfer.
        ``buffer_offset`` is a byte offset within the logical destination.
        An inherited sample count is checked against the actual native view.
        """
        width, height = (index(value) for value in size)
        if width <= 0 or height <= 0:
            raise ValueError("copy size must contain two positive dimensions")
        return self._copy_texture_buffer(source, destination, to_buffer=True, size=(width, height),
                                         buffer_offset=buffer_offset)

    def copy_buffer_to_texture(self, source, destination, *, buffer_offset: int = 0) -> "RenderPassBuilder":
        """Fill a single-sample 2D texture from packed native texels.

        The destination's extent and ``buffer_offset`` determine the logical
        source range. An earlier graph writer or accepted import must cover it.
        """
        return self._copy_texture_buffer(destination, source, to_buffer=False, buffer_offset=buffer_offset)

    def _copy_texture_buffer(self, texture, buffer, *, to_buffer: bool, buffer_offset, size=None) -> "RenderPassBuilder":
        action = "copy_texture_to_buffer" if to_buffer else "copy_buffer_to_texture"
        if self._pass_type != "copy":
            raise ValueError(f"{action}() requires graph.add_copy_pass()")
        texture, buffer = self._resolve(texture), self._resolve_buffer(buffer)
        offset = index(buffer_offset)
        _validate_texture_buffer_copy(texture, buffer, to_buffer, size, offset)
        buffer.usage |= int(GraphBufferUsage.TRANSFER_DESTINATION if to_buffer else GraphBufferUsage.TRANSFER_SOURCE)
        self._action = action
        self._source_resource, self._destination_resource = (
            (texture.name, buffer.name) if to_buffer else (buffer.name, texture.name)
        )
        self._copy_width, self._copy_height = size if to_buffer else (0, 0)
        self._copy_buffer_offset = offset
        return self

    def compute_work(self, binding: WorkBinding, *, writes_all: Sequence[str] = ()) -> "RenderPassBuilder":
        """Record the common prepared work in this frame's graphics submission.

        ``writes_all`` names write-only 2D storage texture bindings. Each
        dispatch with a matching graph-defined 2D extent must write every texel
        of the bound output. The graph can then drop unused earlier writes.
        """
        if self._pass_type != "compute":
            raise ValueError("compute_work() requires graph.add_compute_pass()")
        if not isinstance(binding, WorkBinding) or binding._graph is not self._graph:
            raise ValueError("WorkBinding does not belong to this RenderGraph")
        if isinstance(writes_all, str):
            raise ValueError("writes_all requires a sequence of nonempty shader binding names")
        ports = tuple(writes_all)
        if any(not isinstance(name, str) or not name for name in ports):
            raise ValueError("writes_all requires a sequence of nonempty shader binding names")
        self._complete_texture_writes = tuple(dict.fromkeys(ports))
        self._action, self._work_binding = "compute_work", binding.name
        return self

    def set_async_compute(self, enabled: bool = True) -> "RenderPassBuilder":
        """Configure whether this compute pass may execute on the async compute queue."""
        if self._pass_type != "compute":
            raise ValueError("set_async_compute() requires graph.add_compute_pass()")
        self._async_compute = bool(enabled)
        return self

    def present(self, source) -> "RenderPassBuilder":
        """Export a graph texture from a present pass."""
        if self._pass_type != "present":
            raise ValueError("present() requires graph.add_present_pass()")
        handle = self._resolve(source)
        self._action = "present"
        self._source_resource = handle.name
        if self._graph is not None:
            self._graph.set_output(handle)
        return self

    # ---- Context manager support ----

    def __enter__(self) -> "RenderPassBuilder":
        return self

    def __exit__(self, *args):
        pass

    def __repr__(self) -> str:
        return (f"<RenderPassBuilder '{self._name}' "
                f"action={self._action}>")


# ============================================================================
# RenderGraph — the main graph builder
# ============================================================================

class RenderGraph:
    """Python-side RenderGraph topology builder.

    Unified API: textures have string aliases, injection points are
    declared inline, and the topology sequence is auto-recorded.

    Example::

        graph = RenderGraph("ForwardPipeline")

        graph.create_texture("color", camera_target=True)
        graph.create_texture("depth", format=Format.D32_SFLOAT, camera_target=True)

        with graph.add_pass("OpaquePass") as p:
            p.write_color("color")
            p.write_depth("depth")
            p.set_clear(color=(0.1, 0.1, 0.1, 1.0), depth=0.0)
            p.draw_renderers(queue_range=(0, 2500), sort_mode="front_to_back")

        graph.injection_point("after_opaque", resources={"color", "depth"})

        graph.set_output("color")
        desc = graph.build()
    """

    def __init__(self, name: str = "RenderGraph", *, output_samples: int = 0):
        if output_samples not in (0, 1, 2, 4, 8):
            raise ValueError("output_samples must be 0, 1, 2, 4, or 8")
        self._output_samples = output_samples
        self._name = name
        # Insertion order is also declaration order in the native description.
        # Keep a single owner per resource through graph forks and effect replay.
        self._textures_by_name: Dict[str, TextureHandle] = {}
        self._buffers_by_name: Dict[str, BufferHandle] = {}
        self._work_bindings: List[WorkBinding] = []
        self._passes: List[RenderPassBuilder] = []
        self._output: Optional[str] = None
        self._linear_output: Optional[str] = None
        self._display_encoded_outputs: set[str] = set()
        self._standard_display_tail = None
        self._msaa_samples: int = output_samples  # 0 = pipeline-owned screen MSAA
        self._temporal_jitter = False
        self._scene_radiance = None
        # Diffuse GI may record a corrected image: (shader id, textures, parameters).
        # Built-in TAA writes the scene radiance history itself.
        # Built-in pipelines own anti-aliasing; the legacy TAA effect passes through.
        self._builtin_anti_aliasing = False
        self._shadow_lights_present = True
        # Topology auto-recording
        self._topology: list[tuple[tuple[int, ...], str, str]] = []
        self._topology_serial = 0
        self._order_prefix: tuple[int, ...] = ()
        self._injection_points_list: List = []  # List[InjectionPoint]
        self._effect_stages_list: List = []  # List[EffectStage]
        # Optional callback invoked at each injection_point() (set by RenderStack)
        self._injection_callback = None
        # Optional callback invoked at each pipeline-declared EffectStage.
        self._effect_stage_callback = None
        self._effect_route_policy_resolver = None
        self._effect_stage_active_resolver = None
        self._name_scopes: List[str] = []
        self._effect_resource_scopes: List[Dict[str, TextureHandle]] = []
        self._pass_result_scopes: List[object] = []
        self._geometry_buffer_requirements = frozenset()
        self._pass_results: Dict[str, object] = {}
        self._pass_result_revision = 0

    @property
    def name(self) -> str:
        return self._name

    def set_temporal_jitter(self, enabled: bool = True) -> None:
        """Request per-view camera jitter (for TAA), not implicit in history allocation."""
        self._temporal_jitter = bool(enabled)

    def set_msaa_samples(self, samples: int) -> int:
        """Set MSAA sample count for this graph (1=off, 2, 4, 8).

        Return the effective sample count used to construct attachments and
        resolve passes. A fixed Camera target overrides the pipeline's screen
        preference. Use the returned value for topology dependent on MSAA;
        authored pipeline parameters are never modified per camera.
        """
        if samples not in (0, 1, 2, 4, 8):
            raise ValueError(f"Invalid MSAA sample count: {samples}. Must be 0, 1, 2, 4, or 8.")
        self._msaa_samples = self._output_samples or samples
        return self._msaa_samples

    @property
    def pass_count(self) -> int:
        return len(self._passes)

    @property
    def texture_count(self) -> int:
        return len(self._textures_by_name)

    @property
    def buffer_count(self) -> int:
        return len(self._buffers_by_name)

    @property
    def _textures(self):
        return self._textures_by_name.values()

    @property
    def _buffers(self):
        return self._buffers_by_name.values()

    @property
    def topology_sequence(self) -> List[Tuple[str, str]]:
        """Auto-recorded topology using stable IDs for user effect stages."""
        return [(kind, label) for _, kind, label in sorted(self._topology)]

    def _next_order(self) -> tuple[int, ...]:
        self._topology_serial += 1
        return (*self._order_prefix, self._topology_serial)

    def _record_topology(self, kind: str, label: str) -> tuple[int, ...]:
        order = self._next_order()
        self._topology.append((order, kind, label))
        return order

    @contextmanager
    def _materialize_at(self, result):
        # A deferred producer belongs to the stage which published the result.
        # It can itself request earlier outputs while recording its own passes.
        prefix, scopes = self._order_prefix, self._name_scopes
        self._order_prefix, self._name_scopes = result._order, list(result._name_scopes)
        try:
            yield
        finally:
            self._order_prefix, self._name_scopes = prefix, scopes

    @property
    def injection_points(self) -> list:
        """All injection points declared via ``injection_point()``."""
        return list(self._injection_points_list)

    @property
    def effect_stages(self) -> list:
        """Pipeline-declared user attachment stages in topology order."""
        return list(self._effect_stages_list)

    def set_geometry_buffer_requirements(self, requirements) -> None:
        """Set semantic geometry buffers demanded by this graph revision."""
        normalized = {str(value or "").strip().lower() for value in requirements}
        normalized.discard("")
        self._geometry_buffer_requirements = frozenset(normalized)

    def require_geometry_buffers(self, requirements) -> None:
        self.set_geometry_buffer_requirements(
            set(self._geometry_buffer_requirements) | set(requirements)
        )

    @property
    def geometry_buffer_requirements(self):
        return self._geometry_buffer_requirements

    def needs_geometry_buffer(self, semantic: str) -> bool:
        return str(semantic or "").strip().lower() in self._geometry_buffer_requirements

    def publish_pass_result(self, source: str, buffers, *, materialize=None, providers=None):
        """Publish the named buffers available after one stage or pass."""
        from infernux.renderstack.pass_result import PassResult

        source_name = str(source or "").strip()
        if not source_name:
            raise ValueError("pass result source cannot be empty")
        if source_name in self._pass_results:
            raise ValueError(
                f"pass result source {source_name!r} is already published"
            )
        for semantic, resource in dict(buffers).items():
            if resource is not None and not isinstance(resource, (TextureHandle, BufferHandle)):
                raise TypeError(
                    f"pass resource {semantic!r} must be a graph TextureHandle or BufferHandle"
                )
            if resource is not None and not self._owns_resource(resource):
                raise ValueError(
                    f"pass resource {semantic!r} does not belong to this RenderGraph"
                )
        self._pass_result_revision += 1
        result = PassResult(
            source=source_name,
            revision=self._pass_result_revision,
            buffers=buffers,
            _materialize=materialize,
            _owner_graph=self,
            _providers=providers or {},
            _order=self._next_order(),
            _name_scopes=tuple(self._name_scopes),
        )
        self._pass_results[source_name] = result
        return result

    def derive_pass_result(self, source: str, parent, overrides):
        """Create a result after a pass writes one or more named buffers."""
        from infernux.renderstack.pass_result import PassResult

        if not isinstance(parent, PassResult):
            raise TypeError("derive_pass_result() requires a PassResult parent")
        if parent._owner_graph is not self:
            raise ValueError("PassResult does not belong to this RenderGraph")
        merged = dict(parent.snapshot)
        merged.update(dict(overrides))
        return self.publish_pass_result(
            source,
            merged,
            materialize=parent._materialize,
            providers={name: (lambda name=name: parent.sample(name)) for name in parent._providers},
        )

    def write_buffer(self, source: str, parent, name: str, texture):
        """Derive one result revision after writing a named virtual texture."""
        return self.derive_pass_result(source, parent, {name: texture})

    @property
    def pass_results(self):
        return dict(self._pass_results)

    @property
    def latest_pass_result(self):
        """Return the most recently published source-scoped result."""
        if not self._pass_results:
            return None
        return next(reversed(self._pass_results.values()))

    def get_pass_result(self, source: str):
        return self._pass_results.get(str(source or "").strip())

    # Transitional aliases are intentionally absent. This is a breaking API
    # revision: source-scoped PassResult replaces global geometry/scene maps.

    # ---- Resource creation ----

    @contextmanager
    def name_scope(self, prefix: str):
        """Namespace generated pass and transient-resource names.

        Reusable graph fragments may use readable local names while multiple
        instances coexist in one compiled graph.
        """
        normalized = str(prefix or "").strip().strip("/")
        if not normalized:
            raise ValueError("render graph name scope cannot be empty")
        parent = self._name_scopes[-1] if self._name_scopes else ""
        self._name_scopes.append(f"{parent}/{normalized}" if parent else normalized)
        try:
            yield self
        finally:
            self._name_scopes.pop()

    @contextmanager
    def effect_resources(self, resources: Mapping[str, TextureHandle]):
        """Bind semantic resources for EffectStages declared in this scope.

        Queue routes and layers own isolated graph textures whose native names
        are intentionally private.  Effects still consume the stable semantic
        names ``color`` and ``depth``.  This context maps those names without
        mutating graph-global aliases or leaking one route into the next.
        """
        if not isinstance(resources, Mapping):
            raise TypeError("effect resources must be a mapping")
        normalized: Dict[str, TextureHandle] = {}
        for name, handle in resources.items():
            resource_name = str(name or "").strip()
            if not resource_name:
                raise ValueError("effect resource names cannot be empty")
            if not isinstance(handle, TextureHandle):
                raise TypeError(
                    f"effect resource {resource_name!r} must be a TextureHandle"
                )
            if not self._owns_texture(handle):
                raise ValueError(
                    f"effect resource {resource_name!r} does not belong to this RenderGraph"
                )
            normalized[resource_name] = handle
        self._effect_resource_scopes.append(normalized)
        try:
            yield self
        finally:
            self._effect_resource_scopes.pop()

    @property
    def current_effect_resources(self) -> Mapping[str, TextureHandle]:
        """Semantic resource mapping active at the current topology point."""
        if not self._effect_resource_scopes:
            return {}
        return dict(self._effect_resource_scopes[-1])

    @contextmanager
    def pass_result(self, result):
        """Make one source-scoped result current while declaring stages.

        Effect compilation uses this explicit source instead of resolving
        process-global color/depth aliases. The callback may replace the top
        result with a derived revision after writing named buffers.
        """
        from infernux.renderstack.pass_result import PassResult

        if not isinstance(result, PassResult):
            raise TypeError("pass_result() requires a PassResult")
        if result._owner_graph is not self:
            raise ValueError("PassResult does not belong to this RenderGraph")
        self._pass_result_scopes.append(result)
        try:
            yield self
        finally:
            self._pass_result_scopes.pop()

    @property
    def current_pass_result(self):
        return self._pass_result_scopes[-1] if self._pass_result_scopes else None

    def replace_current_pass_result(self, result) -> None:
        from infernux.renderstack.pass_result import PassResult

        if not self._pass_result_scopes:
            raise RuntimeError("no active pass-result scope")
        if not isinstance(result, PassResult):
            raise TypeError("current pass result must be a PassResult")
        if result._owner_graph is not self:
            raise ValueError("PassResult does not belong to this RenderGraph")
        self._pass_result_scopes[-1] = result

    def resolve_effect_route_policy(self, stages):
        """Resolve mounted route effects without coupling the graph to a scene."""
        from infernux.renderstack.route_policy import RoutePolicy

        stage_ids = tuple(getattr(stage, "stable_id", stage) for stage in stages)
        if not stage_ids:
            return RoutePolicy.INLINE
        if self._effect_route_policy_resolver is None:
            return RoutePolicy.ISOLATE_AND_COMPOSITE
        return RoutePolicy(self._effect_route_policy_resolver(stage_ids))

    def is_effect_stage_active(self, stage) -> bool:
        """Return whether a declared mount point has any enabled slot.

        Activity is intentionally separate from route ownership policy. A
        composite EffectGroup uses its parent image directly; route chains
        additionally partition geometry-bound color and post-process overflow.
        """
        stable_id = getattr(stage, "stable_id", stage)
        if self._effect_stage_active_resolver is not None:
            return bool(self._effect_stage_active_resolver(stable_id))
        try:
            from infernux.renderstack.route_policy import RoutePolicy

            return self.resolve_effect_route_policy((stage,)) is not RoutePolicy.INLINE
        except ValueError:
            return True

    def _scoped_name(self, name: str) -> str:
        raw = str(name)
        return f"{self._name_scopes[-1]}/{raw}" if self._name_scopes else raw

    def _find_texture_exact(self, name: str) -> Optional[TextureHandle]:
        return self._textures_by_name.get(name)

    def _owns_texture(self, handle: TextureHandle) -> bool:
        return self._textures_by_name.get(handle.name) is handle

    def _find_buffer_exact(self, name: str) -> Optional[BufferHandle]:
        return self._buffers_by_name.get(name)

    def _owns_buffer(self, handle: BufferHandle) -> bool:
        return self._buffers_by_name.get(handle.name) is handle

    def _owns_resource(self, handle) -> bool:
        if isinstance(handle, TextureHandle):
            return self._owns_texture(handle)
        return isinstance(handle, BufferHandle) and self._owns_buffer(handle)

    def create_texture(
        self,
        name: str,
        *,
        format: Format = Format.RGBA8_UNORM,
        camera_target: bool = False,
        size: "Optional[Tuple[int, int]]" = None,
        size_divisor: int = 0,
        samples: "Optional[int]" = None,
    ) -> TextureHandle:
        """Create a texture resource.

        Unified method — use keyword args for special textures::

            graph.create_texture("color", camera_target=True)
            graph.create_texture("depth", format=Format.D32_SFLOAT, camera_target=True)
            graph.create_texture("shadow_map", format=Format.D32_SFLOAT, size=(4096, 4096))
            graph.create_texture("bloom_half", size_divisor=2)  # half-res

        Args:
            name: Unique string alias (e.g. ``"color"``, ``"depth"``).
            format: Texture format.
            camera_target: Bind the camera's color or depth attachment. A depth
                format selects depth. The camera provides the actual layout.
            size: (width, height) custom resolution. ``None`` uses the
                scene render target size. Useful for shadow maps.
            size_divisor: Divide scene resolution by this value (>1).
                Mutually exclusive with *size*.
            samples: Texture sample count. ``None`` inherits frame MSAA for
                the camera target and scene-sized depth; other textures default
                to one sample. Explicit values are 0 (inherit), 1, 2, 4, or 8.
        """
        if size is not None and size_divisor > 0:
            raise ValueError(
                f"Texture '{name}' cannot use both size and size_divisor"
            )
        if size is not None:
            if size[0] <= 0 or size[1] <= 0:
                raise ValueError(
                    f"Texture '{name}' size must be positive, got {size}"
                )
        if size_divisor == 1:
            raise ValueError(
                f"Texture '{name}' size_divisor=1 has no effect; use 0 or >1"
            )
        if size_divisor < 0:
            raise ValueError(
                f"Texture '{name}' size_divisor must be >= 0"
            )
        if camera_target and (size is not None or size_divisor):
            raise ValueError(f"Camera attachment '{name}' uses the view dimensions")
        if samples is None:
            samples = (
                0
                if camera_target or (format.is_depth and size is None and size_divisor == 0)
                else 1
            )
        samples = int(samples)
        if samples not in (0, 1, 2, 4, 8):
            raise ValueError(
                f"Texture '{name}' samples must be 0, 1, 2, 4, or 8"
            )
        if camera_target and samples != 0:
            raise ValueError(
                f"Texture '{name}' is a camera target and must inherit frame MSAA"
            )

        resource_name = self._scoped_name(name)
        if (self._find_texture_exact(resource_name) is not None
                or self._find_buffer_exact(resource_name) is not None):
            raise ValueError(
                f"Resource '{resource_name}' already exists in graph '{self._name}'"
            )
        if camera_target and any(t.is_camera_target and t.is_depth == format.is_depth for t in self._textures):
            raise ValueError(f"Camera attachment '{name}' already has a graph name")

        handle = TextureHandle(resource_name, format, is_camera_target=camera_target,
                               size=size, size_divisor=size_divisor, samples=samples)
        self._textures_by_name[resource_name] = handle
        return handle

    def import_texture(self, name: str, texture, *, attachment: str = "color",
                       require_current_write: bool | None = None) -> TextureHandle:
        """Import a persistent RenderTexture attachment or a sampled Texture asset.

        A Texture asset is imported by GUID and is sample-only. Its sampler and
        immutable GPU publication come from the asset import pipeline.
        Bind a Texture3D asset to a ``shader.Color3D`` input.
        ``attachment`` only applies to RenderTexture.

        For RenderTexture, ``color`` is the raster attachment; with MSAA, write it together with
        ``resolve`` using ``write_resolve`` and sample the resolve handle.
        ``depth`` uses the target's depth format and raster sample count.
        At one sample, color and resolve are the same graph identity.
        Input-only color sampling reads the resident image by default.
        Depth and multisample raster imports default to requiring an active
        producer. Set ``require_current_write=True`` to make that requirement
        explicit for any attachment. A missing producer defers the dependent
        view. Use a temporal resource for separate history storage.
        Resize is observed without re-authoring the pipeline.
        """
        from infernux.core.render_texture import RenderTexture
        from infernux.lib import InxTexture

        resource_name = self._scoped_name(name)
        if isinstance(texture, InxTexture):
            if require_current_write:
                raise ValueError("Only a RenderTexture can require a current write")
            if attachment != "color":
                raise ValueError("Texture assets are sample-only and do not expose attachments")
            guid = str(texture.guid).strip()
            if not guid:
                raise ValueError("Cannot import a Texture asset without a GUID")
            dimension = str(texture.dimension).lower()
            if dimension not in {"2d", "3d"}:
                raise ValueError(f"Unsupported Texture asset dimension '{texture.dimension}'")
            width = int(texture.pixel_width)
            height = int(texture.pixel_height)
            depth = int(texture.pixel_depth)
            if width <= 0 or height <= 0 or depth <= 0:
                raise ValueError("Cannot import a Texture asset with empty dimensions")
            occupied = self._find_texture_exact(resource_name) or self._find_buffer_exact(resource_name)
            if occupied is not None and (
                getattr(occupied, "asset_guid", "") != guid
                or bool(getattr(occupied, "is_volume", False)) != (dimension == "3d")
            ):
                raise ValueError(f"Resource '{resource_name}' already exists in graph '{self._name}'")
            if occupied is not None:
                occupied.size = (width, height)
                occupied.depth = depth
                return occupied
            handle = TextureHandle(resource_name, Format.UNDEFINED, size=(width, height), samples=1,
                                   temporal_role=GraphTextureRole.ASSET)
            handle.asset_guid = guid
            handle.depth = depth
            handle.is_volume = dimension == "3d"
            self._textures_by_name[resource_name] = handle
            return handle

        if not isinstance(texture, RenderTexture):
            raise TypeError("import_texture requires an Infernux RenderTexture or Texture asset")
        attachments = {"color": GraphTextureAttachment.COLOR, "depth": GraphTextureAttachment.DEPTH,
                       "resolve": GraphTextureAttachment.RESOLVE}
        if attachment not in attachments:
            raise ValueError("RenderTexture attachment must be 'color', 'depth', or 'resolve'")
        handle = TextureHandle(resource_name, Format.UNDEFINED)
        try:
            handle._bind_render_texture(texture._native, attachments[attachment], require_current_write)
        except ValueError as error:
            owners = [item.render_texture for item in self._textures if item.render_texture is not None]
            raise _RenderTextureImportError(str(error), (*owners, texture)) from error
        handle._render_texture = texture
        occupied = self._find_texture_exact(resource_name) or self._find_buffer_exact(resource_name)
        if occupied is not None and (getattr(occupied, "render_texture", None) is not texture or
                                     occupied.attachment != handle.attachment):
            raise ValueError(f"Resource '{resource_name}' already exists in graph '{self._name}'")
        for existing in self._textures:
            if existing.render_texture is texture and existing.attachment == handle.attachment:
                existing.require_current_write |= handle.require_current_write
                return existing
        self._textures_by_name[resource_name] = handle
        return handle

    def create_temporal_history(
        self,
        name: str,
        *,
        format: Format = Format.RGBA16_SFLOAT,
        size: Optional[Tuple[int, int]] = None,
        size_divisor: int = 0,
    ) -> Tuple[TextureHandle, TextureHandle]:
        """Create a per-view, single-sample history read/write pair.

        The native renderer owns and ping-pongs both images. They survive
        ordinary graph execution but are invalidated by view/target changes.
        The first read after invalidation is zero. Write the output every
        execution with a raster, copy or storage-image Work pass. Camera jitter is a
        separate explicit request via set_temporal_jitter().
        """
        if format.is_depth:
            raise ValueError("temporal history must use a color format")
        local_name = str(name or "").strip()
        if not local_name:
            raise ValueError("temporal history name cannot be empty")
        base = self._scoped_name(local_name)
        read_name = f"{base}/read"
        write_name = f"{base}/write"
        if any(self._find_texture_exact(n) is not None or self._find_buffer_exact(n) is not None
               for n in (read_name, write_name)):
            raise ValueError(f"Temporal history '{base}' already exists")
        read = self.create_texture(f"{local_name}/read", format=format, size=size,
                                   size_divisor=size_divisor, samples=1)
        write = self.create_texture(f"{local_name}/write", format=format, size=size,
                                    size_divisor=size_divisor, samples=1)
        read.role = GraphTextureRole.TEMPORAL_READ
        write.role = GraphTextureRole.TEMPORAL_WRITE
        read.temporal_key = write.temporal_key = base
        return read, write

    def _scene_radiance_history(self):
        if self._scene_radiance is None:
            self._scene_radiance = self.create_temporal_history("_scene_radiance")
            # Screen rays reuse this estimate through continuous lighting changes.
            # A ray-world reset also invalidates the light carried by the prior image.
            for texture in self._scene_radiance:
                texture._depends_on_ray_world = True
                texture._responds_to_ray_lighting = True
        return self._scene_radiance

    def _unwritten_scene_radiance_history(self):
        if self._scene_radiance is not None:
            write = self._scene_radiance[1].name
            if not any(write in p._write_colors.values() for p in self._passes):
                return self._scene_radiance
        return None

    def _record_scene_radiance(self, color: TextureHandle | None = None) -> None:
        history = self._unwritten_scene_radiance_history()
        if history is None:
            return
        if color is None:
            scene = self.current_pass_result
            color = scene.sample("color") if scene is not None and scene.has("color") else self.get_texture("color")
        with self.add_pass("Record Scene Radiance") as record:
            record.set_texture("source_tex", color)
            record.write_color(history[1])
            record.fullscreen_quad("infernux/internal/fullscreen_copy")

    def get_texture(self, name: str) -> Optional[TextureHandle]:
        """Look up a texture by its string alias.

        Returns:
            ``TextureHandle`` or ``None`` if not found.
        """
        exact = self._find_texture_exact(str(name))
        if exact is not None or not self._name_scopes:
            return exact
        return self._find_texture_exact(self._scoped_name(name))

    def create_buffer(
        self,
        name: str,
        byte_size: int,
        *,
        storage: bool = True,
        indirect: bool = False,
        transfer_source: bool = False,
        transfer_destination: bool = False,
    ) -> BufferHandle:
        """Create a transient graph buffer with backend-neutral usage flags."""
        if byte_size <= 0:
            raise ValueError(f"Buffer '{name}' byte_size must be positive")
        resource_name = self._scoped_name(name)
        if (self._find_texture_exact(resource_name) is not None
                or self._find_buffer_exact(resource_name) is not None):
            raise ValueError(f"Resource '{resource_name}' already exists in graph '{self._name}'")
        usage = int(GraphBufferUsage.NONE)
        if storage:
            usage |= int(GraphBufferUsage.STORAGE)
        if indirect:
            usage |= int(GraphBufferUsage.INDIRECT)
        if transfer_source:
            usage |= int(GraphBufferUsage.TRANSFER_SOURCE)
        if transfer_destination:
            usage |= int(GraphBufferUsage.TRANSFER_DESTINATION)
        if usage == int(GraphBufferUsage.NONE):
            raise ValueError(f"Buffer '{name}' must declare at least one usage")
        handle = BufferHandle(resource_name, int(byte_size), usage)
        self._buffers_by_name[resource_name] = handle
        return handle

    def create_view_light_list(self, name: str = "light_list") -> BufferHandle:
        """Expose this View's camera-local canonical light storage buffer.

        The handle is read-only and frame-slot backed by SceneRenderGraph. Its
        owner and byte range are resolved natively for the active camera frame;
        no transient or CPU mirror is allocated by the Python graph.
        """
        return self._create_frame_buffer(name, _GraphFrameBuffer.VIEW_LIGHTS)

    def _create_world_surface_records(self) -> BufferHandle:
        return self._create_world_buffer("surface_records", _GraphFrameBuffer.WORLD_SURFACES)

    def _create_world_ray_geometry(self) -> BufferHandle:
        """Request read-only uvec4 words for the native view's frozen World.

        A pending build holds that view's admission. A terminal unavailable
        page has its own status and must not be traced as an empty World.
        """
        return self._create_world_buffer("world_ray_geometry", _GraphFrameBuffer.WORLD_RAY_GEOMETRY)

    def _create_world_ray_meshes(self) -> BufferHandle:
        return self._create_world_buffer("world_ray_meshes", _GraphFrameBuffer.WORLD_RAY_MESHES)

    def _create_world_ray_lit(self) -> dict[str, BufferHandle | TextureHandle]:
        inputs = {
            "world_ray_geometry": self._create_world_ray_geometry(),
            "world_ray_meshes": self._create_world_ray_meshes(),
            "ray_lit_materials": self._create_world_buffer("ray_lit_materials", _GraphFrameBuffer.WORLD_RAY_LIT_MATERIALS),
        }
        for name, role, format in (
            ("ray_color_pages", GraphTextureRole.WORLD_RAY_COLOR_PAGES, Format.RGBA8_SRGB),
            ("ray_data_pages", GraphTextureRole.WORLD_RAY_DATA_PAGES, Format.RGBA8_UNORM),
        ):
            page = next((texture for texture in self._textures if texture.role == role), None)
            if page is None:
                resource_name = self._scoped_name(name)
                if self._find_texture_exact(resource_name) is not None or self._find_buffer_exact(resource_name) is not None:
                    raise ValueError(f"Resource '{resource_name}' already exists in graph '{self._name}'")
                page = TextureHandle(resource_name, format, temporal_role=role)
                self._textures_by_name[resource_name] = page
            inputs[name] = page
        return inputs

    def _create_world_buffer(self, name, source) -> BufferHandle:
        for buffer in self._buffers:
            if buffer._frame_buffer == source:
                return buffer
        return self._create_frame_buffer(name, source)

    def _create_frame_buffer(self, name: str, source) -> BufferHandle:
        handle = self.create_buffer(name, 16)
        handle._frame_buffer = source
        return handle

    def export_buffer(self, buffer, *, shape=None, dtype=None) -> BufferHandle:
        """Publish the final value of an owned buffer after real submission.

        A capture is requested from a concrete view with capture_buffer().
        No transfer or per-frame snapshot occurs without a capture. Intermediate
        pass values require an explicit copy into a separate exported buffer.
        """
        import math
        import numpy as np
        from infernux.lib import ComputeBufferDesc, ComputeScalarType

        handle = self.get_buffer(buffer.name if isinstance(buffer, BufferHandle) else str(buffer))
        if (handle is None or isinstance(buffer, BufferHandle) and handle is not buffer
                or handle._frame_buffer != _GraphFrameBuffer.NONE):
            raise ValueError("export_buffer requires this graph's owned/imported numerical buffer")
        native = handle.compute_buffer
        if native is not None:
            count, scalar, lanes = native.element_count, native.scalar_type, native.lanes
        elif handle._work_binding is not None:
            count, scalar, lanes, _, _usage = handle._work_binding._native.slots[handle._work_slot]
        else:
            scalar = "float32" if dtype is None else np.dtype(dtype).name
            lanes = 1
            count = handle.byte_size // np.dtype(scalar).itemsize
        scalar = np.dtype(scalar)
        if scalar.name not in {"float32", "int32", "uint32", "int64"} or (dtype is not None and np.dtype(dtype) != scalar):
            raise TypeError("buffer export dtype must match its supported numerical storage")
        shape = (handle.byte_size // scalar.itemsize,) if shape is None else tuple(index(value) for value in shape)
        if (not shape or any(value <= 0 for value in shape) or handle.byte_size % scalar.itemsize
                or math.prod(shape) * scalar.itemsize != handle.byte_size):
            raise ValueError("buffer export shape must cover its complete logical byte range")
        layout = ComputeBufferDesc()
        layout.element_count, layout.scalar_type, layout.lanes = count, getattr(ComputeScalarType, scalar.name.upper()), lanes
        handle._export_layout, handle._export_shape = layout, shape
        return handle

    def bind_work(self, name: str, work, *, inputs: Optional[Mapping[str, BufferHandle]] = None) -> WorkBinding:
        """Bind a common GPU work recipe; no work executes during this call.

        Input overrides reuse an earlier graph work's true allocation or an
        imported read-only owner. Other graph buffers need an explicit copy.
        The current graph must completely write private inputs before use.
        """
        from infernux.compute import Work
        import numpy as np

        if not isinstance(work, Work):
            raise TypeError("bind_work requires compute.Work")
        if work.device != "gpu":
            raise ValueError("render graph Work requires GPU buffers")
        native = work._require_open()
        binding_name = self._scoped_name(str(name).strip())
        if not str(name).strip() or any(binding.name == binding_name for binding in self._work_bindings):
            raise ValueError("work binding name must be nonempty and unique")
        overrides = dict(inputs or {})
        ports = tuple(native.ports)
        valid_inputs = {port[0] for port in ports if port[4]}
        if overrides.keys() - valid_inputs:
            raise ValueError("work input bindings contain an unknown input port")
        for source in overrides.values():
            if not isinstance(source, BufferHandle) or not self._owns_buffer(source):
                raise ValueError("work inputs must be buffer handles from this graph")
            if source._work_binding is None and source._imported_buffer is None and source._export_layout is None:
                raise ValueError("work input overrides require a real compute allocation; copy transient buffers explicitly")
        binding = WorkBinding(binding_name, self, native, overrides)
        usage = int(GraphBufferUsage.STORAGE) | int(GraphBufferUsage.UNIFORM)
        usage |= int(GraphBufferUsage.TRANSFER_SOURCE) | int(GraphBufferUsage.TRANSFER_DESTINATION)
        resources = []
        for slot, (count, _scalar, lanes, _external, extra_usage) in enumerate(native.slots):
            slot_usage = usage | (extra_usage & int(GraphBufferUsage.INDIRECT))
            handle = BufferHandle(f"{binding_name}/__slot{slot}", count * lanes * np.dtype(_scalar).itemsize, slot_usage)
            handle._work_binding, handle._work_slot = binding, slot
            binding._slots.append(handle)
            resources.append(handle)
        for port_name, slot, offset, length, is_input in ports:
            handle = BufferHandle(f"{binding_name}/{'input' if is_input else 'output'}/{port_name}", length,
                                  binding._slots[slot].usage)
            handle.byte_offset = offset
            handle._work_binding, handle._work_slot = binding, slot
            binding._ports[(port_name, is_input)] = handle
            resources.append(handle)
            if is_input and port_name in overrides:
                source = overrides[port_name]
                if source.byte_offset != offset or source.byte_size != length:
                    raise ValueError("work input override must match the prepared port's byte range")
                previous = binding._input_sources.get(slot)
                if previous is None:
                    binding._input_sources[slot] = source
        additions = {}
        for handle in resources:
            if handle.name in additions or handle.name in self._textures_by_name or handle.name in self._buffers_by_name:
                raise ValueError(f"Resource '{handle.name}' already exists")
            additions[handle.name] = handle
        self._buffers_by_name.update(additions)
        self._work_bindings.append(binding)
        return binding

    def import_buffer(self, name: str, buffer) -> BufferHandle:
        """Import a 32-bit scalar/vector GPU Buffer, view or BufferInput.

        The entire logical range must have accepted initialization. This does not flush pending
        compute work or wait for GPU completion. Shader Buffer inputs carry
        the logical offset and length alongside an aligned device binding;
        tightly packed views, including vec3, require no hidden copy.
        Ordinary buffers share live storage. BufferInput captures a published
        immutable value for each execution.
        """
        resource_name = self._scoped_name(name)
        if (self._find_texture_exact(resource_name) is not None
                or self._find_buffer_exact(resource_name) is not None):
            raise ValueError(f"Resource '{resource_name}' already exists in graph '{self._name}'")
        if isinstance(buffer, BufferInput):
            description = buffer._layout
            byte_size = description.byte_length
        else:
            from infernux.compute import _flush_coalesced

            buffer = _unwrap_gpu_buffer_candidate(buffer)
            description = _describe_imported_buffer(buffer)
            _flush_coalesced(getattr(buffer, "_host", None))
            byte_size = buffer.nbytes
            if int(buffer._native.last_write_serial) == 0:
                raise ValueError("import_buffer requires an accepted producer; pending compute work is not ready")
            if not buffer._native.has_initialized_range(description.byte_offset, byte_size):
                raise ValueError("import_buffer requires a fully initialized logical range")
        handle = BufferHandle(resource_name, byte_size, int(GraphBufferUsage.STORAGE))
        handle.byte_offset = description.byte_offset
        handle._imported_buffer = buffer
        self._buffers_by_name[resource_name] = handle
        return handle

    def get_buffer(self, name: str) -> Optional[BufferHandle]:
        """Look up a graph buffer by alias."""
        exact = self._find_buffer_exact(str(name))
        if exact is not None or not self._name_scopes:
            return exact
        return self._find_buffer_exact(self._scoped_name(name))

    # ---- Query helpers ----

    def has_pass(self, name: str) -> bool:
        """Check if a pass with *name* has already been added."""
        raw = str(name)
        scoped = self._scoped_name(raw)
        return any(p._name == raw or p._name == scoped for p in self._passes)

    def has_injection_point(self, name: str) -> bool:
        """Check if an injection point with *name* has been declared."""
        return any(ip.name == name for ip in self._injection_points_list)

    def has_effect_stage(self, stable_id: str) -> bool:
        """Return whether an exact stage ID is declared."""
        return any(stage.stable_id == stable_id for stage in self._effect_stages_list)

    # ---- Injection points ----

    def injection_point(
        self,
        name: str,
        *,
        display_name: str = "",
        resources: Optional[set] = None,
    ) -> None:
        """Declare an injection point at the current topology position.

        Pipeline authors use injection points to name stable topology boundaries.
        User-facing effects bind only to explicit EffectStages.

        Args:
            name: Unique identifier (e.g. ``"after_opaque"``).
            display_name: Editor label (auto-generated from *name* if empty).
            resources: Guaranteed-available resource names at this point.
        """
        from infernux.renderstack.injection_point import InjectionPoint

        ip = InjectionPoint(
            name=name,
            display_name=display_name or name.replace("_", " ").title(),
            resource_state=resources if resources is not None else {"color", "depth"},
        )
        self._injection_points_list.append(ip)
        self._record_topology("ip", ip.display_name)

        if self._injection_callback is not None:
            self._injection_callback(name)

    # ---- Pipeline-declared user EffectStages ----

    def effect_stage(
        self,
        stable_id: str,
        *,
        scope="composite",
        display_name: str = "",
        inputs=None,
        outputs=None,
        capabilities=None,
    ):
        """Declare one stable user-facing RenderEffect attachment stage.

        The stage is topology, not scene data. A RenderStack may bind ordered
        slots to this declaration but cannot invent additional stages.
        """
        from infernux.renderstack.effect_stage import (
            EffectResourceContract,
            EffectStage,
        )

        stage = EffectStage(
            stable_id=stable_id,
            scope=scope,
            display_name=display_name,
            contract=EffectResourceContract(
                inputs=frozenset(inputs or ()),
                outputs=frozenset(outputs or ()),
                capabilities=frozenset(capabilities or ()),
            ),
        )
        if self.has_effect_stage(stage.stable_id):
            raise ValueError(
                f"EffectStage IDs must be unique in graph '{self._name}': "
                f"{stage.stable_id!r}"
            )

        self._effect_stages_list.append(stage)
        self._record_topology("effect_stage", stage.stable_id)
        if self._effect_stage_callback is not None:
            self._effect_stage_callback(stage)
        return stage

    def effects(self, stable_id: str, **kwargs):
        """Pipeline-author shorthand for :meth:`effect_stage`."""
        return self.effect_stage(stable_id, **kwargs)

    # ---- Convenience: Camera UI + post-process + Screen UI sections ----

    def camera_ui_section(self, *, resources: "set | None" = None,
                          world_ui_layer_mask: int = 0xffffffff) -> None:
        """Draw Camera UI and expose the composite immediately afterwards."""
        res = resources or {"color"}
        self._record_scene_radiance()
        if not self.has_pass("_WorldUI"):
            depth = next((tex for tex in self._textures if tex.is_camera_target and tex.is_depth), None)
            if depth is None:
                raise ValueError("Camera UI requires a declared camera depth attachment")
            with self.add_pass("_WorldUI") as p:
                p.write_color("color")
                p.write_depth(depth)
                p.draw_world_ui(layer_mask=world_ui_layer_mask)
        # Depth-of-field and other scene effects can include projected labels
        # without processing the camera's foreground controls.
        if not self.has_effect_stage("after_world_ui"):
            self.effects(
                "after_world_ui",
                scope="composite",
                display_name="After World UI",
                inputs=res,
                outputs={"color"},
                capabilities={"fullscreen"},
            )
        if not self.has_pass("_ScreenUI_Camera"):
            with self.add_pass("_ScreenUI_Camera") as p:
                p.write_color("color")
                p.draw_screen_ui(list="camera")

        if not self.has_effect_stage("after_camera_ui"):
            self.effects(
                "after_camera_ui",
                scope="composite",
                display_name="After Camera UI",
                inputs=res,
                outputs={"color"},
                capabilities={"fullscreen"},
            )

    def screen_ui_overlay_section(self, *, resources: "set | None" = None) -> None:
        """Encode the scene for display, draw Screen UI, then expose it."""
        res = resources or {"color"}
        self.display_encode_section()

        if not self.has_pass("_ScreenUI_Overlay"):
            with self.add_pass("_ScreenUI_Overlay") as p:
                p.write_color("color")
                p.draw_screen_ui(list="overlay")

        if not self.has_effect_stage("after_screen_ui"):
            self.effects(
                "after_screen_ui",
                scope="composite",
                display_name="After Screen UI",
                inputs=res,
                outputs={"color"},
                capabilities={"fullscreen", "display_space"},
            )

    def screen_ui_section(self, *, resources: "set | None" = None,
                          world_ui_layer_mask: int = 0xffffffff) -> None:
        """Insert the canonical Camera UI, post-process and Screen UI tail.

        This is a convenience shortcut that emits::

            _WorldUI                  (draw_world_ui, layer-filtered)
            after_world_ui            (effect stage)
            _ScreenUI_Camera          (draw_screen_ui list="camera")
            after_camera_ui           (effect stage)
            before_post_process       (legacy injection point)
            final                     (effect stage)
            after_post_process        (legacy injection point)
            _DisplayEncode            (linear to display encoding)
            _ScreenUI_Overlay         (draw_screen_ui list="overlay")
            after_screen_ui           (effect stage, display space)

        Custom pipelines can call this at the desired topology position. The
        low-level helper is explicit, while RenderStack finalization appends
        the display-space Screen UI tail when a custom pipeline omits it.

        Override behavior: each element is only inserted when missing, so
        users may pre-declare one or more reserved names and let this method
        fill the rest without duplication.

        Args:
            resources: Resource set advertised to injection points.
                       Defaults to ``{"color"}``.
            world_ui_layer_mask: GameObject layers drawn by the inserted World
                                 UI pass. Defaults to all layers. Predeclared
                                 passes retain their own masks.
        """
        res = resources or {"color"}
        self.camera_ui_section(resources=res, world_ui_layer_mask=world_ui_layer_mask)

        if not self.has_injection_point("before_post_process"):
            self.injection_point("before_post_process", resources=res)
        if not self.has_effect_stage("final"):
            self.effects(
                "final",
                scope="composite",
                display_name="Final Post Processing",
                inputs=res,
                outputs={"color"},
                capabilities={"fullscreen", "hdr_to_display"},
            )
        if not self.has_injection_point("after_post_process"):
            self.injection_point("after_post_process", resources=res)

        self.screen_ui_overlay_section(resources=res)

    def display_encode_section(self) -> None:
        """Insert the built-in linear → sRGB display-encode passes.

        Standard pipelines use this tail for UNORM display surfaces. It also
        declares these output textures as display-encoded. Standalone custom
        graphs may keep linear output; the display consumer then encodes it.

        Its underscore-prefixed passes and temporary texture are private; custom
        post processing should use the public color resource/effect stages.

        Idempotent: calling it twice (e.g. from ``screen_ui_section`` and the
        RenderStack build safety net) inserts the passes only once.
        """
        if self.has_pass("_DisplayEncode"):
            return

        color = self.get_texture("color")
        self._linear_output = color.name
        encoded = self.create_texture("_display_encode", format=Format.RGBA16_SFLOAT)
        with self.add_pass("_DisplayEncode") as encode:
            encode.set_texture("source_tex", color)
            encode.write_color(encoded)
            encode.fullscreen_quad("infernux/internal/display_encode")
        with self.add_pass("_DisplayEncode_Commit") as commit:
            commit.set_texture("source_tex", encoded)
            commit.write_color(color)
            commit.fullscreen_quad("infernux/internal/fullscreen_copy")
        # Remember our builders, so compilation never guesses whether a user's
        # similarly named or subsequently edited pass is a standard copy.
        self._standard_display_tail = (color, encoded, tuple(
            (p, {key: value.copy() if isinstance(value, (dict, list)) else value
                 for key, value in vars(p).items()}) for p in (encode, commit)
        ))
        self._display_encoded_outputs.update((encoded.name, color.name))

    # ---- Pass management ----

    def add_pass(self, name: str) -> RenderPassBuilder:
        """Add a render pass to the graph.

        Returns a ``RenderPassBuilder`` (also a context manager) that you
        use to configure the pass::

            with graph.add_pass("OpaquePass") as p:
                p.write_color("color")
                p.write_depth("depth")
                p.draw_renderers(queue_range=(0, 2500))

        The pass is appended to the topology sequence automatically.
        """
        return self._add_typed_pass(name, "raster")

    def _add_typed_pass(self, name: str, pass_type: str, *, order=None) -> RenderPassBuilder:
        pass_name = self._scoped_name(name)
        builder = RenderPassBuilder(pass_name, graph=self, pass_type=pass_type)
        self._passes.append(builder)
        builder._order = order if order is not None else self._next_order()
        self._topology.append((builder._order, "pass", pass_name))
        return builder

    def add_copy_pass(self, name: str) -> RenderPassBuilder:
        """Add a transfer-domain texture or buffer copy pass."""
        return self._add_typed_pass(name, "copy")

    def add_compute_pass(self, name: str, *, async_compute: bool = True) -> RenderPassBuilder:
        """Add common GPU work to the current graphics graph."""
        builder = self._add_typed_pass(name, "compute")
        builder._async_compute = bool(async_compute)
        return builder

    def add_present_pass(self, name: str) -> RenderPassBuilder:
        """Add the final graph export pass."""
        return self._add_typed_pass(name, "present")

    def remove_pass(self, name: str) -> "RenderPassBuilder | None":
        """Remove a pass by name and return it, or ``None`` if not found.

        Also removes the corresponding topology entry.
        """
        removed = None
        for i, p in enumerate(self._passes):
            if p._name == name:
                removed = self._passes.pop(i)
                break
        if removed is not None:
            for i, (_, kind, label) in enumerate(self._topology):
                if kind == "pass" and label == name:
                    self._topology.pop(i)
                    break
        return removed

    def append_pass(self, builder: "RenderPassBuilder") -> None:
        """Re-append a previously removed pass at the end of the topology."""
        if not isinstance(builder, RenderPassBuilder) or builder._graph is not self:
            raise ValueError("RenderPassBuilder does not belong to this RenderGraph")
        self._passes.append(builder)
        builder._order = self._record_topology("pass", builder._name)

    # ---- Output ----

    def set_output(self, texture, *, display_encoded: bool | None = None) -> None:
        """Mark a texture as the final graph output.

        Args:
            texture: Texture alias (``str``) or ``TextureHandle``.
            display_encoded: Declare display-encoded sampled color. Standard
                display encoding declares this automatically; custom outputs
                remain linear unless explicitly declared.
        """
        if isinstance(texture, str):
            handle = self.get_texture(texture)
            if handle is None:
                raise ValueError(
                    f"set_output: Texture '{texture}' not found in graph "
                    f"'{self._name}'"
                )
            self._output = handle.name
        else:
            if not isinstance(texture, TextureHandle) or not self._owns_texture(texture):
                raise ValueError("set_output: TextureHandle does not belong to this RenderGraph")
            self._output = texture.name
        if display_encoded is not None:
            if display_encoded:
                self._display_encoded_outputs.add(self._output)
            else:
                self._display_encoded_outputs.discard(self._output)

    # ---- Validation & finalization ----

    def validate_no_ip_before_first_pass(self) -> None:
        """Reject user extension points that precede the first render pass.

        The new API forbids IPs before the very first pass (use
        ``after_opaque`` etc. instead).
        """
        for kind, _label in self.topology_sequence:
            if kind == "pass":
                return  # first entry is a pass — OK
            if kind in {"ip", "effect_stage"}:
                raise ValueError(
                    f"Graph '{self._name}': {kind} declared before the first "
                    "pass. This user extension point requires an upstream result."
                )

    def _validate_graph(self, passes) -> None:
        self.validate_no_ip_before_first_pass()

        texture_map = self._textures_by_name
        buffer_map = self._buffers_by_name
        pass_names = set()

        for tex in self._textures:
            if tex.size is not None and tex.size_divisor > 0:
                raise ValueError(
                    f"Texture '{tex.name}' cannot use both size and size_divisor"
                )
            if tex.size_divisor == 1:
                raise ValueError(
                    f"Texture '{tex.name}' size_divisor=1 has no effect; use 0 or >1"
                )

        produced = set()
        for p in passes:
            if p._name in pass_names:
                raise ValueError(
                    f"Graph '{self._name}' contains duplicate pass name '{p._name}'"
                )
            pass_names.add(p._name)
            self._validate_pass(p, texture_map, buffer_map)
            if p._action == "fullscreen_quad":
                loads = []
                if (p._alpha_blend or p._depth_test is not None) and p._clear_color is None:
                    loads.extend(p._write_colors.values())
                if p._write_depth is not None and p._clear_depth is None:
                    loads.append(p._write_depth)
                for name in loads:
                    if name not in produced and texture_map[name].temporal_role != GraphTextureRole.PERSISTENT:
                        raise ValueError(f"Fullscreen pass '{p._name}' must clear or load an earlier output: {name}")
            produced.update(p._write_colors.values())
            if p._write_depth is not None:
                produced.add(p._write_depth)
            if p._resolve_color is not None:
                produced.add(p._resolve_color)
            if p._action in ("copy_texture", "copy_buffer_to_texture"):
                produced.add(p._destination_resource)

        if self._output is not None and self._output not in texture_map:
            raise ValueError(
                f"Graph '{self._name}' output '{self._output}' does not exist"
            )
        if self._output is not None and texture_map[self._output]._is_sampled_import:
            raise ValueError("A sampled texture import cannot be the graph output")

    def _validate_pass(
        self,
        p: RenderPassBuilder,
        texture_map: Dict[str, TextureHandle],
        buffer_map: Dict[str, BufferHandle],
    ) -> None:
        pass_type = _PASS_TYPES.get(p._pass_type)
        if pass_type is None or p._action not in pass_type[1]:
            raise ValueError(
                f"Pass '{p._name}' action '{p._action}' is invalid for {p._pass_type} pass"
            )
        if p._pass_type != "raster" and (
            p._write_colors or p._write_depth is not None
            or p._resolve_color is not None
            or p._clear_color is not None or p._clear_depth is not None
            or (p._reads and p._pass_type != "compute")
        ):
            raise ValueError(
                f"Pass '{p._name}' uses raster texture attachments in a {p._pass_type} pass"
            )
        if p._action == "draw_shadow_casters" and p._write_colors:
            raise ValueError(
                f"Pass '{p._name}' is depth-only and cannot write color targets"
            )

        if p._clear_depth is not None and p._write_depth is None:
            raise ValueError(
                f"Pass '{p._name}' clears depth but has no depth output"
            )

        if p._action == "fullscreen_quad":
            slots = sorted(p._write_colors)
            if not slots or slots != list(range(len(slots))):
                raise ValueError(f"Fullscreen pass '{p._name}' requires contiguous color outputs starting at slot 0")
            if p._depth_test is not None and p._write_depth is None:
                raise ValueError(f"Fullscreen pass '{p._name}' requires a depth output for depth_test")
            if p._write_depth is not None and (p._write_depth in p._reads or p._write_depth in p._input_bindings.values()):
                raise ValueError(f"Fullscreen pass '{p._name}' cannot sample its attached depth; copy it first")
        elif p._depth_test is not None or p._depth_write or p._alpha_blend:
            raise ValueError(f"Pass '{p._name}' uses fullscreen state with another draw action")

        if p._action == "draw_renderers":
            slots = sorted(p._write_colors)
            if slots != list(range(len(slots))):
                raise ValueError(
                    f"Pass '{p._name}' color slots must be contiguous from zero"
                )
            if p._material_pass == "depth":
                if p._write_colors or p._write_depth is None:
                    raise ValueError(
                        f"Depth pass '{p._name}' requires one depth output and no color outputs"
                    )
            elif p._material_pass == "picking":
                colors = [texture_map[name] for _, name in sorted(p._write_colors.items())]
                if len(colors) != 1 or colors[0].format != Format.RG32_UINT or p._write_depth is None:
                    raise ValueError(
                        f"Picking pass '{p._name}' requires RG32_UINT color[0] and a depth output"
                    )
            elif p._material_pass == "ray_surface":
                colors = [texture_map[name] for _, name in sorted(p._write_colors.items())]
                if (
                    len(colors) != 2
                    or colors[0].format != Format.RGBA32_UINT
                    or colors[1].format != Format.RG16_SFLOAT
                    or p._write_depth is None
                ):
                    raise ValueError(
                        f"Ray surface pass '{p._name}' requires RGBA32_UINT color[0], RG16_SFLOAT color[1], and a depth output"
                    )
                if (
                    any((c.samples or self._msaa_samples) != 1 for c in colors)
                    or texture_map[p._write_depth].format != Format.D32_SFLOAT
                ):
                    raise ValueError(f"Ray surface pass '{p._name}' requires 1× attachments and D32_SFLOAT depth")
            elif p._material_pass in ("motion", "normal"):
                expected = Format.RG16_SFLOAT if p._material_pass == "motion" else Format.RGBA16_SFLOAT
                color = texture_map[p._write_colors[0]] if len(p._write_colors) == 1 else None
                depth_reads = [texture_map[name] for name in p._reads if texture_map[name].is_depth]
                if (
                    color is None or color.is_depth
                    or (not color.is_camera_target and color.format != expected)
                    or len(depth_reads) != 1
                    or p._write_depth is not None
                ):
                    raise ValueError(
                        f"{p._material_pass.title()} pass '{p._name}' requires one {expected.name} color output, "
                        "one readable depth texture, and no depth write"
                    )
            elif not p._write_colors:
                raise ValueError(
                    f"Material pass '{p._name}' requires at least one color output"
                )

        for buffer_name, _access in p._buffer_accesses:
            buffer = buffer_map.get(buffer_name)
            if buffer is None:
                raise ValueError(
                    f"Pass '{p._name}' references unknown buffer '{buffer_name}'"
                )
            _, required_usage = _BUFFER_ACCESSES[_access]
            if not buffer.usage & int(required_usage):
                raise ValueError(
                    f"Pass '{p._name}' buffer '{buffer_name}' does not declare "
                    f"the usage required by '{_access}'"
                )

        if p._action == "copy_texture":
            if p._source_resource not in texture_map or p._destination_resource not in texture_map:
                raise ValueError(f"Copy pass '{p._name}' references an unknown texture")
            if p._source_resource == p._destination_resource:
                raise ValueError(f"Copy pass '{p._name}' requires distinct textures")
            source = texture_map[p._source_resource]
            destination = texture_map[p._destination_resource]
            if source._is_sampled_import or destination._is_sampled_import:
                raise ValueError(f"Copy pass '{p._name}' cannot use a sample-only Texture asset")
            if ((source.is_camera_target and not source.is_depth)
                    or (destination.is_camera_target and not destination.is_depth)):
                raise ValueError(
                    f"Copy pass '{p._name}' requires transient textures; use present() "
                    "or a fullscreen pass for a camera target"
                )
            if (source.is_depth != destination.is_depth
                    or (not (source.is_camera_target or destination.is_camera_target)
                        and source.format != destination.format)):
                raise ValueError(f"Copy pass '{p._name}' requires matching texture formats")
            if source.samples and destination.samples and source.samples != destination.samples:
                raise ValueError(f"Copy pass '{p._name}' requires matching sample counts; use an explicit resolve")
        elif p._action == "copy_buffer":
            if p._source_resource not in buffer_map or p._destination_resource not in buffer_map:
                raise ValueError(f"Copy pass '{p._name}' references an unknown buffer")
            if p._source_resource == p._destination_resource:
                raise ValueError(f"Copy pass '{p._name}' requires distinct buffers")
            maximum = min(
                buffer_map[p._source_resource].byte_size,
                buffer_map[p._destination_resource].byte_size,
            )
            if p._copy_bytes > maximum:
                raise ValueError(f"Copy pass '{p._name}' exceeds the smaller buffer")
        elif p._action in ("copy_texture_to_buffer", "copy_buffer_to_texture"):
            to_buffer = p._action == "copy_texture_to_buffer"
            texture = texture_map.get(p._source_resource if to_buffer else p._destination_resource)
            buffer = buffer_map.get(p._destination_resource if to_buffer else p._source_resource)
            if texture is None or buffer is None:
                raise ValueError(f"Copy pass '{p._name}' references an unknown resource")
            _validate_texture_buffer_copy(texture, buffer, to_buffer,
                                          (p._copy_width, p._copy_height) if to_buffer else None,
                                          p._copy_buffer_offset)
        elif p._action == "compute_work":
            if not any(binding.name == p._work_binding for binding in self._work_bindings):
                raise ValueError("compute_work references an unknown work binding")
        elif p._action == "present" and p._source_resource not in texture_map:
            raise ValueError(f"Present pass '{p._name}' references an unknown texture")
        elif p._action == "present" and texture_map[p._source_resource].is_depth:
            raise ValueError(f"Present pass '{p._name}' cannot export a depth texture")

        for read_name in p._reads:
            if read_name not in texture_map:
                raise ValueError(
                    f"Pass '{p._name}' reads unknown texture '{read_name}'"
                )

        for slot, tex_name in p._write_colors.items():
            tex = texture_map.get(tex_name)
            if tex is None:
                raise ValueError(
                    f"Pass '{p._name}' writes unknown color target '{tex_name}'"
                )
            if tex.is_depth:
                raise ValueError(
                    f"Pass '{p._name}' writes depth texture '{tex_name}' as color[{slot}]"
                )
            if tex._is_sampled_import:
                raise ValueError(f"Pass '{p._name}' cannot write sample-only Texture asset '{tex_name}'")

        if p._write_depth is not None:
            tex = texture_map.get(p._write_depth)
            if tex is None:
                raise ValueError(
                    f"Pass '{p._name}' writes unknown depth target '{p._write_depth}'"
                )
            if not tex.is_depth:
                raise ValueError(
                    f"Pass '{p._name}' writes color texture '{p._write_depth}' as depth"
                )
            if tex._is_sampled_import:
                raise ValueError(f"Pass '{p._name}' cannot write sample-only Texture asset '{p._write_depth}'")

        attachment_names = list(p._write_colors.values())
        if p._write_depth is not None:
            attachment_names.append(p._write_depth)
        attachment_samples = {
            (
                self._msaa_samples
                if texture_map[name].samples == 0 and self._msaa_samples > 0
                else texture_map[name].samples
            )
            for name in attachment_names
        }
        known_attachment_samples = {value for value in attachment_samples if value > 0}
        if len(known_attachment_samples) > 1:
            raise ValueError(
                f"Pass '{p._name}' attachments use different sample counts: "
                f"{sorted(known_attachment_samples)}"
            )

        if p._resolve_color is not None:
            resolve = texture_map.get(p._resolve_color)
            if resolve is None:
                raise ValueError(
                    f"Pass '{p._name}' resolves into unknown texture '{p._resolve_color}'"
                )
            if resolve.is_depth or resolve.is_camera_target:
                raise ValueError(
                    f"Pass '{p._name}' resolve target must be a non-camera color texture"
                )
            if resolve._is_sampled_import:
                raise ValueError(f"Pass '{p._name}' cannot resolve into a sample-only Texture asset")
            if sorted(p._write_colors) != [0]:
                raise ValueError(
                    f"Pass '{p._name}' resolve requires exactly one color output at slot 0"
                )
            source = texture_map[p._write_colors[0]]
            source_samples = (
                self._msaa_samples
                if source.samples == 0 and self._msaa_samples > 0
                else source.samples
            )
            if source_samples not in (0, 2, 4, 8):
                raise ValueError(
                    f"Pass '{p._name}' resolve source must be multisampled"
                )
            if resolve.samples != 1:
                raise ValueError(
                    f"Pass '{p._name}' resolve target must use samples=1"
                )
            if not source.is_camera_target:
                if source.format != resolve.format:
                    raise ValueError(f"Pass '{p._name}' resolve source and target formats must match")
                if source.size != resolve.size or source.size_divisor != resolve.size_divisor:
                    raise ValueError(f"Pass '{p._name}' resolve source and target extents must match")

        for sampler_name, tex_name in p._input_bindings.items():
            if tex_name not in texture_map and tex_name not in buffer_map:
                raise ValueError(
                    f"Pass '{p._name}' input '{sampler_name}' references unknown resource '{tex_name}'"
                )
            if tex_name in buffer_map and p._action not in {"fullscreen_quad", "compute_work"}:
                raise ValueError(f"Pass '{p._name}' binds a buffer outside a graphics or compute program")

        if p._action == "draw_shadow_casters" and p._write_depth is None:
            raise ValueError(
                f"Pass '{p._name}' is a shadow caster pass and requires a depth output"
            )

    # ---- Build ----

    def build(self) -> "RenderGraphDescription":
        """Build the graph into a C++ RenderGraphDescription.

        Validates the graph topology and produces the POD structure that
        C++ expects. Raises ValueError if there are validation issues.

        ``before_post_process`` and ``after_post_process`` injection points
        are **always** auto-injected at the end of the topology if the
        pipeline did not already declare them (via ``screen_ui_section()``
        or explicit ``injection_point()`` calls).  This guarantees that
        user passes targeting those slots always have somewhere to attach,
        regardless of the pipeline implementation.

        Returns:
            RenderGraphDescription (C++ POD) ready for
            ``SceneRenderGraph.apply_python_graph()``.
        """
        if not self._passes:
            raise ValueError(f"Graph '{self._name}' has no passes")

        # Auto-inject before/after_post_process injection points when the
        # pipeline didn't declare them.  Uses has_injection_point() so
        # pipelines that already define these (e.g. via screen_ui_section)
        # are not affected.
        _auto_res = {"color"}
        if not self.has_injection_point("before_post_process"):
            self.injection_point("before_post_process", resources=_auto_res)
        if not self.has_injection_point("after_post_process"):
            self.injection_point("after_post_process", resources=_auto_res)

        passes = sorted(self._passes, key=lambda p: p._order)
        self._validate_graph(passes)

        if self._output is None:
            # Auto-set output to camera_target if exists
            for tex in self._textures:
                if tex.is_camera_target and not tex.is_depth:
                    self._output = tex.name
                    break

        if self._output is None:
            raise ValueError(
                f"Graph '{self._name}' has no output. "
                "Call graph.set_output(texture)."
            )

        textures = self._textures
        if self._standard_display_tail is not None and self._msaa_samples > 1:
            color, encoded, nodes = self._standard_display_tail
            encode, commit = (p for p, _ in nodes)
            # Native resolves a sampled MSAA camera to a separate 1x input.
            # Lower only our untouched, adjacent pair with an unused private
            # intermediate. The final sample count may be configured late.
            if (color.is_camera_target and self._output != encoded.name
                    and all(vars(p) == state and p in passes for p, state in nodes)
                    and passes[passes.index(encode) + 1:passes.index(encode) + 2] == [commit]
                    and not any(encoded.name in (
                        *p._reads, *p._input_bindings.values(), *p._write_colors.values(),
                        p._write_depth, p._resolve_color, p._source_resource, p._destination_resource,
                    ) for p in passes if p is not encode and p is not commit)):
                from copy import copy

                direct_encode = copy(encode)
                direct_encode._write_colors = {0: color.name}
                passes = [direct_encode if p is encode else p for p in passes if p is not commit]
                textures = [texture for texture in textures if texture is not encoded]
        return self._build_native(passes, textures=textures)

    def _build_native(self, passes, *, textures=None):
        """Build using native C++ types."""
        desc = RenderGraphDescription()
        desc.name = self._name
        desc.source_revision = next(_SOURCE_REVISION_COUNTER)

        desc.textures = list(self._textures if textures is None else textures)

        buffer_list = []
        for buffer in self._buffers:
            bd = GraphBufferDesc()
            bd.name = buffer.name
            bd.byte_size = buffer.byte_size
            bd.byte_offset = buffer.byte_offset
            bd.usage = buffer.usage
            if isinstance(buffer._imported_buffer, BufferInput):
                bd.input = buffer._imported_buffer._native
            else:
                bd.compute_buffer = buffer.compute_buffer
            bd.frame_buffer = buffer._frame_buffer
            bd.export_layout, bd.export_shape = buffer._export_layout, list(buffer._export_shape)
            if buffer._work_binding is not None:
                bd.work_binding = buffer._work_binding.name
                bd.work_slot = buffer._work_slot
            buffer_list.append(bd)
        desc.buffers = buffer_list
        work_list = []
        for binding in self._work_bindings:
            item = GraphWorkBindingDesc()
            item.name, item.recipe = binding.name, binding._native
            item.input_bindings = [(port, source.name) for port, source in binding._input_bindings.items()]
            work_list.append(item)
        desc.work_bindings = work_list

        # Build pass list
        _material_filter_map = {
            "all": GraphMaterialFilter.ALL,
            "deferred_compatible": GraphMaterialFilter.DEFERRED_COMPATIBLE,
            "deferred_unsupported": GraphMaterialFilter.DEFERRED_UNSUPPORTED,
            "dynamic_motion": GraphMaterialFilter.DYNAMIC_MOTION,
        }

        pass_list = []
        for p in passes:
            pd = GraphPassDesc()
            pd.name = p._name
            pd.type, commands = _PASS_TYPES[p._pass_type]
            pd.read_textures = list(p._reads)
            # MRT support: serialize write_colors as list of (slot, name) pairs
            pd.write_colors = list(p._write_colors.items())
            pd.write_depth = p._write_depth or ""
            pd.resolve_color = p._resolve_color or ""
            accesses = []
            for resource, access_type in p._buffer_accesses:
                access = GraphBufferAccessDesc()
                access.resource = resource
                access.type, _ = _BUFFER_ACCESSES[access_type]
                accesses.append(access)
            pd.buffer_accesses = accesses
            pd.side_effect = p._side_effect
            pd.async_compute = bool(p._async_compute)
            pd.events = p._events

            if p._clear_color is not None:
                pd.clear_color = True
                pd.clear_color_r = p._clear_color[0]
                pd.clear_color_g = p._clear_color[1]
                pd.clear_color_b = p._clear_color[2]
                pd.clear_color_a = p._clear_color[3]
            else:
                pd.clear_color = False

            if p._clear_depth is not None:
                pd.clear_depth = True
                pd.clear_depth_value = p._clear_depth
            else:
                pd.clear_depth = False

            command_type = commands[p._action]
            if command_type is not None:
                command = GraphCommandDesc()
                command.type = command_type
                command.material_pass = getattr(MaterialPassType, p._material_pass.upper())
                command.material_filter = _material_filter_map[p._material_filter]
                command.queue_min = p._queue_min
                command.queue_max = p._queue_max
                command.sort_mode = p._sort_mode
                command.pass_tag = p._pass_tag
                command.override_material = p._override_material
                if p._renderer_selection is not None:
                    command.renderer_selection = p._renderer_selection._native
                command.input_bindings = list(p._input_bindings.items())
                if p._complete_texture_writes:
                    command.complete_texture_writes = list(p._complete_texture_writes)
                command.light_index = p._light_index
                command.screen_ui_list = p._screen_ui_list
                if p._action == "draw_world_ui":
                    command.world_ui_layer_mask = p._world_ui_layer_mask
                command.shader_name = p._shader_name
                command.depth_test = p._depth_test is not None
                command.depth_write = p._depth_write
                command.depth_compare = p._depth_test if p._depth_test is not None else DepthCompare.ALWAYS
                command.alpha_blend = p._alpha_blend
                command.parameter_block = p._parameter_block
                command.parameters = list(p._parameters.items())
                command.source_resource = p._source_resource
                command.destination_resource = p._destination_resource
                command.copy_bytes = p._copy_bytes
                command.copy_width, command.copy_height = p._copy_width, p._copy_height
                command.copy_buffer_offset = p._copy_buffer_offset
                command.work_binding = p._work_binding
                pd.commands = [command]

            pass_list.append(pd)
        desc.passes = pass_list

        desc.output_texture = self._output
        desc.output_display_encoded = self._output in self._display_encoded_outputs
        # RenderStack can remove/re-append passes while composing effects.
        # Resolve the boundary from the finished topology, not an earlier size.
        boundary = next((i for i, p in enumerate(passes)
                         if p._name == "_DisplayEncode"), None)
        desc.linear_output_texture = (self._linear_output or "") if boundary is not None else ""
        desc.linear_output_pass_count = boundary if boundary is not None else 0
        desc.msaa_samples = self._msaa_samples
        desc.temporal_jitter = self._temporal_jitter
        return desc

    # ---- Debug ----

    def get_debug_string(self) -> str:
        """Get a human-readable representation of the graph."""
        lines = [f"RenderGraph '{self._name}':"]
        lines.append(f"  Textures ({len(self._textures)}):")
        for tex in self._textures:
            tag = " [camera_target]" if tex.is_camera_target else ""
            samples = "frame" if tex.samples == 0 else str(tex.samples)
            lines.append(f"    - {tex.name} ({tex.format.name}, samples={samples}){tag}")

        lines.append(f"  Buffers ({len(self._buffers)}):")
        for buffer in self._buffers:
            lines.append(f"    - {buffer.name} ({buffer.byte_size} bytes, usage={buffer.usage})")

        lines.append(f"  Passes ({len(self._passes)}):")
        for i, p in enumerate(sorted(self._passes, key=lambda p: p._order)):
            lines.append(f"    [{i}] {p._name} [{p._pass_type}] -> {p._action}")
            if p._reads:
                lines.append(f"          reads: {', '.join(p._reads)}")
            if p._write_colors:
                for slot, name in sorted(p._write_colors.items()):
                    lines.append(f"          writes color[{slot}]: {name}")
            if p._write_depth:
                lines.append(f"          writes depth: {p._write_depth}")
            if p._resolve_color:
                lines.append(f"          resolves color[0]: {p._resolve_color}")
            if p._buffer_accesses:
                accesses = ", ".join(f"{name}:{access}" for name, access in p._buffer_accesses)
                lines.append(f"          buffers: {accesses}")

        if self._output:
            lines.append(f"  Output: {self._output}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"<RenderGraph '{self._name}' "
                f"passes={len(self._passes)} textures={len(self._textures)} "
                f"buffers={len(self._buffers)}>")
