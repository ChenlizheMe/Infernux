"""Persistent GPU render targets, owned independently of temporary graph handles.

Allocation, resize, Camera output, material/UI sampling and explicit RenderGraph
consumers are available in the graphical runtime. Imported descriptions are
resolved by GUID; runtime-created targets never fabricate an asset identity.
Color starts opaque black when first used by the render graph.
"""
from __future__ import annotations

import math
from infernux.core._resource_proxy import ResourceProxy

from infernux.lib import PixelFormat, SampleCount

class RenderTexture(ResourceProxy):
    """A fixed or Game-relative GPU target with matching depth/MSAA attachments.

    Create on the engine thread, for example in ``start``. Resize publishes a
    complete allocation; recorded consumers retain their previous generation
    until GPU work completes. Dropping the last reference releases the target.
    No implicit pixel readback, disk cache, or secondary device is involved.

    Use ``RenderTexture(scale=(0.5, 0.5), ...)`` for half the Game render
    resolution. Do not provide width/height as well. Fractional pixels round
    up; actual ``width``/``height`` follow resolution changes automatically,
    independent of editor zoom, DPI, visibility and offscreen Camera order.
    Relative targets cannot be resized in pixels. Create a replacement to
    change the scale, just as when changing the target's format or MSAA.

    A pipeline imports attachments with ``graph.import_texture``. For MSAA,
    write the ``color`` and optional ``depth`` attachments, declare the
    ``resolve`` attachment with ``write_resolve``, then sample the resolve.
    Depth shader sampling is an explicit ``sampled_depth=True`` allocation
    use; ordinary depth testing does not require it.

    Enable ``camera.render_to_texture`` and assign a depth-equipped target to
    ``camera.target_texture`` to render at its dimensions and sample count.
    Its output stays linear and excludes screen-space UI and display encoding.
    Leave the target empty for the camera's own memory output, or disable
    ``camera.render_to_texture`` to use the screen.

    An input-only ``graph.import_texture`` samples the resident color image.
    Use ``require_current_write=True`` when a consumer needs an active
    producer in the same render opportunity.

    ``material.set_texture('albedo_map', target)`` binds the sampled color
    (the resolved color for MSAA). The binding follows resize automatically
    and retains the resource. It does not alter a saved texture asset reference.
    Keep that material out of its producer camera's culling mask to avoid
    same-target feedback.

    ``image.texture = target`` displays the same resource in a UIImage, either
    on a screen canvas or as a world object. Assign ``None`` to restore the
    authored material/texture_path source. UI material texture bindings also
    work. World UI observes each camera's culling mask and depth buffer;
    screen Overlay encodes linear camera colors once for display.
    """

    def __new__(cls, width: int | None = None, height: int | None = None, *,
                 scale: tuple[float, float] | None = None,
                 format: PixelFormat = PixelFormat.RGBA8_UNORM,
                 depth_format: PixelFormat = PixelFormat.UNDEFINED,
                 samples: int = 1, filter: str = "linear", storage: bool = False,
                 sampled_depth: bool = False):
        from infernux.application import Application
        from infernux.lib import _Infernux

        if scale is None:
            cls._require_size(width, height)
        else:
            if width is not None or height is not None:
                raise ValueError("RenderTexture accepts pixel dimensions or scale, not both")
            if (not isinstance(scale, (tuple, list)) or len(scale) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in scale)):
                raise ValueError("RenderTexture scale must contain two positive finite numbers")
        if type(samples) is not int or samples not in (1, 2, 4, 8):
            raise ValueError("RenderTexture samples must be 1, 2, 4, or 8")
        if filter not in ("linear", "nearest"):
            raise ValueError("RenderTexture filter must be 'linear' or 'nearest'")
        engine = Application._current_engine()
        if engine is None:
            raise RuntimeError("RenderTexture requires a running graphical engine")
        description = _Infernux._RenderTextureDesc()
        if scale is None:
            description.width, description.height = width, height
        else:
            description.relative_size = True
            description.width_scale, description.height_scale = scale
        description.color_format, description.depth_format = format, depth_format
        description.samples = SampleCount(samples)
        description.linear_filter = filter == "linear"
        description.storage = storage
        description.sampled_depth = sampled_depth
        native = engine.get_native_engine()._create_render_texture(description)
        return ResourceProxy.__new__(cls, native)

    def __init__(self, width: int | None = None, height: int | None = None, *,
                 scale: tuple[float, float] | None = None,
                 format: PixelFormat = PixelFormat.RGBA8_UNORM,
                 depth_format: PixelFormat = PixelFormat.UNDEFINED,
                 samples: int = 1, filter: str = "linear", storage: bool = False,
                 sampled_depth: bool = False):
        """Allocation and proxy identity are established by __new__."""

    @classmethod
    def _from_native(cls, native) -> "RenderTexture":
        """Return the shared proxy for an existing native target owner."""
        return ResourceProxy.__new__(cls, native)

    @classmethod
    def load(cls, path: str) -> "RenderTexture":
        """Load an imported .rendertexture, including logical Player paths."""
        from infernux.core.assets import AssetManager

        guid = AssetManager._get_guid_from_path(path)
        if not guid:
            raise FileNotFoundError(f"RenderTexture is not an imported asset: {path}")
        return cls.load_by_guid(guid)

    @classmethod
    def load_by_guid(cls, guid: str) -> "RenderTexture":
        """Resolve the shared GPU owner from its imported binary description."""
        from infernux.application import Application

        engine = Application._current_engine()
        if engine is None:
            raise RuntimeError("RenderTexture requires a running graphical engine")
        target = engine.get_native_engine()._load_render_texture(guid)
        if target is None:
            from infernux.core.assets import AssetManager

            error = AssetManager._current_asset_error(guid)
            raise ValueError(f"RenderTexture {guid}: {error or 'requires an imported asset GUID'}")
        return cls._from_native(target)

    @property
    def guid(self) -> str:
        """Imported asset identity; empty for a runtime-created target."""
        return self._native.asset_guid

    @property
    def file_path(self) -> str:
        from infernux.core.assets import AssetManager

        return AssetManager._get_path_from_guid(self.guid) if self.guid else ""

    @property
    def display_name(self) -> str:
        """Editor asset label, without resolving or allocating another target."""
        from infernux.core.asset_ref import RenderTextureRef

        return RenderTextureRef(self.guid).display_name if self.guid else "RenderTexture"

    @staticmethod
    def _require_size(width, height):
        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            raise ValueError("RenderTexture width and height must be positive integers")

    @property
    def width(self) -> int:
        return self._native.width

    @property
    def height(self) -> int:
        return self._native.height

    @property
    def scale(self) -> tuple[float, float] | None:
        """Game-relative scale, or None for a fixed-size target."""
        description = self._native.description
        if not description.relative_size:
            return None
        return description.width_scale, description.height_scale

    @property
    def format(self) -> PixelFormat:
        return self._native.description.color_format

    @property
    def depth_format(self) -> PixelFormat:
        return self._native.description.depth_format

    @property
    def samples(self) -> int:
        return int(self._native.description.samples)

    @property
    def sampled_depth(self) -> bool:
        """Whether the depth attachment supports explicit shader sampling."""
        return self._native.description.sampled_depth

    @property
    def revision(self) -> int:
        return self._native.revision

    @property
    def is_valid(self) -> bool:
        return self._native.is_valid

    @property
    def resident_bytes(self) -> int:
        """Attachment texel payload, excluding driver allocation padding."""
        return self._native.resident_bytes

    def resize(self, width: int, height: int) -> bool:
        """Change dimensions; return False if unchanged. Failure keeps ownership intact."""
        self._require_size(width, height)
        return self._native.resize(width, height)

    @staticmethod
    def _format_tensor_layout(fmt: PixelFormat) -> tuple[str, int]:
        mapping = {
            PixelFormat.R8_UNORM: ("uint8", 1),
            PixelFormat.RG8_UNORM: ("uint8", 2),
            PixelFormat.RGBA8_UNORM: ("uint8", 4),
            PixelFormat.RGBA8_SRGB: ("uint8", 4),
            PixelFormat.BGRA8_UNORM: ("uint8", 4),
            PixelFormat.R16_SFLOAT: ("float16", 1),
            PixelFormat.RG16_SFLOAT: ("float16", 2),
            PixelFormat.RGBA16_SFLOAT: ("float16", 4),
            PixelFormat.R32_SFLOAT: ("float32", 1),
            PixelFormat.RG32_UINT: ("uint32", 2),
            PixelFormat.RGBA32_UINT: ("uint32", 4),
            PixelFormat.RGBA32_SFLOAT: ("float32", 4),
            PixelFormat.RGB10A2_UNORM: ("uint32", 1),
        }
        entry = mapping.get(fmt)
        if entry is None:
            raise ValueError(f"RenderTexture format {fmt!r} does not have a packed uncompressed Tensor layout")
        return entry

    def copy_from_tensor(self, source, *, mip_level: int = 0, array_layer: int = 0, wait: bool = False) -> None:
        """Copy a contiguous GPU ``nn.Tensor`` or ``compute.Buffer`` into this RenderTexture."""
        from infernux import nn

        t = nn.as_tensor(source)
        if t.device != "gpu":
            t = t.to(device="gpu")
        if not t.is_contiguous():
            t = t.contiguous()
        t.copy_to_texture(self, mip_level=mip_level, array_layer=array_layer, wait=wait)

    def copy_to_tensor(self, out=None, *, dtype=None, mip_level: int = 0, array_layer: int = 0, wait: bool = False):
        """Copy this RenderTexture mip/layer directly into a GPU ``nn.Tensor`` without host staging."""
        from infernux import nn

        w = max(1, int(self.width) >> int(mip_level))
        h = max(1, int(self.height) >> int(mip_level))
        default_dt, channels = self._format_tensor_layout(self.format)
        resolved_dt = default_dt if dtype is None else dtype
        if out is None:
            shape = (h, w) if channels == 1 else (h, w, channels)
            out = nn.Tensor.empty(shape, dtype=resolved_dt, device="gpu")
        out.copy_from_texture(self, mip_level=mip_level, array_layer=array_layer, wait=wait)
        return out

    def to_tensor(self, *, dtype=None, mip_level: int = 0, array_layer: int = 0, wait: bool = True):
        """Return a fresh GPU ``nn.Tensor`` populated from this RenderTexture."""
        return self.copy_to_tensor(out=None, dtype=dtype, mip_level=mip_level, array_layer=array_layer, wait=wait)

    def copy_from_buffer(self, buffer, *, mip_level: int = 0, array_layer: int = 0, wait: bool = False) -> None:
        """Copy a GPU ``compute.Buffer`` into this RenderTexture."""
        self.copy_from_tensor(buffer, mip_level=mip_level, array_layer=array_layer, wait=wait)

    def copy_to_buffer(self, buffer, *, mip_level: int = 0, array_layer: int = 0, wait: bool = False):
        """Copy this RenderTexture mip/layer into a writable GPU ``compute.Buffer``."""
        from infernux import compute, nn

        if not isinstance(buffer, compute.Buffer) or buffer.device != "gpu":
            raise TypeError("copy_to_buffer expects a writable GPU compute.Buffer")
        buffer._require_writable()
        t_view = nn.as_tensor(buffer)
        t_view.copy_from_texture(self, mip_level=mip_level, array_layer=array_layer, wait=wait)
        return buffer
