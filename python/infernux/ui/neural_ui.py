"""Tensor-backed UI images."""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from infernux.nn._tensor import Tensor


_gpu_norm_params_kernel = None
_gpu_rgba8_pack_kernel = None
_gpu_rgba8_pack_u8_kernel = None


def _ensure_gpu_rgba8_kernels():
    global _gpu_norm_params_kernel, _gpu_rgba8_pack_kernel, _gpu_rgba8_pack_u8_kernel
    if _gpu_rgba8_pack_kernel is not None:
        return _gpu_norm_params_kernel, _gpu_rgba8_pack_kernel, _gpu_rgba8_pack_u8_kernel
    import infernux as inx
    from infernux import shader

    @inx.compute.kernel
    def _norm_params(min_buf, max_buf, out_norm):
        i = inx.compute.index(out_norm)
        if i == 0:
            lo = min_buf[0]
            span = max_buf[0] - lo
            out_norm[0] = lo if span > 1e-8 else 0.0
        elif i == 1:
            lo = min_buf[0]
            span = max_buf[0] - lo
            out_norm[1] = (1.0 / span) if span > 1e-8 else 0.0

    @inx.compute.kernel
    def _pack_rgba8(src, params, norm_vals, dst):
        idx = inx.compute.index(dst)
        H = params[0]
        W = params[1]
        C = params[2]
        is_chw = params[3]
        flip_y = params[4]
        do_norm = params[5]
        is_u8_scale = params[6]

        row = idx // W
        col = idx % W
        src_row = (H - 1 - row) if flip_y != 0 else row
        pix = src_row * W + col
        hw = H * W

        default_a = 255.0 if is_u8_scale != 0 else 1.0
        if is_chw != 0:
            c0 = src[pix]
            c1 = src[hw + pix] if C >= 3 else c0
            c2 = src[2 * hw + pix] if C >= 3 else c0
            c3 = src[3 * hw + pix] if C == 4 else default_a
        else:
            base = pix * C
            c0 = src[base]
            c1 = src[base + 1] if C >= 3 else c0
            c2 = src[base + 2] if C >= 3 else c0
            c3 = src[base + 3] if C == 4 else default_a

        if do_norm != 0:
            lo = norm_vals[0]
            inv_span = norm_vals[1]
            c0 = (c0 - lo) * inv_span
            c1 = (c1 - lo) * inv_span
            c2 = (c2 - lo) * inv_span
            c3 = ((c3 - lo) * inv_span) if C == 4 else 1.0
        elif is_u8_scale != 0:
            inv255 = 1.0 / 255.0
            c0 = c0 * inv255
            c1 = c1 * inv255
            c2 = c2 * inv255
            c3 = c3 * inv255

        r = shader.u32(min(max(c0, 0.0), 1.0) * 255.0 + 0.5)
        g = shader.u32(min(max(c1, 0.0), 1.0) * 255.0 + 0.5)
        b = shader.u32(min(max(c2, 0.0), 1.0) * 255.0 + 0.5)
        a = shader.u32(min(max(c3, 0.0), 1.0) * 255.0 + 0.5)
        dst[idx] = r | (g << shader.u32(8)) | (b << shader.u32(16)) | (a << shader.u32(24))

    @inx.compute.kernel
    def _pack_rgba8_u8_words(src_words, params, dst):
        idx = inx.compute.index(dst)
        H = params[0]
        W = params[1]
        C = params[2]
        is_chw = params[3]
        flip_y = params[4]
        byte_shift_base = shader.u32(params[5])

        row = idx // W
        col = idx % W
        src_row = (H - 1 - row) if flip_y != 0 else row
        pix = shader.u32(src_row * W + col)
        hw = shader.u32(H * W)
        uc = shader.u32(C)

        b0 = byte_shift_base + (pix if is_chw != 0 else pix * uc)
        b1 = byte_shift_base + ((hw + pix) if is_chw != 0 else (pix * uc + shader.u32(1))) if C >= 3 else b0
        b2 = byte_shift_base + ((shader.u32(2) * hw + pix) if is_chw != 0 else (pix * uc + shader.u32(2))) if C >= 3 else b0
        b3 = byte_shift_base + ((shader.u32(3) * hw + pix) if is_chw != 0 else (pix * uc + shader.u32(3))) if C == 4 else shader.u32(0)

        r = (src_words[b0 >> shader.u32(2)] >> ((b0 & shader.u32(3)) * shader.u32(8))) & shader.u32(255)
        g = (src_words[b1 >> shader.u32(2)] >> ((b1 & shader.u32(3)) * shader.u32(8))) & shader.u32(255)
        b = (src_words[b2 >> shader.u32(2)] >> ((b2 & shader.u32(3)) * shader.u32(8))) & shader.u32(255)
        a = ((src_words[b3 >> shader.u32(2)] >> ((b3 & shader.u32(3)) * shader.u32(8))) & shader.u32(255)) if C == 4 else shader.u32(255)
        dst[idx] = r | (g << shader.u32(8)) | (b << shader.u32(16)) | (a << shader.u32(24))

    _gpu_norm_params_kernel = _norm_params
    _gpu_rgba8_pack_kernel = _pack_rgba8
    _gpu_rgba8_pack_u8_kernel = _pack_rgba8_u8_words
    return _gpu_norm_params_kernel, _gpu_rgba8_pack_kernel, _gpu_rgba8_pack_u8_kernel


def _coerce_ui_tensor(value) -> Tensor:
    from infernux.nn._tensor import Tensor, as_tensor

    if isinstance(value, Tensor):
        return value
    from infernux.compute import Buffer
    from infernux.lib import _Infernux

    tb_cls = getattr(_Infernux, "_TensorBuffer", None)
    if isinstance(value, Buffer) or (tb_cls is not None and isinstance(value, tb_cls)):
        return as_tensor(value)
    raise TypeError(f"UIImage.set_tensor expects an nn.Tensor, compute.Buffer, or _TensorBuffer, got {type(value).__name__}")


class TensorImageSource:
    """Live ``nn.Tensor`` / ``compute.Buffer`` image descriptor bound to ``UIImage``."""

    _next_id: int = 1

    def __init__(
        self,
        tensor: Tensor,
        *,
        normalize: bool = False,
        flip_y: bool = False,
    ) -> None:
        tensor = _coerce_ui_tensor(tensor)
        if tensor.ndim not in (2, 3):
            raise ValueError(f"UIImage tensor must be 2D (H, W) or 3D (H, W, C)/(C, H, W), got {tensor.shape}")

        self.instance_id = TensorImageSource._next_id
        TensorImageSource._next_id += 1
        self.revision: int = 1
        self.guid: str = ""
        self.normalize = bool(normalize)
        self.flip_y = bool(flip_y)
        self.tensor: Tensor = tensor
        self.width, self.height, self.channels = self._infer_hwc(tensor)
        self._gpu_packed_cache: tuple[int, object] | None = None

    @staticmethod
    def _infer_hwc(t: Tensor) -> tuple[int, int, int]:
        if t.ndim == 2:
            return int(t.shape[1]), int(t.shape[0]), 1
        # Distinguish HWC (trailing 1/3/4) vs CHW (leading 1/3/4 when H, W > 4)
        if t.shape[-1] in (1, 3, 4):
            return int(t.shape[1]), int(t.shape[0]), int(t.shape[2])
        if t.shape[0] in (1, 3, 4):
            return int(t.shape[2]), int(t.shape[1]), int(t.shape[0])
        raise ValueError(f"Ambiguous channel dimension for UIImage tensor shape {t.shape}")

    def update(self, tensor: Tensor) -> None:
        tensor = _coerce_ui_tensor(tensor)
        w, h, c = self._infer_hwc(tensor)
        self.tensor = tensor
        self.width, self.height, self.channels = w, h, c
        self.revision += 1
        self._gpu_packed_cache = None

    def pack_gpu_rgba8_buffer(self):
        """Return ``(native_compute_buffer, byte_offset)`` containing packed RGBA8 pixels on GPU with zero CPU readback."""
        from infernux import compute, nn

        t = self.tensor
        if t.device != "gpu":
            raise ValueError("pack_gpu_rgba8_buffer requires a GPU Tensor")
        if self._gpu_packed_cache is not None and self._gpu_packed_cache[0] == self.revision:
            packed_buf = self._gpu_packed_cache[1]
            return packed_buf._native, int(packed_buf._byte_offset)

        # Reuse contiguous GPU RGBA8 directly when no flip or normalization is needed.
        if (
            t.dtype.name == "uint8"
            and t.ndim == 3
            and t.shape[-1] == 4
            and t.is_contiguous()
            and not self.flip_y
            and not self.normalize
        ):
            direct_byte_offset = int(t._data._byte_offset) + int(t._storage_offset)
            if direct_byte_offset % 4 == 0:
                compute.flush()
                return t._data._native, direct_byte_offset

        norm_kernel, pack_kernel, pack_u8_kernel = _ensure_gpu_rgba8_kernels()
        is_chw = 1 if (t.ndim == 3 and t.shape[-1] not in (1, 3, 4) and t.shape[0] in (1, 3, 4)) else 0

        if t.dtype.name == "uint8" and not self.normalize:
            t_contig = t.detach() if t.is_contiguous() else t.detach().contiguous()
            total_byte_off = int(t_contig._data._byte_offset) + int(t_contig._storage_offset)
            aligned_off = (total_byte_off // 4) * 4
            sub_shift = total_byte_off - aligned_off
            word_count = max(1, (sub_shift + int(t_contig.numel()) + 3) // 4)
            src_words = compute.Buffer._wrap_native(
                t_contig._data._native,
                shape=(word_count,),
                dtype=np.uint32,
                device="gpu",
                byte_offset=aligned_off,
                readonly=True,
                host=t_contig._data._host,
            )
            params_np = np.array(
                [int(self.height), int(self.width), int(self.channels), is_chw, 1 if self.flip_y else 0, sub_shift],
                dtype=np.int32,
            )
            dst_buf = compute.Buffer._empty(shape=int(self.height * self.width), dtype=np.uint32, device="gpu")
            with compute.recording():
                params_buf = compute.Buffer(shape=6, dtype=np.int32, device="gpu", data=params_np)
                compute.launch(pack_u8_kernel, params=(src_words, params_buf, dst_buf))
            compute.flush()
            params_buf._close(flush=False)
            src_words._close(flush=False)
            self._gpu_packed_cache = (self.revision, dst_buf)
            return dst_buf._native, int(dst_buf._byte_offset)

        is_u8_scale = 1 if (t.dtype.name == "uint8" and not self.normalize) else 0
        with compute.recording():
            t_f32 = t.detach().contiguous().to(dtype=nn.float32)
            params_np = np.array(
                [
                    int(self.height),
                    int(self.width),
                    int(self.channels),
                    is_chw,
                    1 if self.flip_y else 0,
                    1 if self.normalize else 0,
                    is_u8_scale,
                    0,
                ],
                dtype=np.int32,
            )
            params_buf = compute.Buffer(shape=8, dtype=np.int32, device="gpu", data=params_np)
            if self.normalize:
                min_t = t_f32.min()
                max_t = t_f32.max()
                norm_buf = compute.Buffer._empty(shape=2, dtype=np.float32, device="gpu")
                compute.launch(norm_kernel, params=(min_t._data, max_t._data, norm_buf))
            else:
                norm_buf = compute.Buffer(shape=2, dtype=np.float32, device="gpu", data=np.array([0.0, 1.0], dtype=np.float32))

            dst_buf = compute.Buffer._empty(shape=int(self.height * self.width), dtype=np.uint32, device="gpu")
            compute.launch(pack_kernel, params=(t_f32._data, params_buf, norm_buf, dst_buf))
        compute.flush()
        params_buf._close(flush=False)
        norm_buf._close(flush=False)
        self._gpu_packed_cache = (self.revision, dst_buf)
        return dst_buf._native, int(dst_buf._byte_offset)

    def to_rgba8_view_or_array(self) -> np.ndarray:
        """Return contiguous ``(H, W, 4) uint8`` pixels (zero-copy when already RGBA8 HWC on CPU)."""
        t = self.tensor
        if (
            t.device == "cpu"
            and t.dtype.name == "uint8"
            and t.ndim == 3
            and t.shape[-1] == 4
            and t.is_contiguous()
            and not self.flip_y
            and not self.normalize
        ):
            return t.numpy()  # View the existing TensorBuffer storage.

        arr = t.detach().cpu().numpy()
        if arr.ndim == 2:
            arr = arr[..., None]
        elif arr.shape[-1] not in (1, 3, 4) and arr.shape[0] in (1, 3, 4):
            arr = np.moveaxis(arr, 0, -1)
        if self.flip_y:
            arr = arr[::-1]

        if arr.dtype == np.uint8 and not self.normalize:
            f_arr = arr
            H, W, C = f_arr.shape
            if C == 4:
                return np.ascontiguousarray(f_arr)
            out = np.full((H, W, 4), 255, dtype=np.uint8)
            if C == 1:
                out[..., :3] = f_arr
            else:
                out[..., :3] = f_arr[..., :3]
            return out

        f = arr.astype(np.float32)
        if self.normalize:
            lo, hi = float(np.min(f)), float(np.max(f))
            if hi > lo + 1e-8:
                f = (f - lo) / (hi - lo)
            else:
                f = np.zeros_like(f)
        f = np.clip(f, 0.0, 1.0)
        H, W, C = f.shape
        rgba = np.ones((H, W, 4), dtype=np.float32)
        if C == 1:
            rgba[..., :3] = f
        else:
            rgba[..., : min(4, C)] = f[..., : min(4, C)]
        return np.rint(rgba * 255.0).astype(np.uint8)


__all__ = ["TensorImageSource"]
