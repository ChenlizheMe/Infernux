"""Differentiable Fast Fourier Transforms and Time-Frequency Operators (fft, ifft, rfft, irfft, stft)."""

from __future__ import annotations

import numpy as np

from ._autograd_tape import attach_grad_fn
from ._tensor import Tensor
from .dtypes import complex64 as _c64, float32 as _f32, float64 as _f64


def _real_dtype_for(t: Tensor):
    return _f64 if t._dtype_desc.name == "float64" else _f32


def fft(x: Tensor, n: int | None = None, dim: int = -1, norm: str = "backward") -> Tensor:
    """1D discrete Fourier transform yielding a ``complex64`` Tensor with Wirtinger VJP."""
    if x.device == "gpu":
        from ._gpu_ops import gpu_fft_c64

        out = gpu_fft_c64(x, n=n, dim=dim, inverse=False, norm=norm)

        def _gpu_bwd(grad_out: Tensor) -> tuple[Tensor | None]:
            inv_norm = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
            dx_c64 = gpu_fft_c64(grad_out, n=x.shape[dim], dim=dim, inverse=True, norm=inv_norm)
            if not x._dtype_desc.is_complex:
                return (dx_c64.real.to(dtype=_real_dtype_for(x)),)
            return (dx_c64,)

        return attach_grad_fn(out, (x,), _gpu_bwd, name="fft.fft")

    arr = x.numpy()
    out_np = np.fft.fft(arr, n=n, axis=dim, norm=norm).astype(np.complex64)
    out = Tensor(out_np, dtype=_c64, device="cpu")

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g_np = grad_out.numpy().astype(np.complex64)
        inv_norm = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
        dx = np.fft.ifft(g_np, n=x.shape[dim], axis=dim, norm=inv_norm)
        if not x._dtype_desc.is_complex:
            return (Tensor(dx.real.astype(np.float32), dtype=_real_dtype_for(x), device="cpu"),)
        return (Tensor(dx.astype(np.complex64), dtype=_c64, device="cpu"),)

    return attach_grad_fn(out, (x,), _bwd, name="fft.fft")


def ifft(x: Tensor, n: int | None = None, dim: int = -1, norm: str = "backward") -> Tensor:
    """1D inverse discrete Fourier transform."""
    if x.device == "gpu":
        from ._gpu_ops import gpu_fft_c64

        out = gpu_fft_c64(x, n=n, dim=dim, inverse=True, norm=norm)

        def _gpu_bwd(grad_out: Tensor) -> tuple[Tensor | None]:
            adj_norm = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
            dx_c64 = gpu_fft_c64(grad_out, n=x.shape[dim], dim=dim, inverse=False, norm=adj_norm)
            if not x._dtype_desc.is_complex:
                return (dx_c64.real.to(dtype=_real_dtype_for(x)),)
            return (dx_c64,)

        return attach_grad_fn(out, (x,), _gpu_bwd, name="fft.ifft")

    arr = x.numpy()
    out_np = np.fft.ifft(arr, n=n, axis=dim, norm=norm).astype(np.complex64)
    out = Tensor(out_np, dtype=_c64, device="cpu")

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g_np = grad_out.numpy().astype(np.complex64)
        adj_norm = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
        dx = np.fft.fft(g_np, n=x.shape[dim], axis=dim, norm=adj_norm)
        if not x._dtype_desc.is_complex:
            return (Tensor(dx.real.astype(np.float32), dtype=_real_dtype_for(x), device="cpu"),)
        return (Tensor(dx.astype(np.complex64), dtype=_c64, device="cpu"),)

    return attach_grad_fn(out, (x,), _bwd, name="fft.ifft")


def _gpu_hermitian_expand(half_spec: Tensor, out_len: int, axis: int) -> Tensor:
    """Reconstruct full ``out_len`` Hermitian spectrum from ``out_len // 2 + 1`` bins on GPU."""
    from ._gpu_ops import gpu_hermitian_expand

    return gpu_hermitian_expand(half_spec, out_len, axis)


def rfft(x: Tensor, n: int | None = None, dim: int = -1, norm: str = "backward") -> Tensor:
    """1D real-to-complex Hermitian FFT with symmetry-weighted VJP."""
    orig_len = x.shape[dim] if n is None else int(n)
    if x.device == "gpu":
        from ._gpu_ops import gpu_fft_c64, gpu_pointwise_binary

        ax = dim % x.ndim
        full_c64 = gpu_fft_c64(x.to(dtype=_f32), n=orig_len, dim=ax, inverse=False, norm=norm)
        sl = [slice(None)] * full_c64.ndim
        sl[ax] = slice(0, orig_len // 2 + 1)
        out = full_c64[tuple(sl)].contiguous()

        def _gpu_bwd(grad_out: Tensor) -> tuple[Tensor | None]:
            k_bins = grad_out.shape[ax]
            weights = np.ones((k_bins,), dtype=np.float32)
            end_b = (k_bins - 1) if (orig_len % 2 == 0) else k_bins
            if end_b > 1:
                weights[1:end_b] = 0.5
            w_shape = [1] * grad_out.ndim
            w_shape[ax] = k_bins
            w_t = Tensor(weights.reshape(w_shape), dtype=_f32, device="gpu")
            g_scaled = gpu_pointwise_binary(grad_out, w_t, 2)
            full_g = _gpu_hermitian_expand(g_scaled, orig_len, ax)
            adj_norm = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
            dx_full = gpu_fft_c64(full_g, n=orig_len, dim=ax, inverse=True, norm=adj_norm).real
            if dx_full.shape[ax] > x.shape[ax]:
                sl_c = [slice(None)] * dx_full.ndim
                sl_c[ax] = slice(0, x.shape[ax])
                dx_full = dx_full[tuple(sl_c)].contiguous()
            elif dx_full.shape[ax] < x.shape[ax]:
                from ._gpu_ops import gpu_cat

                pad_sh = list(dx_full.shape)
                pad_sh[ax] = x.shape[ax] - dx_full.shape[ax]
                dx_full = gpu_cat([dx_full, Tensor.zeros(tuple(pad_sh), dtype=_f32, device="gpu")], ax)
            return (dx_full.to(dtype=_real_dtype_for(x)),)

        return attach_grad_fn(out, (x,), _gpu_bwd, name="fft.rfft")

    arr = x.numpy().astype(np.float32)
    out_np = np.fft.rfft(arr, n=orig_len, axis=dim, norm=norm).astype(np.complex64)
    out = Tensor(out_np, dtype=_c64, device="cpu")

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g_np = grad_out.numpy().astype(np.complex64).copy()
        axis = dim + g_np.ndim if dim < 0 else dim
        sl_interior = [slice(None)] * g_np.ndim
        end_bin = -1 if (orig_len % 2 == 0) else None
        sl_interior[axis] = slice(1, end_bin)
        g_np[tuple(sl_interior)] *= 0.5
        adj_norm = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
        dx = np.fft.irfft(g_np, n=orig_len, axis=axis, norm=adj_norm)
        if dx.shape[axis] != x.shape[axis]:
            sl_crop = [slice(None)] * dx.ndim
            sl_crop[axis] = slice(0, x.shape[axis])
            dx = dx[tuple(sl_crop)]
        return (Tensor(dx.astype(np.float32), dtype=_real_dtype_for(x), device="cpu"),)

    return attach_grad_fn(out, (x,), _bwd, name="fft.rfft")


def irfft(x: Tensor, n: int | None = None, dim: int = -1, norm: str = "backward") -> Tensor:
    """1D complex-to-real inverse Hermitian FFT."""
    axis = dim + x.ndim if dim < 0 else dim
    out_len = 2 * (x.shape[axis] - 1) if n is None else int(n)
    if x.device == "gpu":
        from ._gpu_ops import gpu_fft_c64, gpu_pointwise_binary

        full_in = _gpu_hermitian_expand(x.to(dtype=_c64), out_len, axis)
        out = gpu_fft_c64(full_in, n=out_len, dim=axis, inverse=True, norm=norm).real

        def _gpu_bwd(grad_out: Tensor) -> tuple[Tensor | None]:
            adj_norm = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
            full_dg = gpu_fft_c64(grad_out.to(dtype=_f32), n=out_len, dim=axis, inverse=False, norm=adj_norm)
            sl = [slice(None)] * full_dg.ndim
            k_bins = out_len // 2 + 1
            sl[axis] = slice(0, k_bins)
            dg = full_dg[tuple(sl)].contiguous()
            weights = np.ones((k_bins,), dtype=np.float32)
            end_b = (k_bins - 1) if (out_len % 2 == 0) else k_bins
            if end_b > 1:
                weights[1:end_b] = 2.0
            w_shape = [1] * dg.ndim
            w_shape[axis] = k_bins
            w_t = Tensor(weights.reshape(w_shape), dtype=_f32, device="gpu")
            return (gpu_pointwise_binary(dg, w_t, 2),)

        return attach_grad_fn(out, (x,), _gpu_bwd, name="fft.irfft")

    arr = x.numpy().astype(np.complex64)
    out_np = np.fft.irfft(arr, n=out_len, axis=axis, norm=norm).astype(np.float32)
    out = Tensor(out_np, dtype=_f32, device="cpu")

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g_np = grad_out.numpy().astype(np.float32)
        adj_norm = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
        dg = np.fft.rfft(g_np, n=out_len, axis=axis, norm=adj_norm).astype(np.complex64)
        sl_interior = [slice(None)] * dg.ndim
        end_bin = -1 if (out_len % 2 == 0) else None
        sl_interior[axis] = slice(1, end_bin)
        dg[tuple(sl_interior)] *= 2.0
        return (Tensor(dg, dtype=_c64, device="cpu"),)

    return attach_grad_fn(out, (x,), _bwd, name="fft.irfft")


def fft2(x: Tensor, s: tuple[int, int] | None = None, dim: tuple[int, int] = (-2, -1), norm: str = "backward") -> Tensor:
    h = fft(x, n=None if s is None else s[0], dim=dim[0], norm=norm)
    return fft(h, n=None if s is None else s[1], dim=dim[1], norm=norm)


def ifft2(x: Tensor, s: tuple[int, int] | None = None, dim: tuple[int, int] = (-2, -1), norm: str = "backward") -> Tensor:
    h = ifft(x, n=None if s is None else s[0], dim=dim[0], norm=norm)
    return ifft(h, n=None if s is None else s[1], dim=dim[1], norm=norm)


def rfft2(x: Tensor, s: tuple[int, int] | None = None, dim: tuple[int, int] = (-2, -1), norm: str = "backward") -> Tensor:
    h = rfft(x, n=None if s is None else s[1], dim=dim[1], norm=norm)
    return fft(h, n=None if s is None else s[0], dim=dim[0], norm=norm)


def irfft2(x: Tensor, s: tuple[int, int] | None = None, dim: tuple[int, int] = (-2, -1), norm: str = "backward") -> Tensor:
    h = ifft(x, n=None if s is None else s[0], dim=dim[0], norm=norm)
    return irfft(h, n=None if s is None else s[1], dim=dim[1], norm=norm)


def hann_window(window_length: int, *, periodic: bool = True, device: str = "cpu") -> Tensor:
    denom = window_length if periodic else max(1, window_length - 1)
    n = np.arange(window_length, dtype=np.float32)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(denom))
    return Tensor(w.astype(np.float32), dtype=_f32, device=device)


def stft(
    x: Tensor,
    n_fft: int,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: Tensor | None = None,
    *,
    center: bool = True,
    normalized: bool = False,
) -> Tensor:
    """Differentiable Short-Time Fourier Transform returning ``(..., freq_bins, frames)`` complex64 Tensor."""
    hop = n_fft // 4 if hop_length is None else int(hop_length)
    wlen = n_fft if win_length is None else int(win_length)
    is_1d = x.ndim == 1

    if x.device == "gpu":
        from . import functional as F

        sig_t = x.unsqueeze(0) if is_1d else x
        batch, length = sig_t.shape
        pad = n_fft // 2 if center else 0
        if pad > 0:
            # Build reflection index gather on GPU so gradients flow back through F.gather
            idx_core = np.arange(length, dtype=np.int64)
            left_idx = np.arange(pad, 0, -1, dtype=np.int64) % max(1, length)
            right_idx = np.clip(length - 2 - np.arange(pad, dtype=np.int64), 0, max(0, length - 1))
            refl_idx = np.broadcast_to(np.concatenate([left_idx, idx_core, right_idx])[None, :], (batch, length + 2 * pad)).copy()
            sig_pad_t = F.gather(sig_t, 1, Tensor(refl_idx, device="gpu"))
        else:
            sig_pad_t = sig_t

        win_t = hann_window(wlen, device="gpu") if window is None else window.to(device="gpu", dtype=_f32)
        if wlen < n_fft:
            left = (n_fft - wlen) // 2
            right = n_fft - wlen - left
            win_t = F.cat(
                [
                    Tensor.zeros((left,), dtype=_f32, device="gpu"),
                    win_t,
                    Tensor.zeros((right,), dtype=_f32, device="gpu"),
                ],
                dim=0,
            )

        n_frames = 1 + (sig_pad_t.shape[-1] - n_fft) // hop
        frame_offsets = (np.arange(n_frames)[:, None] * hop + np.arange(n_fft)[None, :]).reshape(-1)
        gather_idx = np.broadcast_to(frame_offsets[None, :], (batch, n_frames * n_fft)).copy()
        frames_t = F.gather(sig_pad_t, 1, Tensor(gather_idx, device="gpu")).reshape((batch, n_frames, n_fft))
        windowed = frames_t * win_t.reshape((1, 1, n_fft))
        norm_mode = "ortho" if normalized else "backward"
        spec_t = rfft(windowed, n=n_fft, dim=-1, norm=norm_mode).transpose(1, 2).contiguous()
        return spec_t[0] if is_1d else spec_t

    sig = x.numpy().astype(np.float32)
    if is_1d:
        sig = sig[None, :]
    batch, length = sig.shape
    pad = n_fft // 2 if center else 0
    sig_pad = np.pad(sig, ((0, 0), (pad, pad)), mode="reflect") if pad > 0 else sig

    win_np = hann_window(wlen).numpy() if window is None else window.numpy().astype(np.float32)
    if wlen < n_fft:
        left = (n_fft - wlen) // 2
        win_np = np.pad(win_np, (left, n_fft - wlen - left))

    n_frames = 1 + (sig_pad.shape[-1] - n_fft) // hop
    shape = (batch, n_frames, n_fft)
    strides = (sig_pad.strides[0], sig_pad.strides[1] * hop, sig_pad.strides[1])
    frames = np.lib.stride_tricks.as_strided(sig_pad, shape=shape, strides=strides) * win_np[None, None, :]
    norm_mode = "ortho" if normalized else "backward"
    spec = np.fft.rfft(frames, n=n_fft, axis=-1, norm=norm_mode).transpose(0, 2, 1).astype(np.complex64)
    if is_1d:
        spec = spec[0]
    out = Tensor(spec, dtype=_c64, device="cpu")

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g = grad_out.numpy().astype(np.complex64)
        if is_1d:
            g = g[None, ...]
        g_t = g.transpose(0, 2, 1).copy()
        end_bin = -1 if (n_fft % 2 == 0) else None
        g_t[:, :, 1:end_bin] *= 0.5
        adj_norm = "ortho" if normalized else "forward"
        grad_frames = np.fft.irfft(g_t, n=n_fft, axis=-1, norm=adj_norm).astype(np.float32) * win_np[None, None, :]

        grad_pad = np.zeros((batch, sig_pad.shape[-1]), dtype=np.float32)
        for f in range(n_frames):
            s = f * hop
            grad_pad[:, s : s + n_fft] += grad_frames[:, f, :]

        if pad > 0:
            dx = grad_pad[:, pad : pad + length].copy()
            if length > 1:
                left_ref = grad_pad[:, :pad][:, ::-1]
                right_ref = grad_pad[:, pad + length :][:, ::-1]
                dx[:, 1 : 1 + left_ref.shape[1]] += left_ref[:, : max(0, length - 1)]
                rlen = min(right_ref.shape[1], max(0, length - 1))
                if rlen > 0:
                    dx[:, -1 - rlen : -1] += right_ref[:, :rlen]
        else:
            dx = grad_pad
        if is_1d:
            dx = dx[0]
        return (Tensor(dx, dtype=_real_dtype_for(x), device="cpu"),)

    return attach_grad_fn(out, (x,), _bwd, name="fft.stft")
