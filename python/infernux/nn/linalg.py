"""Differentiable linear algebra operators (matmul, bmm, einsum, solve, inv, cholesky, svd, norm)."""

from __future__ import annotations

import math
import numpy as np

from ._autograd_tape import _unbroadcast, attach_grad_fn
from ._tensor import Tensor, as_tensor
from .amp import get_autocast_dtype, is_autocast_enabled
from .dtypes import resolve_dtype


def _host_exec_dtype(t: Tensor) -> np.dtype:
    if t._dtype_desc.name == "complex64":
        return np.dtype(np.complex64)
    if t._dtype_desc.name == "float64":
        return np.dtype(np.float64)
    return np.dtype(np.float32)


def _require_cpu(operation: str, *values: Tensor) -> None:
    if any(value.device != "cpu" for value in values):
        raise NotImplementedError(f"{operation} requires a CPU Tensor. Transfer the input explicitly.")


def _wrap_result(arr: np.ndarray, ref: Tensor) -> Tensor:
    out_dt = resolve_dtype(np.complex64) if np.iscomplexobj(arr) else ref._dtype_desc
    if not out_dt.is_floating_point and not out_dt.is_complex:
        out_dt = resolve_dtype(arr.dtype)
    return Tensor(arr, dtype=out_dt, device=ref.device)


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """General N-D matrix multiplication supporting static Plan capture, GPU tiled GEMM, and higher-order AD."""
    from ._plan import _Symbol, _capture

    if isinstance(a, _Symbol) or isinstance(b, _Symbol):
        cap = a.capture if isinstance(a, _Symbol) else b.capture
        return cap.matmul(a, b)
    if (cap := _capture.get()) is not None:
        return cap.matmul(a, b)

    a_t = a if isinstance(a, Tensor) else as_tensor(a)
    b_t = b if isinstance(b, Tensor) else as_tensor(b, device=a_t.device)
    if a_t.device != b_t.device:
        raise ValueError("matmul operands must be on the same device")

    out_ref_dt = (
        get_autocast_dtype()
        if (is_autocast_enabled(a_t.device) and a_t._dtype_desc.is_floating_point and b_t._dtype_desc.is_floating_point and not a_t._dtype_desc.is_complex)
        else (a_t._dtype_desc if a_t._dtype_desc.bit_width >= b_t._dtype_desc.bit_width else b_t._dtype_desc)
    )

    if a_t.device == "gpu":
        from ._gpu_ops import gpu_matmul

        out = gpu_matmul(a_t, b_t, out_dtype=out_ref_dt)
    else:
        exec_dt = np.result_type(_host_exec_dtype(a_t), _host_exec_dtype(b_t))
        a_np = a_t.numpy().astype(exec_dt, copy=False)
        b_np = b_t.numpy().astype(exec_dt, copy=False)
        out_np = np.matmul(a_np, b_np)
        out = Tensor(out_np, dtype=resolve_dtype(np.complex64) if np.iscomplexobj(out_np) else out_ref_dt, device="cpu")

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        da = db = None
        if a_t.requires_grad:
            if a_t.ndim == 1 and b_t.ndim == 1:
                da = grad_out * b_t.conj() if b_t._dtype_desc.is_complex else grad_out * b_t
            elif a_t.ndim == 1:
                da = matmul(grad_out.unsqueeze(-2), b_t.mT).squeeze(-2)
            elif b_t.ndim == 1:
                da = matmul(grad_out.unsqueeze(-1), b_t.unsqueeze(-2))
            else:
                bt = b_t.mT.conj() if b_t._dtype_desc.is_complex else b_t.mT
                da = _unbroadcast(matmul(grad_out, bt), a_t.shape, create_graph=grad_out.requires_grad)
        if b_t.requires_grad:
            if a_t.ndim == 1 and b_t.ndim == 1:
                db = grad_out * a_t.conj() if a_t._dtype_desc.is_complex else grad_out * a_t
            elif a_t.ndim == 1:
                db = matmul(a_t.unsqueeze(-1), grad_out.unsqueeze(-2))
            elif b_t.ndim == 1:
                db = matmul(a_t.mT, grad_out.unsqueeze(-1)).squeeze(-1)
            else:
                at = a_t.mT.conj() if a_t._dtype_desc.is_complex else a_t.mT
                db = _unbroadcast(matmul(at, grad_out), b_t.shape, create_graph=grad_out.requires_grad)
        return da, db

    return attach_grad_fn(out, (a_t, b_t), _bwd, name="matmul")


def bmm(a: Tensor, b: Tensor) -> Tensor:
    """Batched 3D matrix multiplication ``(B, N, M) @ (B, M, P) -> (B, N, P)``."""
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        raise ValueError(f"bmm requires matching 3D shapes (B, N, M) and (B, M, P), got {a.shape} and {b.shape}")
    return matmul(a, b)


def _try_gpu_binary_einsum(sa: str, sb: str, rhs: str, a: Tensor, b: Tensor) -> Tensor | None:
    """Lower general 2-operand contraction to GPU permute + reshape + tiled matmul without host copies."""
    if len(set(sa)) != len(sa) or len(set(sb)) != len(sb) or len(set(rhs)) != len(rhs):
        return None
    set_a, set_b, set_out = set(sa), set(sb), set(rhs)
    # Sum out any unshared free axes before contraction
    sum_a = tuple(i for i, ch in enumerate(sa) if ch not in set_b and ch not in set_out)
    if sum_a:
        a = a.detach().sum(dim=sum_a, keepdim=False)
        sa = "".join(ch for i, ch in enumerate(sa) if i not in sum_a)
        set_a = set(sa)
    sum_b = tuple(i for i, ch in enumerate(sb) if ch not in set_a and ch not in set_out)
    if sum_b:
        b = b.detach().sum(dim=sum_b, keepdim=False)
        sb = "".join(ch for i, ch in enumerate(sb) if i not in sum_b)
        set_b = set(sb)

    batch_chars = [ch for ch in rhs if ch in set_a and ch in set_b]
    m_chars = [ch for ch in rhs if ch in set_a and ch not in set_b]
    n_chars = [ch for ch in rhs if ch in set_b and ch not in set_a]
    k_chars = [ch for ch in sa if ch in set_b and ch not in set_out]
    if set(batch_chars) | set(m_chars) | set(k_chars) != set_a:
        return None
    if set(batch_chars) | set(n_chars) | set(k_chars) != set_b:
        return None
    if len(batch_chars) > 4:
        return None

    dim_sizes: dict[str, int] = {}
    for ch, sz in zip(sa, a.shape):
        dim_sizes[ch] = max(dim_sizes.get(ch, 1), sz)
    for ch, sz in zip(sb, b.shape):
        dim_sizes[ch] = max(dim_sizes.get(ch, 1), sz)

    perm_a = [sa.index(ch) for ch in (*batch_chars, *m_chars, *k_chars)]
    perm_b = [sb.index(ch) for ch in (*batch_chars, *k_chars, *n_chars)]
    ap = a.detach().permute(perm_a).contiguous() if perm_a != list(range(a.ndim)) else a.detach().contiguous()
    bp = b.detach().permute(perm_b).contiguous() if perm_b != list(range(b.ndim)) else b.detach().contiguous()

    a_bshape = tuple(a.shape[sa.index(ch)] for ch in batch_chars)
    b_bshape = tuple(b.shape[sb.index(ch)] for ch in batch_chars)
    M = math.prod(dim_sizes[ch] for ch in m_chars) if m_chars else 1
    N = math.prod(dim_sizes[ch] for ch in n_chars) if n_chars else 1
    K = math.prod(dim_sizes[ch] for ch in k_chars) if k_chars else 1

    from ._gpu_ops import gpu_matmul_raw_f32, gpu_matmul

    a_3d = ap.reshape((*a_bshape, M, K))
    b_3d = bp.reshape((*b_bshape, K, N))
    c = gpu_matmul(a_3d, b_3d) if (a._dtype_desc.is_complex or b._dtype_desc.is_complex) else gpu_matmul_raw_f32(a_3d, b_3d)
    canon_chars = [*batch_chars, *m_chars, *n_chars]
    canon_shape = tuple(dim_sizes[ch] for ch in canon_chars)
    c_nd = c.reshape(canon_shape) if canon_shape else c.reshape(())
    if canon_chars != list(rhs):
        out_perm = [canon_chars.index(ch) for ch in rhs]
        c_nd = c_nd.permute(out_perm).contiguous()
    return c_nd


def _gpu_dedup_diag_operand(spec: str, t: Tensor) -> tuple[str, Tensor]:
    """Collapse repeated index labels on a single GPU operand via GPU diagonal extraction."""
    from ._gpu_ops import gpu_diag_extract_f32

    cur_spec = spec
    cur_t = t.detach()
    while len(set(cur_spec)) != len(cur_spec):
        dup_ch = next(ch for ch in cur_spec if cur_spec.count(ch) >= 2)
        i0 = cur_spec.index(dup_ch)
        i1 = cur_spec.index(dup_ch, i0 + 1)
        cur_t = gpu_diag_extract_f32(cur_t, i0, i1)
        cur_spec = "".join(ch for idx, ch in enumerate(cur_spec) if idx not in (i0, i1)) + dup_ch
    return cur_spec, cur_t


def _gpu_unary_einsum(s0: str, rhs: str, t0: Tensor) -> Tensor | None:
    if len(set(rhs)) != len(rhs):
        return None
    s_dedup, cur = _gpu_dedup_diag_operand(s0, t0)
    if not set(rhs).issubset(set(s_dedup)):
        return None
    sum_ax = tuple(i for i, ch in enumerate(s_dedup) if ch not in rhs)
    if sum_ax:
        cur = cur.sum(dim=sum_ax, keepdim=False)
        s_dedup = "".join(ch for i, ch in enumerate(s_dedup) if i not in sum_ax)
    if list(s_dedup) != list(rhs):
        cur = cur.permute([s_dedup.index(ch) for ch in rhs]).contiguous()
    return cur


def einsum(subscripts: str, *operands: Tensor) -> Tensor:
    """Differentiable Einstein summation over arbitrary Tensor contractions."""
    if not operands:
        raise ValueError("einsum requires at least one operand")
    tensors = tuple(op if isinstance(op, Tensor) else as_tensor(op) for op in operands)
    ref = tensors[0]
    for t in tensors[1:]:
        if t.device != ref.device:
            raise ValueError("all einsum operands must reside on the same device")

    sub = subscripts.replace(" ", "")
    if "->" in sub:
        lhs, rhs = sub.split("->")
    else:
        lhs = sub
        counts: dict[str, int] = {}
        for ch in lhs.replace(",", ""):
            counts[ch] = counts.get(ch, 0) + 1
        rhs = "".join(sorted(ch for ch, c in counts.items() if c == 1))
    in_specs = lhs.split(",")
    if len(in_specs) != len(tensors):
        raise ValueError(f"einsum subscript specifies {len(in_specs)} inputs, got {len(tensors)}")

    out: Tensor | None = None
    if ref.device == "gpu":
        if "." in sub:
            raise NotImplementedError("GPU einsum does not support ellipsis")
        deduped = [_gpu_dedup_diag_operand(sp, t) for sp, t in zip(in_specs, tensors)]
        if len(deduped) == 1:
            out = _gpu_unary_einsum(deduped[0][0], rhs, deduped[0][1])
        elif len(deduped) == 2:
            out = _try_gpu_binary_einsum(deduped[0][0], deduped[1][0], rhs, deduped[0][1], deduped[1][1])
        else:
            cur_spec, cur_t = deduped[0]
            ok = True
            for step_i in range(1, len(deduped)):
                nxt_spec, nxt_t = deduped[step_i]
                if step_i == len(deduped) - 1:
                    step_rhs = rhs
                else:
                    later_chars = set(rhs)
                    for rem_sp, _ in deduped[step_i + 1 :]:
                        later_chars.update(rem_sp)
                    combined = list(dict.fromkeys(cur_spec + nxt_spec))
                    step_rhs = "".join(ch for ch in combined if ch in later_chars)
                nxt_out = _try_gpu_binary_einsum(cur_spec, nxt_spec, step_rhs, cur_t, nxt_t)
                if nxt_out is None:
                    ok = False
                    break
                cur_spec, cur_t = step_rhs, nxt_out
            if ok:
                out = cur_t
        if out is None:
            raise NotImplementedError("GPU einsum does not support this contraction")

    if out is None:
        np_ops = [t.detach().numpy().astype(_host_exec_dtype(t), copy=False) for t in tensors]
        out_np = np.einsum(f"{lhs}->{rhs}", *np_ops, optimize=True)
        out = _wrap_result(out_np, ref)

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None, ...]:
        grads: list[Tensor | None] = []
        for idx, t in enumerate(tensors):
            if not t.requires_grad:
                grads.append(None)
                continue
            target_spec = in_specs[idx]
            other_specs = [in_specs[j] for j in range(len(tensors)) if j != idx]
            other_ops = [tensors[j] for j in range(len(tensors)) if j != idx]
            bwd_lhs = ",".join([rhs, *other_specs])
            available = set(bwd_lhs.replace(",", ""))
            reduced_target = "".join(ch for ch in dict.fromkeys(target_spec) if ch in available)
            grad_term = einsum(f"{bwd_lhs}->{reduced_target}", grad_out, *other_ops)
            if reduced_target != target_spec or grad_term.shape != t.shape:
                if t.device == "gpu":
                    from . import functional as F

                    g_cur = grad_term
                    for axis, name in enumerate(target_spec):
                        if name not in reduced_target:
                            g_cur = g_cur.unsqueeze(axis)
                    reduced_shape = tuple(1 if size == 1 else current for current, size in zip(g_cur.shape, t.shape))
                    grad_term = _unbroadcast(g_cur, reduced_shape, create_graph=g_cur.requires_grad) * F.ones_like(t)
                else:
                    arr = grad_term.detach().numpy()
                    full = np.zeros(t.shape, dtype=arr.dtype)
                    if reduced_target == target_spec:
                        full[...] = np.broadcast_to(arr, t.shape)
                    else:
                        np.einsum(f"{target_spec}->{reduced_target}", full)[...] = arr
                    grad_term = _wrap_result(full, t)
            grads.append(grad_term)
        return tuple(grads)

    return attach_grad_fn(out, tensors, _bwd, name="einsum")


def solve(A: Tensor, B: Tensor) -> Tensor:
    """Solve batched linear systems ``A X = B`` with implicit-differentiation VJP."""
    if A.device != B.device:
        raise ValueError("linalg.solve operands must reside on the same device")
    vec_rhs = B.ndim == A.ndim - 1
    if A.device == "gpu":
        if A._dtype_desc.is_complex or B._dtype_desc.is_complex:
            _require_cpu("complex linalg.solve", A, B)
        from ._gpu_ops import gpu_lu_solve_f32

        X = gpu_lu_solve_f32(A, B)
    else:
        a_np = A.detach().numpy().astype(_host_exec_dtype(A))
        b_np = B.detach().numpy().astype(_host_exec_dtype(B))
        if vec_rhs:
            x_np = np.linalg.solve(a_np, b_np[..., None])[..., 0]
        else:
            x_np = np.linalg.solve(a_np, b_np)
        X = _wrap_result(x_np, A)

    def _bwd(grad_x: Tensor) -> tuple[Tensor | None, Tensor | None]:
        gx = grad_x.unsqueeze(-1) if vec_rhs else grad_x
        v = solve(A.mT, gx)
        db = v.squeeze(-1) if vec_rhs else v
        da = None
        if A.requires_grad:
            x_mat = X.unsqueeze(-1) if vec_rhs else X
            da = -matmul(v, x_mat.mT)
        return da, db if B.requires_grad else None

    return attach_grad_fn(X, (A, B), _bwd, name="linalg.solve")


def inv(A: Tensor) -> Tensor:
    """Batched matrix inverse ``A^{-1}`` with analytic VJP ``-A^{-T} dY A^{-T}``."""
    if A.device == "gpu":
        if A._dtype_desc.is_complex:
            _require_cpu("complex linalg.inv", A)
        from ._gpu_ops import gpu_eye_f32, gpu_lu_solve_f32

        eye = gpu_eye_f32(A.shape[-1], A.shape[:-2], A._dtype_desc)
        inv_t = gpu_lu_solve_f32(A, eye)
    else:
        a_np = A.detach().numpy().astype(_host_exec_dtype(A))
        inv_np = np.linalg.inv(a_np)
        inv_t = _wrap_result(inv_np, A)

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        inv_mt = inv_t.mT
        return (-matmul(matmul(inv_mt, grad_out), inv_mt),)

    return attach_grad_fn(inv_t, (A,), _bwd, name="linalg.inv")


def cholesky(A: Tensor, *, upper: bool = False) -> Tensor:
    """Batched Cholesky decomposition ``A = L L^T`` (or ``U^T U``) with Murray triangular VJP."""
    if A.device == "gpu":
        if A._dtype_desc.is_complex:
            _require_cpu("complex linalg.cholesky", A)
        from ._gpu_ops import gpu_cholesky_f32, gpu_tril_f32

        out = gpu_cholesky_f32(A, upper=upper)

        def _gpu_chol_bwd(grad_out: Tensor) -> tuple[Tensor | None]:
            L_low = out.detach().mT if upper else out.detach()
            g_low = grad_out.mT if upper else grad_out
            P = matmul(L_low.mT, gpu_tril_f32(g_low))
            phi = gpu_tril_f32(P, half_diag=True)
            inv_L = inv(L_low)
            S = matmul(matmul(inv_L.mT, phi), inv_L)
            dA = 0.5 * (S + S.mT)
            return (dA,)

        return attach_grad_fn(out, (A,), _gpu_chol_bwd, name="linalg.cholesky")

    a_np = A.detach().numpy().astype(np.float64 if A._dtype_desc.name == "float64" else np.float32)
    L_np = np.linalg.cholesky(a_np)
    if upper:
        L_np = np.swapaxes(L_np, -2, -1)
    out = _wrap_result(L_np, A)

    def _bwd(grad_out: Tensor) -> tuple[Tensor | None]:
        g_np = grad_out.detach().numpy().astype(a_np.dtype)
        L_low = np.swapaxes(L_np, -2, -1) if upper else L_np
        g_low = np.swapaxes(g_np, -2, -1) if upper else g_np
        P = np.matmul(np.swapaxes(L_low, -2, -1), np.tril(g_low))
        phi = np.tril(P)
        idx = np.arange(P.shape[-1])
        phi[..., idx, idx] *= 0.5
        inv_L = np.linalg.inv(L_low)
        S = np.matmul(np.matmul(np.swapaxes(inv_L, -2, -1), phi), inv_L)
        dA = 0.5 * (S + np.swapaxes(S, -2, -1))
        return (_wrap_result(dA, A),)

    return attach_grad_fn(out, (A,), _bwd, name="linalg.cholesky")


def svd(A: Tensor, *, full_matrices: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Batched Singular Value Decomposition ``(U, S, Vh)`` with singular value and subspace VJPs."""
    if A.device == "gpu":
        if A._dtype_desc.is_complex:
            _require_cpu("complex linalg.svd", A)
        from . import functional as F
        from ._gpu_ops import gpu_eye_f32, gpu_pointwise_binary, gpu_svd_jacobi_f32
        from .dtypes import bool_ as _bool_dt, float32 as _f32_dt

        U, S, Vh = gpu_svd_jacobi_f32(A, full_matrices=full_matrices)
        if A.requires_grad:
            u_det = U.detach()
            s_det = S.detach()
            vh_det = Vh.detach()

            def _make_gpu_svd_bwd(which: int):
                def _bwd_gpu(g: Tensor) -> tuple[Tensor | None]:
                    k = s_det.shape[-1]
                    sl_u = (*([slice(None)] * (u_det.ndim - 2)), slice(None), slice(0, k))
                    sl_vh = (*([slice(None)] * (vh_det.ndim - 2)), slice(0, k), slice(None))
                    u_k = u_det[sl_u].contiguous()
                    vh_k = vh_det[sl_vh].contiguous()
                    v_k = vh_k.mT
                    if which == 1:
                        return (matmul(u_k * g.unsqueeze(-2), vh_k),)

                    s_f32 = s_det.to(dtype=_f32_dt)
                    s2 = s_f32 * s_f32
                    diff = s2.unsqueeze(-1) - s2.unsqueeze(-2)
                    eps_t = Tensor(np.array([1.0e-12], dtype=np.float32), device="gpu")
                    one_t = Tensor(np.array([1.0], dtype=np.float32), device="gpu")
                    zero_t = Tensor(np.array([0.0], dtype=np.float32), device="gpu")
                    valid = gpu_pointwise_binary(F.abs(diff), eps_t, 10, out_dtype=_bool_dt)
                    safe_diff = F.where(valid, diff, one_t)
                    off_diag = 1.0 - gpu_eye_f32(k, (), _f32_dt)
                    F_mat = (F.where(valid, 1.0 / safe_diff, zero_t) * off_diag).to(dtype=A._dtype_desc)

                    s_valid = gpu_pointwise_binary(s_f32, eps_t, 10, out_dtype=_bool_dt)
                    safe_s = F.where(s_valid, s_f32, one_t)
                    inv_s = F.where(s_valid, 1.0 / safe_s, zero_t).to(dtype=A._dtype_desc)

                    if which == 0:
                        gu = g[sl_u].contiguous()
                        ut_gu = matmul(u_k.mT, gu)
                        skew = F_mat * (ut_gu - ut_gu.mT)
                        term1 = matmul(u_k, skew * s_det.unsqueeze(-2))
                        proj = gu - matmul(u_k, ut_gu)
                        term2 = proj * inv_s.unsqueeze(-2)
                        return (matmul(term1 + term2, vh_k),)

                    gvh = g[sl_vh].contiguous()
                    gv = gvh.mT
                    vt_gv = matmul(vh_k, gv)
                    skew = F_mat * (vt_gv - vt_gv.mT)
                    term1 = matmul(s_det.unsqueeze(-1) * skew, vh_k)
                    proj = gv - matmul(v_k, vt_gv)
                    term2 = (proj * inv_s.unsqueeze(-2)).mT
                    return (matmul(u_k, term1 + term2),)

                return _bwd_gpu

            U = attach_grad_fn(U, (A,), _make_gpu_svd_bwd(0), name="linalg.svd.U")
            S = attach_grad_fn(S, (A,), _make_gpu_svd_bwd(1), name="linalg.svd.S")
            Vh = attach_grad_fn(Vh, (A,), _make_gpu_svd_bwd(2), name="linalg.svd.Vh")
        return U, S, Vh

    dt = np.float64 if A._dtype_desc.name == "float64" else np.float32
    a_np = A.detach().numpy().astype(dt)
    u_np, s_np, vh_np = np.linalg.svd(a_np, full_matrices=full_matrices)
    U = _wrap_result(u_np, A)
    S = _wrap_result(s_np, A)
    Vh = _wrap_result(vh_np, A)

    if A.requires_grad:
        def _make_svd_bwd(which: int):
            def _bwd(g: Tensor) -> tuple[Tensor | None]:
                g_arr = g.detach().numpy().astype(dt)
                k = s_np.shape[-1]
                u_k = u_np[..., :, :k]
                vh_k = vh_np[..., :k, :]
                v_k = np.swapaxes(vh_k, -2, -1)
                if which == 1:
                    dA = np.matmul(u_k * g_arr[..., None, :], vh_k)
                    return (_wrap_result(dA, A),)
                s2 = s_np ** 2
                diff = s2[..., :, None] - s2[..., None, :]
                F_mat = np.where(np.abs(diff) > 1e-12, 1.0 / np.where(np.abs(diff) > 1e-12, diff, 1.0), 0.0)
                idx = np.arange(k)
                F_mat[..., idx, idx] = 0.0
                if which == 0:
                    gu = g_arr[..., :, :k]
                    ut_gu = np.matmul(np.swapaxes(u_k, -2, -1), gu)
                    skew = F_mat * (ut_gu - np.swapaxes(ut_gu, -2, -1))
                    term1 = np.matmul(u_k, skew * s_np[..., None, :])
                    proj = gu - np.matmul(u_k, ut_gu)
                    inv_s = np.where(s_np > 1e-12, 1.0 / np.where(s_np > 1e-12, s_np, 1.0), 0.0)
                    term2 = proj * inv_s[..., None, :]
                    dA = np.matmul(term1 + term2, vh_k)
                    return (_wrap_result(dA, A),)
                gvh = g_arr[..., :k, :]
                gv = np.swapaxes(gvh, -2, -1)
                vt_gv = np.matmul(vh_k, gv)
                skew = F_mat * (vt_gv - np.swapaxes(vt_gv, -2, -1))
                term1 = np.matmul(s_np[..., :, None] * skew, vh_k)
                proj = gv - np.matmul(v_k, vt_gv)
                inv_s = np.where(s_np > 1e-12, 1.0 / np.where(s_np > 1e-12, s_np, 1.0), 0.0)
                term2 = np.swapaxes(proj * inv_s[..., None, :], -2, -1)
                dA = np.matmul(u_k, term1 + term2)
                return (_wrap_result(dA, A),)

            return _bwd

        U = attach_grad_fn(U, (A,), _make_svd_bwd(0), name="linalg.svd.U")
        S = attach_grad_fn(S, (A,), _make_svd_bwd(1), name="linalg.svd.S")
        Vh = attach_grad_fn(Vh, (A,), _make_svd_bwd(2), name="linalg.svd.Vh")

    return U, S, Vh


def norm(x: Tensor, ord=None, dim=None, keepdim: bool = False) -> Tensor:
    """Vector or matrix norm, using the shared reductions and SVD."""
    from . import functional as F
    from ._grad import is_grad_enabled

    axes = tuple(dim) if isinstance(dim, (tuple, list)) else dim
    if ord is not None and axes is None and x.ndim == 2:
        axes = (-2, -1)
    matrix = isinstance(axes, tuple) and len(axes) == 2

    if ord is None or (matrix and ord == "fro") or (not matrix and ord == 2):
        squares = (x * x.conj()).real if x._dtype_desc.is_complex else x * x
        lengths = squares.sum(dim=axes, keepdim=True).sqrt()
        reduced = tuple(range(x.ndim)) if axes is None else axes if isinstance(axes, tuple) else (axes,)

        def _bwd(gradient):
            if not keepdim:
                gradient = gradient.reshape(lengths.shape)
            # The zero vector has a zero subgradient. Keep the forward norm exact.
            denominator = F.clamp(lengths, min=float(np.finfo(_host_exec_dtype(x)).tiny))
            return ((x / denominator) * gradient,)

        slots = {axis % x.ndim for axis in reduced}
        shape = tuple(size for i, size in enumerate(x.shape) if i not in slots)
        out = lengths if keepdim else lengths.reshape(shape)
        return attach_grad_fn(out.detach(), (x,), _bwd, name="linalg.norm")

    if matrix and ord in (2, -2, "nuc") and not x._dtype_desc.is_complex:
        row, col = (axis % x.ndim for axis in axes)
        dims = tuple(i for i in range(x.ndim) if i not in (row, col))
        _, values, _ = svd(x.permute(*dims, row, col))
        if ord == "nuc":
            result = values.sum(dim=-1)
        elif ord == 2:
            result = F.amax(values, dim=-1)
        else:
            result = F.amin(values, dim=-1)
        if keepdim:
            shape = tuple(1 if i in (row, col) else size for i, size in enumerate(x.shape))
        else:
            shape = tuple(x.shape[i] for i in dims)
        return result.reshape(shape)

    if not matrix and ord == 1:
        return F.abs(x).sum(dim=axes, keepdim=keepdim)
    if not matrix and ord == float("inf"):
        return F.amax(F.abs(x), dim=axes, keepdim=keepdim)
    if x.requires_grad and is_grad_enabled():
        raise NotImplementedError(f"linalg.norm does not have a gradient for ord={ord!r} and dim={dim!r}")
    _require_cpu(f"linalg.norm with ord={ord!r}", x)
    values = x.detach().numpy().astype(_host_exec_dtype(x), copy=False)
    result = np.linalg.norm(values, ord=ord, axis=axes, keepdims=keepdim)
    dtype = np.float32 if x._dtype_desc.is_complex else x._dtype_desc
    return Tensor(np.asarray(result), dtype=dtype, device=x.device)
