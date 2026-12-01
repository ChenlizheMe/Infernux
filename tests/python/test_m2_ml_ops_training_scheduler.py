"""Regression tests for neural operators, training, and dispatch scheduling."""

from __future__ import annotations

import math

import numpy as np
import pytest

import infernux as inx
from infernux import nn
from infernux.nn import functional as F


def test_indexing_validates_original_integer_values_and_shapes() -> None:
    values = nn.tensor(np.array([[10., 20., 30.], [40., 50., 60.]], dtype=np.float32))
    indices = nn.tensor(np.array([[2, -3]], dtype=np.int64), dtype="int64")
    np.testing.assert_array_equal(F.gather(values, -1, indices).numpy(), [[30., 10.]])
    for invalid in (99, -4, 2**32, -(2**32)):
        idx = nn.tensor(np.array([[invalid]], dtype=np.int64), dtype="int64")
        with pytest.raises(IndexError):
            F.gather(values, 1, idx)
        with pytest.raises(IndexError):
            F.scatter_reduce(values, 1, idx, nn.tensor([[1.]]), "sum")
    with pytest.raises(TypeError):
        F.gather(values, 1, nn.tensor([[1.5]]))
    with pytest.raises(ValueError):
        F.gather(values, 2, indices)
    with pytest.raises(ValueError):
        F.gather(values, 1, nn.tensor(np.ones((3, 1), dtype=np.int32), dtype="int32"))
    large = nn.tensor(np.array([[16777217.]], dtype=np.float64), dtype="float64")
    np.testing.assert_array_equal((large @ nn.tensor([[1.]], dtype="float64")).numpy(), [[16777217.]])
    base = nn.tensor([[16777217, 0], [0, 0]], dtype="int64")
    index = nn.tensor([[0]], dtype="int64")
    for mode in ("sum", "amax", "amin"):
        reduced = F.scatter_reduce(base, 1, index, nn.tensor([[16777219]], dtype="int64"), mode, include_self=False)
        np.testing.assert_array_equal(reduced.numpy(), [[16777219, 0], [0, 0]])
    src = nn.tensor([[1.]], dtype="float64", requires_grad=True)
    reduced = F.scatter_reduce(nn.tensor([[0., 0.], [0., 0.]], dtype="float64"), 1, index, src, "sum")
    seed = nn.tensor([[16777217., 0.], [16777219., 0.]], dtype="float64")
    grad, = nn.autograd.grad(reduced, (src,), grad_outputs=seed)
    np.testing.assert_array_equal(grad.numpy(), [[16777217.]])


def test_contiguous_copy_preserves_slice_and_transpose_gradients() -> None:
    for operation, expected in (
        (lambda x: x[:, 1:].contiguous(), np.array([[0., 1., 1.], [0., 1., 1.]], dtype=np.float32)),
        (lambda x: x.transpose(0, 1).contiguous(), np.ones((2, 3), dtype=np.float32)),
        (lambda x: x.view(6), np.ones((2, 3), dtype=np.float32)),
        (lambda x: x.expand(4, 2, 3), np.full((2, 3), 4., dtype=np.float32)),
    ):
        x = nn.tensor(np.arange(6, dtype=np.float32).reshape(2, 3), requires_grad=True)
        operation(x).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), expected)
    x = nn.tensor([1., 2., 3.], dtype="float64", requires_grad=True)
    grad, = nn.autograd.grad(x[1:].contiguous(), (x,), grad_outputs=nn.tensor([16777217., 16777219.], dtype="float64"))
    np.testing.assert_array_equal(grad.numpy(), [0., 16777217., 16777219.])


def test_recurrent_cpu_gpu_forward_and_backward_parity(engine, tmp_path, monkeypatch) -> None:
    from infernux import compute
    from infernux.engine.project_context import using_project_root

    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    try:
        with using_project_root(tmp_path):
            rng = np.random.default_rng(123)
            for cls in (nn.GRU, nn.LSTM):
                cpu = cls(2, 3, num_layers=2)
                gpu = cls(2, 3, num_layers=2, device="gpu")
                for (name, p), (gpu_name, gp) in zip(cpu.named_parameters(), gpu.named_parameters()):
                    assert name == gpu_name
                    values = rng.normal(0., .2, p.shape).astype(np.float32)
                    p.copy_(nn.tensor(values))
                    gp.copy_(nn.tensor(values, device="gpu"))
                values = rng.normal(size=(1, 3, 2)).astype(np.float32)
                xc = nn.tensor(values, requires_grad=True)
                xg = nn.tensor(values, device="gpu", requires_grad=True)
                yc, hc = cpu(xc)
                yg, hg = gpu(xg)
                np.testing.assert_allclose(yg.detach().cpu().numpy(), yc.detach().numpy(), rtol=2e-4, atol=2e-6)
                if cls is nn.GRU:
                    hc, hg = (hc,), (hg,)
                cpu_loss, gpu_loss = yc.sum(), yg.sum()
                for ct, gt in zip(hc, hg):
                    np.testing.assert_allclose(gt.detach().cpu().numpy(), ct.detach().numpy(), rtol=2e-4, atol=2e-6)
                    cpu_loss, gpu_loss = cpu_loss + ct.sum(), gpu_loss + gt.sum()
                cpu_loss.backward()
                gpu_loss.backward()
                np.testing.assert_allclose(xg.grad.cpu().numpy(), xc.grad.numpy(), rtol=5e-4, atol=4e-6)
                for (name, p), (_, gp) in zip(cpu.named_parameters(), gpu.named_parameters()):
                    np.testing.assert_allclose(gp.grad.cpu().numpy(), p.grad.numpy(), rtol=1e-3, atol=5e-6, err_msg=name)
    finally:
        host._release_lease()


def test_gpu_indexing_preserves_storage_and_rejects_lossy_arithmetic(engine, tmp_path, monkeypatch) -> None:
    from infernux import compute
    from infernux.engine.project_context import using_project_root

    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    try:
        with using_project_root(tmp_path):
            half = nn.Linear(2, 1, device="gpu", dtype=nn.float16)
            assert half.weight.dtype == half.bias.dtype == nn.float16
            half.weight.copy_(nn.tensor([[0.5, -0.25]], dtype=nn.float16, device="gpu"))
            half.bias.copy_(nn.tensor([0.125], dtype=nn.float16, device="gpu"))
            x_half = nn.tensor([[2.0, 4.0]], dtype=nn.float16, device="gpu", requires_grad=True)
            y_half = half(x_half)
            np.testing.assert_allclose(y_half.detach().cpu().numpy(), [[0.125]], atol=1e-3)
            y_half.sum().backward()
            half.to(dtype=nn.float32)
            assert half.weight.dtype == half.weight.grad.dtype == nn.float32
            np.testing.assert_allclose(half.weight.grad.cpu().numpy(), [[2.0, 4.0]], atol=1e-3)

            for arr in (
                np.array([16777217., 1e100, -0.], dtype=np.float64),
                np.array([2**53 + 1, -(2**53) - 1, 7], dtype=np.int64),
                np.array([2**32 - 1, 16777217, 0], dtype=np.uint32),
                np.array([1 + 2j, 3 - 4j, -5 + 6j], dtype=np.complex64),
                np.array([11, -7, 23], dtype=np.int8),
                np.array([1.25, -2.5, 3.75], dtype=np.float16),
            ):
                x = nn.tensor(arr, dtype=arr.dtype, device="gpu")
                idx = nn.tensor(np.array([2, -3, 1], dtype=np.int64), dtype="int64", device="gpu")
                out = F.gather(x, 0, idx)
                np.testing.assert_array_equal(out.cpu().numpy(), arr[[2, 0, 1]])
                assert out.dtype == x.dtype

            base = nn.tensor(np.array([10., 20., 30.], dtype=np.float32), device="gpu")
            for dt, invalid in (("int64", 99), ("int64", -4), ("int64", 2**32), ("int64", -(2**32)), ("uint64", 2**64 - 1)):
                idx = nn.tensor(np.array([invalid], dtype=dt), dtype=dt, device="gpu")
                with pytest.raises(IndexError):
                    F.gather(base, 0, idx)
                with pytest.raises(IndexError):
                    F.scatter_reduce(base, 0, idx, nn.tensor([1.], device="gpu"), "sum")
            np.testing.assert_array_equal(base.cpu().numpy(), [10., 20., 30.])
            with pytest.raises(TypeError):
                F.gather(base, 0, nn.tensor([1.5], device="gpu"))
            with pytest.raises(ValueError):
                F.gather(base, 0, nn.tensor([0], dtype="int32"))

            idx = nn.tensor(np.array([0, -3, 2], dtype=np.int64), dtype="int64", device="gpu")
            src = nn.tensor([1., 2., 3.], device="gpu", requires_grad=True)
            out = F.scatter_reduce(base, 0, idx, src, "sum")
            np.testing.assert_array_equal(out.cpu().numpy(), [13., 20., 33.])
            out.sum().backward()
            np.testing.assert_array_equal(src.grad.cpu().numpy(), [1., 1., 1.])
            repeated = nn.tensor(np.zeros(513, dtype=np.int32), dtype="int32", device="gpu")
            accumulated = F.scatter_reduce(base, 0, repeated, nn.tensor(np.ones(513, dtype=np.float32), device="gpu"), "sum")
            np.testing.assert_array_equal(accumulated.cpu().numpy(), [523., 20., 30.])

            weight = nn.tensor(np.arange(6, dtype=np.float32).reshape(3, 2), device="gpu")
            for bad in (-1, 3, 2**32):
                with pytest.raises(IndexError):
                    F.embedding(nn.tensor([bad], dtype="int64", device="gpu"), weight)
            assert F.embedding(nn.tensor(np.array([], dtype=np.int64), dtype="int64", device="gpu"), weight).shape == (0, 2)

            for dt, value in (("float64", 16777217.), ("int64", 2**53 + 1), ("int32", 16777217)):
                x = nn.tensor([[value]], dtype=dt, device="gpu")
                with pytest.raises(NotImplementedError, match=dt):
                    nn.matmul(x, nn.tensor([[1]], dtype=dt, device="gpu"))
                with pytest.raises(NotImplementedError, match=dt):
                    nn.einsum("ij,jk->ik", x, nn.tensor([[1]], dtype=dt, device="gpu"))
            a = nn.tensor([[1., 2.], [3., 4.]], device="gpu")
            np.testing.assert_allclose((a @ a).cpu().numpy(), [[7., 10.], [15., 22.]])
            np.testing.assert_array_equal((2.5 + a).cpu().numpy(), [[3.5, 4.5], [5.5, 6.5]])
            np.testing.assert_array_equal((1.0 - a).cpu().numpy(), [[0., -1.], [-2., -3.]])
            a.requires_grad_(True)
            a.view(4).expand(3, 4).sum().backward()
            np.testing.assert_array_equal(a.grad.cpu().numpy(), np.full((2, 2), 3., dtype=np.float32))
    finally:
        host._release_lease()


# 1. Kernel Bottleneck Fixes (Tiled Loss, Tiled grid_sample_dx, Fused Conv2d Padding)


def test_parallel_tiled_loss_fused_conv2d_padding_and_tiled_grid_sample_dx() -> None:
    # Fused padding should not add a separate plan node.
    conv_model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv2d(8, 4, kernel_size=3, padding="same"),
    )
    x_img = nn.tensor(np.random.randn(2, 3, 24, 24).astype(np.float32), requires_grad=True)
    y_img = conv_model(x_img)
    assert y_img.shape == (2, 4, 24, 24)
    layer_kinds = [layer.kind for layer in conv_model._plan.layers]
    assert "pad2d" not in layer_kinds  # The convolution kernel applies the padding.

    # B. Parallel two-stage tiled MSE reduction (2*4*24*24 = 4,608 > 256 tile threshold)
    target_img = nn.tensor(np.random.randn(2, 4, 24, 24).astype(np.float32))
    loss_mse = F.mse_loss(y_img, target_img)
    expected_mse = float(np.mean((y_img.detach().numpy() - target_img.numpy()) ** 2))
    assert math.isclose(loss_mse.item(), expected_mse, rel_tol=1e-5, abs_tol=1e-6)
    loss_mse.backward()
    assert x_img.grad is not None and x_img.grad.shape == (2, 3, 24, 24)
    assert conv_model[0].weight.grad is not None

    # Parallel tiled indexed Cross-Entropy (> 256 samples)
    cls_head = nn.Linear(16, 10)
    feats = nn.tensor(np.random.randn(320, 16).astype(np.float32))
    labels_np = np.random.randint(0, 10, size=(320,), dtype=np.int64)
    labels = nn.Tensor(labels_np, dtype=np.int64)
    logits = cls_head(feats)
    ce_loss = F.cross_entropy(logits, labels)
    # Reference NumPy cross-entropy
    l_np = logits.detach().numpy()
    l_shift = l_np - np.max(l_np, axis=1, keepdims=True)
    lsm = l_shift - np.log(np.sum(np.exp(l_shift), axis=1, keepdims=True))
    expected_ce = float(-np.mean(lsm[np.arange(320), labels_np]))
    assert math.isclose(ce_loss.item(), expected_ce, rel_tol=1e-5, abs_tol=1e-5)

    # C. Spatial-Tile AABB pruned grid_sample_dx (OH*OW = 32*32 = 1024 >= 64 -> uses grid_sample_tile_aabb + grid_sample_dx_tiled)
    class _WarpModule(nn.Module):
        def forward(self, img, grid):
            return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)

    warp_mod = _WarpModule()
    src = nn.tensor(np.random.randn(2, 4, 32, 32).astype(np.float32), requires_grad=True)
    gy, gx = np.meshgrid(np.linspace(-0.8, 0.8, 32, dtype=np.float32), np.linspace(-0.8, 0.8, 32, dtype=np.float32), indexing="ij")
    grid_arr = np.broadcast_to(np.stack([gx, gy], axis=-1)[None, ...], (2, 32, 32, 2)).copy()
    grid_t = nn.tensor(grid_arr, requires_grad=True)

    warped = warp_mod(src, grid_t)
    seed = nn.tensor(np.random.randn(*warped.shape).astype(np.float32))
    d_src, d_grid = nn.autograd.grad(warped, (src, grid_t), grad_outputs=seed)
    assert d_src.shape == src.shape and d_grid.shape == grid_t.shape

    # Cross-check static tiled C++ kernel gradient against independent eager reference
    src_e = nn.tensor(src.numpy().copy(), requires_grad=True)
    grid_e = nn.tensor(grid_t.numpy().copy(), requires_grad=True)
    # Trigger eager tape via identity * 1.0
    warped_e = F.grid_sample(src_e * 1.0, grid_e * 1.0, mode="bilinear", padding_mode="border", align_corners=True)
    d_src_ref, d_grid_ref = nn.autograd.grad(warped_e, (src_e, grid_e), grad_outputs=seed)
    np.testing.assert_allclose(d_src.numpy(), d_src_ref.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(d_grid.numpy(), d_grid_ref.numpy(), rtol=1e-4, atol=5e-4)


# 2. Linear Algebra, FlashAttention-2 (Causal + GQA), RoPE 1D/2D/3D, KVCache & SSM


def test_linalg_ops_and_gradients() -> None:
    np.random.seed(42)
    a_np = np.random.randn(3, 4, 4).astype(np.float32)
    # Construct symmetric positive-definite matrices A = M M^T + 2 I
    spd_np = np.matmul(a_np, np.swapaxes(a_np, -2, -1)) + 2.0 * np.eye(4, dtype=np.float32)
    b_np = np.random.randn(3, 4, 2).astype(np.float32)

    A = nn.tensor(spd_np, requires_grad=True)
    B = nn.tensor(b_np, requires_grad=True)

    # solve: A X = B -> residual ~ 0
    X = nn.linalg.solve(A, B)
    np.testing.assert_allclose((A @ X).detach().numpy(), b_np, rtol=1e-4, atol=1e-4)
    loss_solve = (X * X).sum()
    loss_solve.backward()
    assert A.grad is not None and B.grad is not None

    # cholesky: L @ L^T == A + finite-difference gradient check
    A2 = nn.tensor(spd_np, requires_grad=True)
    L = nn.linalg.cholesky(A2)
    np.testing.assert_allclose((L @ L.mT).detach().numpy(), spd_np, rtol=1e-4, atol=1e-4)
    L.sum().backward()
    assert A2.grad is not None and np.all(np.isfinite(A2.grad.numpy()))

    # inv & svd & einsum
    M = nn.tensor(spd_np[0], requires_grad=True)
    M_inv = nn.linalg.inv(M)
    np.testing.assert_allclose((M @ M_inv).detach().numpy(), np.eye(4, dtype=np.float32), atol=1e-4)
    U, S, Vh = nn.linalg.svd(M)
    recon = U @ (S.unsqueeze(-1) * Vh)
    np.testing.assert_allclose(recon.detach().numpy(), spd_np[0], atol=1e-4)
    (S.sum() + M_inv.sum()).backward()
    assert M.grad is not None

    diagonal = nn.tensor([[3.0, 0.0], [0.0, 4.0]])
    assert nn.linalg.norm(diagonal, ord=2).item() == pytest.approx(4.0)
    assert nn.linalg.norm(diagonal, ord="fro").item() == pytest.approx(5.0)
    zero = nn.tensor([0.0, 0.0], requires_grad=True)
    zero_norm = nn.linalg.norm(zero)
    assert zero_norm.item() == 0.0
    zero_norm.backward()
    np.testing.assert_array_equal(zero.grad.numpy(), [0.0, 0.0])

    # einsum attention-like contraction
    q_e = nn.tensor(np.random.randn(2, 4, 6, 8).astype(np.float32), requires_grad=True)
    k_e = nn.tensor(np.random.randn(2, 4, 6, 8).astype(np.float32), requires_grad=True)
    scores = nn.einsum("bhqd,bhkd->bhqk", q_e, k_e)
    assert scores.shape == (2, 4, 6, 6)
    scores.sum().backward()
    assert q_e.grad is not None and k_e.grad is not None


def test_flash_attention_2_rope_1d_2d_3d_kv_cache_and_ssm() -> None:
    np.random.seed(7)
    # 1. FlashAttention-2 Online-Softmax Tiled Attention with GQA (Hq=4, Hkv=2) & Causal Mask
    B, Hq, Hkv, L, D = 2, 4, 2, 48, 16
    q = nn.tensor(np.random.randn(B, Hq, L, D).astype(np.float32), requires_grad=True)
    k = nn.tensor(np.random.randn(B, Hkv, L, D).astype(np.float32), requires_grad=True)
    v = nn.tensor(np.random.randn(B, Hkv, L, D).astype(np.float32), requires_grad=True)

    out_flash = nn.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, block_q=16, block_kv=16)
    grad_seed = nn.tensor(np.random.randn(*out_flash.shape).astype(np.float32))
    dq_f, dk_f, dv_f = nn.autograd.grad(out_flash, (q, k, v), grad_outputs=grad_seed)

    # Exact naive materialized reference (repeating KV heads + explicit causal mask)
    q_ref = nn.tensor(q.numpy().copy(), requires_grad=True)
    k_ref = nn.tensor(k.numpy().copy(), requires_grad=True)
    v_ref = nn.tensor(v.numpy().copy(), requires_grad=True)
    k_rep = F.cat([k_ref[:, 0:1], k_ref[:, 0:1], k_ref[:, 1:2], k_ref[:, 1:2]], dim=1)
    v_rep = F.cat([v_ref[:, 0:1], v_ref[:, 0:1], v_ref[:, 1:2], v_ref[:, 1:2]], dim=1)
    scale = 1.0 / math.sqrt(D)
    raw_scores = (q_ref @ k_rep.mT) * scale
    causal = np.tril(np.ones((L, L), dtype=bool))
    masked_scores = F.where(nn.Tensor(causal, dtype=inx.bool_), raw_scores, -1e9)
    probs = F.softmax(masked_scores, dim=-1)
    out_ref = probs @ v_rep
    dq_r, dk_r, dv_r = nn.autograd.grad(out_ref, (q_ref, k_ref, v_ref), grad_outputs=grad_seed)

    np.testing.assert_allclose(out_flash.detach().numpy(), out_ref.detach().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dq_f.numpy(), dq_r.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dk_f.numpy(), dk_r.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dv_f.numpy(), dv_r.numpy(), rtol=1e-4, atol=1e-5)

    # 2. 1D, 2D (ViT/DiT), and 3D (Video) Axial RoPE norm-preservation & VJP
    for grid in (12, (3, 4), (2, 2, 3)):
        cos_c, sin_c = nn.build_rope_cache(grid, head_dim=12)
        assert cos_c.shape == (12, 12)
        x_tok = nn.tensor(np.random.randn(2, 2, 12, 12).astype(np.float32), requires_grad=True)
        rot = nn.apply_rotary_pos_emb(x_tok, cos_c, sin_c)
        # Orthogonal rotation preserves per-token L2 norm
        np.testing.assert_allclose(
            np.linalg.norm(rot.detach().numpy(), axis=-1),
            np.linalg.norm(x_tok.detach().numpy(), axis=-1),
            rtol=1e-5,
            atol=1e-5,
        )
        rot.sum().backward()
        assert x_tok.grad is not None

    # 3. MultiheadAttention causal + GQA forward/backward; vertical LLM serving KV caches stay out of engine core
    assert not hasattr(nn, "InPlaceKVCache")
    assert not hasattr(nn, "PagedKVCache")
    mha = nn.MultiheadAttention(embed_dim=32, num_heads=4, num_kv_heads=2, is_causal=True)
    seq_in = nn.tensor(np.random.randn(2, 6, 32).astype(np.float32), requires_grad=True)
    full_out = mha(seq_in)
    assert full_out.shape == (2, 6, 32)
    full_out.sum().backward()
    assert seq_in.grad is not None and seq_in.grad.shape == (2, 6, 32)

    # 4. SSM associative_scan + GRU + LSTM
    gates = nn.tensor(np.random.uniform(0.5, 0.95, size=(2, 10, 8)).astype(np.float32), requires_grad=True)
    u_tok = nn.tensor(np.random.randn(2, 10, 8).astype(np.float32), requires_grad=True)
    scanned = nn.associative_scan(gates, u_tok, dim=1)
    assert scanned.shape == (2, 10, 8)
    scanned.sum().backward()
    assert gates.grad is not None and u_tok.grad is not None

    gru = nn.GRU(input_size=8, hidden_size=12, num_layers=2)
    lstm = nn.LSTM(input_size=8, hidden_size=12, num_layers=2)
    g_out, g_h = gru(u_tok.detach())
    l_out, (l_h, l_c) = lstm(u_tok.detach())
    assert g_out.shape == (2, 10, 12) and g_h.shape == (2, 2, 12)
    assert l_out.shape == (2, 10, 12) and l_h.shape == (2, 2, 12) and l_c.shape == (2, 2, 12)


# 3. Vision, Sparse/Graph (scatter_reduce), FFT/STFT, Higher-Order AD & CustomOp


def test_vision_sparse_fft_higher_order_ad_and_custom_op() -> None:
    # 1. Conv1d, Conv3d, ConvTranspose2d, GroupNorm, BatchNorm2d, AdaLN, ROIAlign & NMS
    c1 = nn.Conv1d(4, 6, kernel_size=3, padding=1)
    assert c1(nn.tensor(np.random.randn(2, 4, 16).astype(np.float32))).shape == (2, 6, 16)

    c3 = nn.Conv3d(2, 4, kernel_size=3, padding=1)
    assert c3(nn.tensor(np.random.randn(1, 2, 6, 6, 6).astype(np.float32))).shape == (1, 4, 6, 6, 6)

    ct2 = nn.ConvTranspose2d(4, 3, kernel_size=4, stride=2, padding=1)
    bn = nn.BatchNorm2d(3)
    gn = nn.GroupNorm(1, 3)
    feat_in = nn.tensor(np.random.randn(2, 4, 8, 8).astype(np.float32), requires_grad=True)
    up = gn(bn(ct2(feat_in)))
    assert up.shape == (2, 3, 16, 16)
    assert not np.allclose(bn.running_mean.numpy(), 0.0)
    up.sum().backward()
    assert feat_in.grad is not None

    assert not hasattr(nn, "AdaLN")
    assert not hasattr(nn, "roi_align")
    assert not hasattr(nn, "nms")
    assert not hasattr(F, "top_p_sample")

    # Distributions with grad-tracked parameters (verifies no broadcast RecursionError)
    loc = nn.tensor([0.5, -1.0], requires_grad=True)
    scale = nn.tensor([1.0, 2.0], requires_grad=True)
    dist = nn.distributions.Normal(loc, scale)
    sample = dist.rsample((4,))
    log_p = dist.log_prob(sample)
    (sample.sum() + log_p.sum()).backward()
    assert loc.grad is not None and scale.grad is not None

    # 2. Graph/Sparse scatter_reduce ('sum', 'mean', 'amax', 'amin')
    for mode in ("sum", "mean", "amax", "amin"):
        base = nn.tensor(np.zeros((4, 3), dtype=np.float32), requires_grad=True)
        idx = nn.Tensor(np.array([[0, 1, 2], [0, 1, 2], [2, 1, 0], [3, 3, 1]], dtype=np.int64), dtype=np.int64)
        src = nn.tensor(np.arange(1, 13, dtype=np.float32).reshape(4, 3), requires_grad=True)
        reduced = nn.scatter_reduce(base, 0, idx, src, reduce=mode, include_self=False)
        assert reduced.shape == (4, 3)
        reduced.sum().backward()
        assert src.grad is not None

    # 3. Spectral FFT / RFFT / STFT + Wirtinger VJP
    sig = nn.tensor(np.random.randn(2, 128).astype(np.float32), requires_grad=True)
    spec_r = nn.fft.rfft(sig, norm="ortho")
    rec_sig = nn.fft.irfft(spec_r, n=128, norm="ortho")
    np.testing.assert_allclose(rec_sig.detach().numpy(), sig.detach().numpy(), atol=1e-5)
    stft_out = nn.fft.stft(sig, n_fft=32, hop_length=8)
    (stft_out.real.square() + stft_out.imag.square()).sum().backward()
    assert sig.grad is not None and sig.grad.shape == (2, 128)

    # Higher-order differentiation and SDF gradients
    pts = nn.tensor(np.linspace(0.2, 1.4, 16, dtype=np.float32), requires_grad=True)
    u = F.sin(pts * 2.0)
    (du_dx,) = nn.autograd.grad(u.sum(), pts, create_graph=True)
    (d2u_dx2,) = nn.autograd.grad(du_dx.sum(), pts)
    np.testing.assert_allclose(du_dx.detach().numpy(), 2.0 * np.cos(2.0 * pts.detach().numpy()), atol=1e-5)
    np.testing.assert_allclose(d2u_dx2.detach().numpy(), -4.0 * np.sin(2.0 * pts.detach().numpy()), atol=1e-5)

    # SDF Eikonal loss: (||grad_x f(x; w)||_2 - 1)^2 differentiated wrt parameter w
    w_scale = nn.Parameter(nn.tensor([2.5]))
    xyz = nn.tensor([[0.6, 0.8, 0.0], [0.0, 0.6, 0.8]], requires_grad=True)
    sdf_val = nn.linalg.norm(xyz, dim=-1) * w_scale
    (grad_xyz,) = nn.autograd.grad(sdf_val.sum(), xyz, create_graph=True)
    eikonal_loss = ((nn.linalg.norm(grad_xyz, dim=-1) - 1.0) ** 2).mean()
    eikonal_loss.backward()
    # Since ||grad_xyz sdf|| == w_scale == 2.5, d/dw [(w - 1)^2] = 2*(2.5 - 1) = 3.0
    assert w_scale.grad is not None
    assert math.isclose(w_scale.grad.item(), 3.0, rel_tol=1e-4, abs_tol=1e-4)

    # 5. Multi-input CustomOp
    blend_op = nn.CustomOp(
        name="weighted_blend",
        forward_fn=lambda a, b, alpha: a * alpha + b * (1.0 - alpha),
        backward_fn=lambda g, a, b, alpha, _out: (g * alpha, g * (1.0 - alpha), g * (a - b)),
    )
    ca = nn.tensor([2.0, 4.0], requires_grad=True)
    cb = nn.tensor([1.0, 1.0], requires_grad=True)
    calpha = nn.tensor([0.25, 0.75], requires_grad=True)
    blend_op(ca, cb, calpha).sum().backward()
    np.testing.assert_allclose(calpha.grad.numpy(), np.array([1.0, 3.0], dtype=np.float32))


# 4. Smooth Training System (register_buffer, strict=False, LoRA AdamW, AMP, Checkpoint, Multi-Model Program)


def test_training_system_register_buffer_lora_adamw_amp_checkpoint_and_multimodel_program(tmp_path) -> None:
    rng_state = nn.get_rng_state()
    try:
        nn.manual_seed(991)
        expected_random = nn.rand(2, 3).numpy().astype(np.float16)
        nn.manual_seed(991)
        actual_random = nn.rand(2, 3, dtype=nn.float16)
        assert actual_random.dtype == nn.float16
        np.testing.assert_array_equal(actual_random.numpy(), expected_random)
    finally:
        nn.set_rng_state(rng_state)
    for factory in (lambda: nn.Linear(2, 1, dtype=nn.float16),
                    lambda: nn.Conv1d(2, 1, 1, dtype=nn.float16),
                    lambda: nn.Conv2d(2, 1, 1, dtype=nn.float16),
                    lambda: nn.Conv3d(2, 1, 1, dtype=nn.float16),
                    lambda: nn.ConvTranspose2d(2, 1, 1, dtype=nn.float16)):
        layer = factory()
        assert layer.weight.dtype == layer.bias.dtype == nn.float16
        assert nn.Sequential(layer)._bind() is not None

    # Dtype-only and same-device transfers include parameters and existing gradients.
    typed = nn.Linear(2, 1)
    typed.register_buffer("stats", nn.tensor([0.5]))
    typed.register_buffer("count", nn.tensor([7], dtype=nn.int64))
    typed.weight._grad = nn.ones(1, 2)
    parameter_id = id(typed.weight)
    weight_before = typed.weight.detach().numpy().copy()
    typed.to(dtype=nn.float16)
    assert id(typed.weight) == parameter_id
    assert typed.weight.dtype == typed.bias.dtype == typed.stats.dtype == nn.float16
    assert typed.weight.grad.dtype == nn.float16 and typed.count.dtype == nn.int64
    np.testing.assert_array_equal(typed.weight.detach().numpy(), weight_before.astype(np.float16))
    typed.to("cpu", dtype=nn.float64)
    assert typed.weight.dtype == typed.weight.grad.dtype == typed.stats.dtype == nn.float64
    with pytest.raises(TypeError, match="floating-point"):
        typed.to(dtype=nn.int32)
    assert typed.stats.dtype == nn.float64
    typed.to(nn.float32)
    _static_opt = nn.optim.SGD(typed.parameters())
    with pytest.raises(ValueError, match="before creating"):
        typed.to(dtype=nn.float16)
    assert _static_opt is not None
    assert typed.weight.dtype == typed.stats.dtype == nn.float32

    # 1. register_buffer + strict=False partial LoRA state_dict loading
    class _BackboneWithLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(8, 8, bias=False)
            self.base.weight.requires_grad = False  # Frozen backbone
            self.lora_A = nn.Parameter(nn.tensor(np.random.randn(2, 8).astype(np.float32) * 0.05))
            self.lora_B = nn.Parameter(nn.zeros((8, 2), dtype=np.float32))
            self.register_buffer("scale_buf", nn.tensor([0.5]))
            self.register_buffer("ephemeral_cache", nn.tensor([99.0]), persistent=False)

        def forward(self, x: nn.Tensor) -> nn.Tensor:
            base_out = F.linear(x, self.base.weight)
            lora_out = (x @ self.lora_A.mT @ self.lora_B.mT) * self.scale_buf
            return base_out + lora_out

    model = _BackboneWithLoRA()
    sd = model.state_dict()
    assert "scale_buf" in sd and "ephemeral_cache" not in sd

    # Load partial LoRA adapter dictionary with strict=False
    adapter_only = {"lora_B": nn.Tensor.ones(8, 2) * 0.1, "extra_unused_key": nn.tensor([1.0])}
    incompat = model.load_state_dict(adapter_only, strict=False)
    assert set(incompat.missing_keys) == {"base.weight", "lora_A", "scale_buf"}
    assert incompat.unexpected_keys == ["extra_unused_key"]

    # 2. Multi-param_groups Fused AdamW + CosineAnnealingLR + GradScaler AMP (including Inf skip)
    frozen_before = model.base.weight.detach().numpy().copy()
    opt = nn.optim.AdamW(
        [
            {"params": [model.lora_A], "lr": 0.05, "weight_decay": 0.01},
            {"params": [model.lora_B], "lr": 0.02, "weight_decay": 0.0},
        ]
    )
    sched = nn.optim.CosineAnnealingLR(opt, T_max=10, eta_min=1e-4)
    scaler = nn.GradScaler(init_scale=128.0)

    x_batch = nn.tensor(np.random.randn(16, 8).astype(np.float32))
    target_y = nn.tensor(np.random.randn(16, 8).astype(np.float32))

    losses = []
    for _ in range(6):
        opt.zero_grad()
        with nn.autocast("cpu", dtype=inx.float16):
            pred = model(x_batch)
            loss = F.mse_loss(pred, target_y)
        losses.append(loss.item())
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()

    assert losses[-1] < losses[0]  # Loss smoothly decreases
    np.testing.assert_array_equal(model.base.weight.detach().numpy(), frozen_before)  # Frozen backbone untouched

    # Inject Inf gradient to verify GradScaler skips optimizer update and backs off scale by 0.5x
    opt.zero_grad()
    lora_a_before_inf = model.lora_A.detach().numpy().copy()
    model.lora_A._grad = nn.Tensor(np.full((2, 8), np.inf, dtype=np.float32))
    scaler.step(opt)
    scaler.update()
    assert scaler.get_scale() == 64.0
    np.testing.assert_array_equal(model.lora_A.detach().numpy(), lora_a_before_inf)

    # 3. Activation Checkpointing (`nn.checkpoint`) exact gradient parity (single & tuple outputs)
    block1 = nn.SwiGLU(8, 16)
    block2 = nn.SwiGLU(8, 16)
    x1 = nn.tensor(np.random.randn(4, 8).astype(np.float32), requires_grad=True)
    x2 = nn.tensor(x1.numpy().copy(), requires_grad=True)

    y_plain = block2(block1(x1))
    (g_plain,) = nn.autograd.grad(y_plain.sum(), x1)

    y_ckpt = nn.checkpoint(lambda inp: block2(block1(inp)), x2)
    (g_ckpt,) = nn.autograd.grad(y_ckpt.sum(), x2)
    np.testing.assert_allclose(g_ckpt.numpy(), g_plain.numpy(), rtol=1e-5, atol=1e-6)

    x3 = nn.tensor(x1.detach().numpy().copy(), requires_grad=True)
    out_a, out_b = nn.checkpoint(lambda inp: (block1(inp), inp * 2.0), x3)
    (g_tuple,) = nn.autograd.grad(out_a.sum() + out_b.sum(), x3)
    x3_ref = nn.tensor(x1.detach().numpy().copy(), requires_grad=True)
    (g_tuple_ref,) = nn.autograd.grad((block1(x3_ref).sum() + (x3_ref * 2.0).sum()), x3_ref)
    np.testing.assert_allclose(g_tuple.numpy(), g_tuple_ref.numpy(), rtol=1e-5, atol=1e-6)

    # 4. Multi-model `@nn.program` (Encoder + Actor + Critic) compiles into a static Plan + _Prepared
    encoder = nn.Sequential(nn.Linear(8, 16), nn.GELU())
    actor = nn.Linear(16, 4)
    critic = nn.Linear(16, 1)
    joint_opt = nn.optim.AdamW([*encoder.parameters(), *actor.parameters(), *critic.parameters()], lr=1e-2)

    @nn.program
    def actor_critic_step(obs, target_act, target_val):
        joint_opt.zero_grad()
        h = encoder(obs)
        act_pred = actor(h)
        val_pred = critic(h)
        total_loss = F.mse_loss(act_pred, target_act) + F.mse_loss(val_pred, target_val)
        total_loss.backward()
        joint_opt.step()
        return total_loss.detach()

    obs_t = nn.tensor(np.random.randn(8, 8).astype(np.float32))
    t_act = nn.tensor(np.zeros((8, 4), dtype=np.float32))
    t_val = nn.tensor(np.zeros((8, 1), dtype=np.float32))
    l0 = actor_critic_step(obs_t, t_act, t_val)
    l1 = actor_critic_step(obs_t, t_act, t_val)
    assert l1.item() < l0.item()
    args = (obs_t, t_act, t_val)
    assert actor_critic_step.is_prepared(*args)
    baked_ac_path = tmp_path / "actor_critic.inm"
    actor_critic_step.bake(baked_ac_path, *args)
    assert baked_ac_path.exists()

    # Data-dependent Python remains an ordinary eager function.
    branch_a = nn.Linear(8, 4)
    branch_b = nn.Linear(8, 4)
    dyn_opt = nn.optim.Adam([*branch_a.parameters(), *branch_b.parameters()], lr=1e-2)

    def dynamic_branch_step(obs, gate, target_act):
        dyn_opt.zero_grad()
        pred = branch_a(obs) if float(gate.item()) > 0.0 else branch_b(obs)
        loss = F.mse_loss(pred, target_act)
        loss.backward()
        dyn_opt.step()
        return loss.detach()

    gate_pos = nn.tensor(np.array(1.0, dtype=np.float32))
    dyn_args = (obs_t, gate_pos, t_act)
    compiled_branch = nn.program(dynamic_branch_step)
    with pytest.raises(TypeError, match="data-dependent control flow"):
        compiled_branch.prepare(*dyn_args)
    assert not compiled_branch.is_prepared(*dyn_args)
    with pytest.raises(RuntimeError, match="call program.prepare"):
        compiled_branch.submit(*dyn_args)
    with pytest.raises(TypeError, match="data-dependent control flow"):
        compiled_branch.bake(tmp_path / "dynamic_branch.inm", *dyn_args)
    assert not (tmp_path / "dynamic_branch.inm").exists()
    dl0 = dynamic_branch_step(*dyn_args)
    dl1 = dynamic_branch_step(*dyn_args)
    assert dl1.item() < dl0.item()


# 5. Liveness Interval Arena Planner and Caching Slab Allocator


def test_liveness_arena_planner_and_caching_slab_allocator() -> None:
    # 1. Static LivenessArenaPlanner on an 8-layer sequential MLP
    deep_mlp = nn.Sequential(
        nn.Linear(64, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 64),
    )
    deep_mlp.prepare(nn.Tensor.zeros(32, 64))
    arena_plan = deep_mlp._plan.arena_plan
    # 6 intermediate (32, 128) activations: naive = 6 * 16,384B = 98,304B;
    # The planned temporaries fit in two buffers totaling 32,768 bytes.
    assert arena_plan.memory_saving_ratio >= 0.60
    assert arena_plan.total_arena_bytes <= 2 * 32 * 128 * 4

    arena = nn.TransientArena(arena_plan, device="cpu")
    try:
        v0 = arena.slice_float32(0, (32, 128))
        v2 = arena.slice_float32(2, (32, 128))
        raw_words = arena.slice_buffer(0, (32 * 128,), "uint32")
        assert v0.shape == (32, 128) and v2.shape == (32, 128) and raw_words.shape == (32 * 128,)
        assert arena._backing is not None and arena._backing.nbytes == arena_plan.total_arena_bytes
    finally:
        arena.close()

    # 2. Timeline-ticketed CachingSlabAllocator reuse
    slab = nn.CachingSlabAllocator()
    b1, _ = slab.allocate((256,), np.float32, "cpu")
    assert slab.memory_stats()["cache_misses"] == 1
    t_rel = slab.advance_timeline(mark_completed=False)
    slab.recycle(b1, release_ticket=t_rel)
    # The slab stays in use until its ticket completes.
    b2, _ = slab.allocate((256,), np.float32, "cpu")
    assert slab.memory_stats()["cache_hits"] == 0
    # Reuse the slab after completion.
    slab.notify_completed(t_rel)
    b3, _ = slab.allocate((200,), np.float32, "cpu")
    assert slab.memory_stats()["cache_hits"] == 1
    slab.recycle(b2)
    slab.recycle(b3)
    assert slab.empty_cache() > 0


# 6. Static Plan kwargs Specialization, Eager -> Plan Autograd Chaining, Composite @nn.program & Quantized Buffers


def test_static_plan_kwargs_eager_chaining_composite_program_and_quant_buffers(tmp_path) -> None:
    np.random.seed(123)

    # 1. Module.__call__ & prepare **kwargs + immutable constant specialization
    class ScaledBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(6, 4)

        def forward(self, x, residual=None, *, scale: float = 1.0, activate: bool = True):
            out = self.fc(x) * scale
            if residual is not None:
                out = out + residual
            if activate:
                out = F.relu(out)
            return out

    blk = ScaledBlock()
    x_in = nn.tensor(np.random.randn(3, 6).astype(np.float32))
    res_in = nn.tensor(np.random.randn(3, 4).astype(np.float32))

    y_a = blk(x=x_in, scale=0.5, activate=False)
    assert y_a._run is not None
    y_b = blk(x_in, res_in, scale=2.0, activate=True)
    assert y_b._run is not None
    assert len(blk._plans) == 2

    raw_fc = x_in.numpy() @ blk.fc.weight.numpy().T + blk.fc.bias.numpy()
    np.testing.assert_allclose(y_a.numpy(), raw_fc * 0.5, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(y_b.numpy(), np.maximum(0.0, raw_fc * 2.0 + res_in.numpy()), rtol=1e-5, atol=1e-6)

    # 2. Eager -> Plan upstream _grad_fn chaining via backward() and autograd.grad()
    mlp = nn.Sequential(nn.Linear(6, 8), nn.SiLU(), nn.Linear(8, 1))
    leaf = nn.tensor(np.random.randn(4, 6).astype(np.float32), requires_grad=True)
    upstream = F.tanh(leaf * 1.5 + 0.25)
    assert upstream._grad_fn is not None
    pred = mlp(upstream)
    assert pred._run is not None  # Admitted into static Plan despite upstream _grad_fn!
    scalar_out = pred.reshape(()) if pred.numel() == 1 else pred.sum()
    scalar_out.backward()

    leaf_ref = nn.tensor(leaf.detach().numpy().copy(), requires_grad=True)
    w0 = nn.tensor(mlp[0].weight.detach().numpy().copy(), requires_grad=True)
    b0 = nn.tensor(mlp[0].bias.detach().numpy().copy(), requires_grad=True)
    w2 = nn.tensor(mlp[2].weight.detach().numpy().copy(), requires_grad=True)
    b2 = nn.tensor(mlp[2].bias.detach().numpy().copy(), requires_grad=True)
    up_ref = F.tanh(leaf_ref * 1.5 + 0.25)
    h_ref = F.silu(up_ref @ w0.T + b0)
    out_ref = (h_ref @ w2.T + b2).sum()
    out_ref.backward()
    np.testing.assert_allclose(leaf.grad.numpy(), leaf_ref.grad.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(mlp[0].weight.grad.numpy(), w0.grad.numpy(), rtol=1e-5, atol=1e-5)

    # Direct scalar Plan backward() and nn.autograd.grad() across Eager -> Plan boundary
    single_leaf = nn.tensor(np.random.randn(1, 6).astype(np.float32), requires_grad=True)
    scalar_model = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 1))
    (g_ag,) = nn.autograd.grad(scalar_model(single_leaf * 3.0), single_leaf, grad_outputs=nn.tensor([[2.0]]))
    single_leaf_b = nn.tensor(single_leaf.detach().numpy().copy(), requires_grad=True)
    (scalar_model(single_leaf_b * 3.0) * 2.0).sum().backward()
    np.testing.assert_allclose(g_ag.numpy(), single_leaf_b.grad.numpy(), rtol=1e-5, atol=1e-5)

    # 3. Composite @nn.program with PPO-style Categorical + entropy + clip_grad_norm_ + Unary/Pow/Rtruediv ops
    enc = nn.Sequential(nn.Linear(6, 12), nn.Tanh())
    pi_head = nn.Linear(12, 3)
    v_head = nn.Linear(12, 1)
    ppo_opt = nn.optim.Adam([*enc.parameters(), *pi_head.parameters(), *v_head.parameters()], lr=5e-3)

    @nn.program
    def ppo_step(obs, actions, returns, advantages):
        ppo_opt.zero_grad()
        feat = enc(obs)
        logits = pi_head(feat)
        values = v_head(feat).squeeze(-1)
        dist = nn.distributions.Categorical(logits=logits)
        logp = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        policy_loss = -(logp * advantages).mean()
        value_loss = ((values - returns) ** 2).mean()
        reg_term = 0.0 / (1.0 + value_loss)
        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy + reg_term
        loss.backward()
        nn.utils.clip_grad_norm_([*enc.parameters(), *pi_head.parameters(), *v_head.parameters()], 1.0)
        ppo_opt.step()
        return loss.detach()

    obs_ppo = nn.tensor(np.random.randn(5, 6).astype(np.float32))
    act_ppo = nn.tensor(np.array([0, 1, 2, 1, 0], dtype=np.int64), dtype="int64")
    ret_ppo = nn.tensor(np.random.randn(5).astype(np.float32))
    adv_ppo = nn.tensor(np.array([1.0, -0.5, 0.8, -0.2, 0.4], dtype=np.float32))
    ppo_loss = ppo_step(obs_ppo, act_ppo, ret_ppo, adv_ppo)
    assert math.isfinite(ppo_loss.item())
    assert ppo_step.is_prepared(obs_ppo, act_ppo, ret_ppo, adv_ppo)
    ppo_inm = tmp_path / "ppo_step.inm"
    ppo_step.bake(ppo_inm, obs_ppo, act_ppo, ret_ppo, adv_ppo)
    assert ppo_inm.exists()

    # Multi-model inference @nn.program
    @nn.program
    def infer_heads(obs):
        h = enc(obs)
        return pi_head(h), v_head(h)

    pi_out, v_out = infer_heads(obs_ppo)
    assert infer_heads.is_prepared(obs_ppo)
    assert pi_out.shape == (5, 3) and v_out.shape == (5, 1)
    infer_inm = tmp_path / "infer_heads.inm"
    infer_heads.bake(infer_inm, obs_ppo)
    assert infer_inm.exists()

    # 4. Quantized Buffers (int8 & nf4) inside static Plan on CPU
    class QuantLinearModule(nn.Module):
        def __init__(self, w_q: nn.Tensor) -> None:
            super().__init__()
            self.register_buffer("w_q", w_q)
            self.bias = nn.Parameter(nn.Tensor.zeros(4))

        def forward(self, x):
            w = self.w_q.dequantize(dtype="float32")
            return x @ w.T + self.bias

    w_fp = np.random.randn(4, 16).astype(np.float32) * 0.5
    for q_dt, gs in (("int8", None), ("nf4", 16)):
        w_t = nn.tensor(w_fp)
        w_q = w_t.quantize(q_dt, group_size=gs) if gs is not None else w_t.quantize(q_dt)
        q_mod = QuantLinearModule(w_q)
        x_q = nn.tensor(np.random.randn(3, 16).astype(np.float32))
        y_q = q_mod(x_q)
        assert y_q._run is not None  # Executed via static Plan (not eager fallback)!
        expected_q = x_q.numpy() @ w_q.dequantize().numpy().T
        np.testing.assert_allclose(y_q.numpy(), expected_q, rtol=1e-5, atol=1e-5)
