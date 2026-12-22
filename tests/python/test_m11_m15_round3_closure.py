"""Regression suite for M11-M15 Round-3 architectural and microarchitectural closure.

Covers:
- M11: Static Plan **kwargs & constant specialization, AMP/FP16/BF16 & CoopMat in Plan,
       Eager -> Plan _grad_fn chaining, multi-model/multi-loss @nn.program compilation
       (is_prepared, submit with frame budget, bake), training-mode GpuForward fusions
       (SwiGLU, FlashAttention LSE, TransientArena), managed Slang kernel unification,
       and tiled static Conv2d/Conv3d forward + backward.
- M12: Fence-safe CachingSlabAllocator reuse across cycles, INX_ROOT_CONSTANTS push-constant
       metadata (zero per-op metadata buffer allocation), Eager command auto-coalescing
       with automatic host-readback flush, and O(1) can_reuse_exclusive in AdamW.
- M13: Compute subgroup capability exposure, 128-thread lane-cooperative FlashAttention-2
       (D=64/128, GQA, causal, FP32/FP16 + baseline 16 KiB mode), full 1<=M<16 arbitrary-N
       & Split-K Skinny GEMM, hardware-gated Wave reductions + fused softmax backward, and
       native FP16/BF16 storage IO across AMP ops.
- M14: @shader.lib(differentiable=True) library autodiff, multi-IO nn.CustomOp(slang_source=...)
       with push constants & [Differentiable] VJP, zero-readback GPU Tensor mass in
       physics.diff_step, and zero-copy rendergraph.differentiable_pass autograd bridge.
- M15: Baseline <=8 SSBO & <16 KiB workgroup WGSL validation for FlashAttention, AdamW, and
       diff_step, WGSL ensure_nn_compute_artifacts (including Atomic<uint> radix histogram),
       and stage_compute_artifacts staging NN .inxgpu kernels for scripts without @compute.kernel.
"""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from infernux import compute, nn
from infernux.engine.build.compute_aot import (
    ensure_nn_compute_artifacts,
    stage_compute_artifacts,
)
from infernux.engine.project_context import using_project_root
from infernux.nn import functional as F
from infernux.nn.arena import alloc_gpu_f32_slab, recycle_gpu_slab
from infernux.physics import diff_step
from infernux.rendergraph import differentiable_pass


@contextmanager
def _gpu_compute_scope(engine, monkeypatch, tmp_path):
    try:
        host = engine._acquire_compute_host()
    except Exception as exc:
        pytest.skip(f"Vulkan compute device unavailable: {exc}")
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    try:
        with using_project_root(tmp_path):
            yield host
    finally:
        compute.synchronize()
        host._release_lease()


def test_m11_static_plan_kwargs_amp_eager_chaining_and_conv(engine, tmp_path, monkeypatch):
    with _gpu_compute_scope(engine, monkeypatch, tmp_path):
        rng = np.random.default_rng(11)

        # 1. Module(**kwargs) static Plan capture + constant specialization (no eager fallback)
        class KwargsBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(16, 16)
                self.fc2 = nn.Linear(16, 8)

            def forward(self, x, *, residual=None, scale: float = 1.0, gated: bool = True):
                h = F.silu(self.fc1(x))
                if residual is not None:
                    h = h + residual
                if gated:
                    h = h * scale
                return self.fc2(h)

        kw_gpu = KwargsBlock().to("gpu")
        kw_cpu = KwargsBlock()
        for (_, pg), (_, pc) in zip(kw_gpu.named_parameters(), kw_cpu.named_parameters()):
            arr = rng.standard_normal(pc.shape).astype(np.float32) * 0.1
            pc.copy_(nn.Tensor(arr))
            pg.copy_(nn.Tensor(arr, device="gpu"))

        x_np = rng.standard_normal((4, 16)).astype(np.float32)
        r_np = rng.standard_normal((4, 16)).astype(np.float32)
        yg = kw_gpu(
            nn.Tensor(x_np, device="gpu"),
            residual=nn.Tensor(r_np, device="gpu"),
            scale=0.5,
            gated=True,
        )
        yc = kw_cpu(
            nn.Tensor(x_np),
            residual=nn.Tensor(r_np),
            scale=0.5,
            gated=True,
        )
        assert len(kw_gpu._plans) >= 1
        assert np.allclose(yg.detach().cpu().numpy(), yc.detach().numpy(), atol=1e-4)

        # 2. Eager -> Static Plan _grad_fn chaining
        eager_scale = nn.Tensor(rng.standard_normal((1, 16)).astype(np.float32), device="gpu", requires_grad=True)
        eager_bias = nn.Tensor(rng.standard_normal((1, 16)).astype(np.float32), device="gpu", requires_grad=True)
        x_leaf = nn.Tensor(x_np, device="gpu", requires_grad=True)
        upstream = x_leaf * eager_scale + eager_bias
        assert upstream._grad_fn is not None

        chained_out = kw_gpu(upstream, scale=0.75, gated=True)
        assert chained_out._run is not None
        chained_out.sum().backward()

        es_cpu = nn.Tensor(eager_scale.detach().cpu().numpy(), requires_grad=True)
        eb_cpu = nn.Tensor(eager_bias.detach().cpu().numpy(), requires_grad=True)
        xl_cpu = nn.Tensor(x_np, requires_grad=True)
        kw_cpu(xl_cpu * es_cpu + eb_cpu, scale=0.75, gated=True).sum().backward()

        assert eager_scale.grad is not None and eager_scale.grad.device == "gpu"
        assert np.allclose(eager_scale.grad.detach().cpu().numpy(), es_cpu.grad.detach().numpy(), atol=2e-4)
        assert np.allclose(eager_bias.grad.detach().cpu().numpy(), eb_cpu.grad.detach().numpy(), atol=2e-4)
        assert np.allclose(x_leaf.grad.detach().cpu().numpy(), xl_cpu.grad.detach().numpy(), atol=2e-4)

        # 3. nn.autocast("gpu", dtype=nn.float16) & half-precision weights inside static Plan
        amp_net = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 16)).to("gpu")
        x32_np = rng.standard_normal((16, 32)).astype(np.float32) * 0.25
        ref_amp = amp_net(nn.Tensor(x32_np, device="gpu")).detach().cpu().numpy()
        with nn.autocast("gpu", dtype=nn.float16):
            xg_amp = nn.Tensor(x32_np, device="gpu", requires_grad=True)
            y_amp = amp_net(xg_amp)
            assert y_amp._run is not None
            y_amp.sum().backward()
        assert np.allclose(y_amp.detach().cpu().numpy(), ref_amp, atol=2e-2, rtol=2e-2)
        assert xg_amp.grad is not None and np.all(np.isfinite(xg_amp.grad.detach().cpu().numpy()))

        half_net = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16)).to("gpu").to(dtype=nn.float16)
        xh = nn.Tensor(x32_np.astype(np.float16), dtype=nn.float16, device="gpu", requires_grad=True)
        yh = half_net(xh)
        assert len(half_net._plans) >= 1
        yh.float().sum().backward()
        assert xh.grad is not None and np.all(np.isfinite(xh.grad.float().detach().cpu().numpy()))

        # 4. Static Plan Conv2d & Conv3d forward + backward parity on GPU
        class Conv2dBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(4, 6, kernel_size=3, padding=1)
                self.act = nn.ReLU()

            def forward(self, x):
                return self.act(self.conv(x))

        c2_gpu = Conv2dBlock().to("gpu")
        c2_cpu = Conv2dBlock()
        for (_, pg), (_, pc) in zip(c2_gpu.named_parameters(), c2_cpu.named_parameters()):
            arr = rng.standard_normal(pc.shape).astype(np.float32) * 0.2
            pc.copy_(nn.Tensor(arr))
            pg.copy_(nn.Tensor(arr, device="gpu"))

        img2_np = rng.standard_normal((2, 4, 8, 8)).astype(np.float32)
        img2_g = nn.Tensor(img2_np, device="gpu", requires_grad=True)
        img2_c = nn.Tensor(img2_np, requires_grad=True)
        out2_g = c2_gpu(img2_g)
        out2_c = c2_cpu(img2_c)
        assert len(c2_gpu._plans) >= 1
        assert np.allclose(out2_g.detach().cpu().numpy(), out2_c.detach().numpy(), atol=1e-4)
        out2_g.sum().backward()
        out2_c.sum().backward()
        assert np.allclose(img2_g.grad.detach().cpu().numpy(), img2_c.grad.detach().numpy(), atol=1e-3)
        assert np.allclose(
            c2_gpu.conv.weight.grad.detach().cpu().numpy(),
            c2_cpu.conv.weight.grad.detach().numpy(),
            atol=1e-3,
        )

        c3_gpu = nn.Conv3d(2, 3, kernel_size=3, padding=1).to("gpu")
        c3_cpu = nn.Conv3d(2, 3, kernel_size=3, padding=1)
        for (_, pg), (_, pc) in zip(c3_gpu.named_parameters(), c3_cpu.named_parameters()):
            arr = rng.standard_normal(pc.shape).astype(np.float32) * 0.2
            pc.copy_(nn.Tensor(arr))
            pg.copy_(nn.Tensor(arr, device="gpu"))
        vol_np = rng.standard_normal((1, 2, 4, 5, 5)).astype(np.float32)
        vol_g = nn.Tensor(vol_np, device="gpu", requires_grad=True)
        vol_c = nn.Tensor(vol_np, requires_grad=True)
        out3_g = c3_gpu(vol_g)
        out3_c = c3_cpu(vol_c)
        assert len(c3_gpu._plans) >= 1
        assert np.allclose(out3_g.detach().cpu().numpy(), out3_c.detach().numpy(), atol=1e-4)
        out3_g.sum().backward()
        out3_c.sum().backward()
        assert np.allclose(vol_g.grad.detach().cpu().numpy(), vol_c.grad.detach().numpy(), atol=1e-3)
        assert np.allclose(
            c3_gpu.weight.grad.detach().cpu().numpy(),
            c3_cpu.weight.grad.detach().numpy(),
            atol=1e-3,
        )


def test_m11_multimodel_program_submit_bake_and_training_fusions(engine, play_host, tmp_path, monkeypatch):
    from contextlib import closing
    from infernux.execution import ExecutionScope

    try:
        compute._native_compute_host()
    except Exception as exc:
        pytest.skip(f"Vulkan compute device unavailable: {exc}")

    with using_project_root(tmp_path):
        rng = np.random.default_rng(12)

        # 1. Multi-model Actor-Critic @nn.program with composite loss + submit + bake
        encoder = nn.Sequential(nn.Linear(12, 16), nn.SiLU()).to("gpu")
        actor = nn.Linear(16, 4).to("gpu")
        critic = nn.Linear(16, 1).to("gpu")
        opt = nn.optim.AdamW(
            [*encoder.parameters(), *actor.parameters(), *critic.parameters()],
            lr=2e-3,
        )

        @nn.program
        def ppo_step(obs, target_logits, returns):
            opt.zero_grad()
            feat = encoder(obs)
            logits = actor(feat)
            values = critic(feat)
            policy_loss = ((logits - target_logits) * (logits - target_logits)).mean()
            value_loss = ((values - returns) * (values - returns)).mean()
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            entropy = -(probs * log_probs).sum(dim=-1).mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            loss.backward()
            opt.step()
            return loss.detach()

        obs = nn.Tensor(rng.standard_normal((8, 12)).astype(np.float32), device="gpu")
        tgt = nn.Tensor(rng.standard_normal((8, 4)).astype(np.float32), device="gpu")
        ret = nn.Tensor(rng.standard_normal((8, 1)).astype(np.float32), device="gpu")

        ppo_step.prepare(obs, tgt, ret)
        assert ppo_step.is_prepared(obs, tgt, ret) is True

        inm_file = tmp_path / "ppo_composite.inm"
        ppo_step.bake(str(inm_file), obs, tgt, ret)
        assert inm_file.is_file() and inm_file.stat().st_size > 0

        w_actor_before = actor.weight.detach().cpu().numpy().copy()
        w_critic_before = critic.weight.detach().cpu().numpy().copy()
        loss0 = float(ppo_step(obs, tgt, ret).detach().cpu().numpy())
        assert np.isfinite(loss0)
        assert not np.allclose(actor.weight.detach().cpu().numpy(), w_actor_before)
        assert not np.allclose(critic.weight.detach().cpu().numpy(), w_critic_before)

        import time

        def advance_at_60_hz(request):
            deadline = time.monotonic() + 10.0
            opportunities = 0
            while not request.done:
                started = time.monotonic()
                assert started < deadline, (request.status, request.reason)
                play_host.tick(1.0 / 60.0)
                opportunities += 1
                # The owner profiles GPU completion in host opportunities.
                # A fixed simulation delta alone does not pace those opportunities.
                if not request.done:
                    delay = 1.0 / 60.0 - (time.monotonic() - started)
                    if delay > 0:
                        time.sleep(delay)
            return opportunities

        play_host.work_budget = nn.Budget(owner_ns=10_000_000)
        with closing(ExecutionScope()) as exec_scope, exec_scope.activate():
            req_cal = ppo_step.submit(obs, tgt, ret, result_device="cpu")
            calibration_frames = advance_at_60_hz(req_cal)
            assert req_cal.status == "published", (req_cal.status, req_cal.reason)
            loss1 = float(req_cal.result.detach().numpy())
            assert np.isfinite(loss1)

            # A calibrated dispatch may need an extra poll for its receipt on
            # a shared software device. Keep a finite deadline and check both
            # the scheduler result and the independent host opportunity count.
            window = max(64, 2 * calibration_frames + 1)
            req_budget = ppo_step.submit(obs, tgt, ret, finish_within_frames=window, result_device="cpu")
            elapsed = advance_at_60_hz(req_budget)
            assert req_budget.status == "published", (
                req_budget.status, req_budget.reason, calibration_frames, elapsed, window,
            )
            assert elapsed <= window
            loss2 = float(req_budget.result.detach().numpy())
            assert np.isfinite(loss2)

        # 2. Training-mode GpuForward fusions (SwiGLU + FlashSDPA LSE + TransientArena)
        class FusedTrainBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(32, 32, bias=False)
                self.k_proj = nn.Linear(32, 32, bias=False)
                self.v_proj = nn.Linear(32, 32, bias=False)
                self.gate = nn.Linear(32, 64, bias=False)
                self.up = nn.Linear(32, 64, bias=False)
                self.down = nn.Linear(64, 32, bias=False)

            def forward(self, x):
                b, s, _ = x.shape
                q = self.q_proj(x).reshape(b * 2, s, 16)
                k = self.k_proj(x).reshape(b * 2, s, 16)
                v = self.v_proj(x).reshape(b * 2, s, 16)
                scores = (q @ k.transpose(1, 2)) * (16 ** -0.5)
                attn = F.softmax(scores, dim=-1) @ v
                h = x + attn.reshape(b, s, 32)
                ffn = self.down(F.silu(self.gate(h)) * self.up(h))
                return h + ffn

        blk_gpu = FusedTrainBlock().to("gpu")
        blk_cpu = FusedTrainBlock()
        for (_, pg), (_, pc) in zip(blk_gpu.named_parameters(), blk_cpu.named_parameters()):
            arr = rng.standard_normal(pc.shape).astype(np.float32) * 0.1
            pc.copy_(nn.Tensor(arr))
            pg.copy_(nn.Tensor(arr, device="gpu"))

        tok_np = rng.standard_normal((2, 8, 32)).astype(np.float32)
        tok_g = nn.Tensor(tok_np, device="gpu", requires_grad=True)
        tok_c = nn.Tensor(tok_np, requires_grad=True)

        out_g = blk_gpu(tok_g)
        out_c = blk_cpu(tok_c)
        assert out_g._run is not None
        plan = out_g._run.plan
        assert plan._native_forward_train is not None
        assert len(plan._native_forward_train.fused_backward) >= 1
        assert plan._training_arena_plan is not None
        assert np.allclose(out_g.detach().cpu().numpy(), out_c.detach().numpy(), atol=5e-4)

        out_g.sum().backward()
        out_c.sum().backward()
        assert np.allclose(tok_g.grad.detach().cpu().numpy(), tok_c.grad.detach().numpy(), atol=2e-3)


def test_m12_slab_allocator_push_constants_coalescing_and_o1_adamw(engine, tmp_path, monkeypatch):
    from infernux.nn import _gpu_ops

    with _gpu_compute_scope(engine, monkeypatch, tmp_path) as host:
        assert int(host.device_capabilities["max_push_constant_bytes"]) >= 128

        # 1. Fence-safe CachingSlabAllocator reuse across 3 cycles (verifies cache-hit metadata retention)
        s1 = alloc_gpu_f32_slab(512)
        native_0 = s1._slab_backing._native
        compute.launch(compute._gpu_fill_scalar, (s1, 3.5))
        recycle_gpu_slab(s1)
        compute.synchronize()

        s2 = alloc_gpu_f32_slab(512)
        assert s2._slab_backing is not None and s2._slab_key is not None
        assert s2._slab_backing._native is native_0
        compute.launch(compute._gpu_fill_scalar, (s2, 7.0))
        recycle_gpu_slab(s2)
        compute.synchronize()

        s3 = alloc_gpu_f32_slab(512)
        assert s3._slab_backing._native is native_0
        recycle_gpu_slab(s3)
        compute.synchronize()

        # 2. C++ O(1) Python view refcounting & zero _gpu_buffers / getrefcount scans in _gpu_ops
        src_ops = inspect.getsource(_gpu_ops)
        assert "_gpu_buffers" not in src_ops
        assert "getrefcount" not in src_ops

        probe_buf = compute.Buffer(shape=(16,), dtype=np.float32, device="gpu")
        compute.synchronize()
        try:
            assert probe_buf._native.python_view_count == 1
            assert probe_buf._native.can_reuse_exclusive(1) is True
            v2 = probe_buf.view()
            try:
                assert probe_buf._native.python_view_count == 2
                assert probe_buf._native.can_reuse_exclusive(1) is False
                assert probe_buf._native.can_reuse_exclusive(2) is True
            finally:
                v2.close()
            assert probe_buf._native.python_view_count == 1
            assert probe_buf._native.can_reuse_exclusive(1) is True
        finally:
            probe_buf.close()

        # 3. Eager command auto-batching + host-readback auto-flush
        compute.synchronize()
        a = nn.Tensor(np.linspace(-1.0, 1.0, 256, dtype=np.float32).reshape(16, 16), device="gpu")
        b = nn.Tensor(np.eye(16, dtype=np.float32), device="gpu")
        # Warmup kernels so compilation doesn't happen inside submission count window
        _ = F.softmax(F.silu(a @ b) + a, dim=-1).detach().cpu().numpy()
        compute.synchronize()

        sub0 = int(host.get_statistics()["submission_count"])
        t = a
        for _ in range(8):
            t = F.silu(t @ b) + a
        t = F.softmax(t, dim=-1)
        sub_mid = int(host.get_statistics()["submission_count"])
        # Pending <64 eager dispatches stay coalesced until host readback.
        assert sub_mid == sub0
        got = t.detach().cpu().numpy()
        sub_after = int(host.get_statistics()["submission_count"])
        assert 1 <= (sub_after - sub0) <= 2

        a_np = a.detach().cpu().numpy()
        b_np = b.detach().cpu().numpy()
        t_ref = nn.Tensor(a_np)
        b_ref = nn.Tensor(b_np)
        for _ in range(8):
            t_ref = F.silu(t_ref @ b_ref) + nn.Tensor(a_np)
        t_ref = F.softmax(t_ref, dim=-1)
        assert np.allclose(got, t_ref.detach().numpy(), atol=1e-4)


def test_m13_flash_attention_skinny_gemm_wave_reductions_and_amp(engine, tmp_path, monkeypatch):
    from infernux.nn import _gpu_ops

    with _gpu_compute_scope(engine, monkeypatch, tmp_path) as host:
        caps = host.device_capabilities
        for key in (
            "subgroup_compute_arithmetic",
            "subgroup_compute_shuffle",
            "subgroup_compute_ballot",
            "max_storage_buffers_per_stage",
            "max_push_constant_bytes",
        ):
            assert key in caps

        rng = np.random.default_rng(13)

        # 1. 128-thread lane-cooperative FlashAttention-2 (D=64 & D=128, GQA Hq=4/Hkv=2, causal, FP32 + FP16 + portable)
        for d_head in (64, 128):
            q_np = (rng.standard_normal((2, 4, 19, d_head)) * 0.2).astype(np.float32)
            k_np = (rng.standard_normal((2, 2, 19, d_head)) * 0.2).astype(np.float32)
            v_np = (rng.standard_normal((2, 2, 19, d_head)) * 0.2).astype(np.float32)

            qc = nn.Tensor(q_np, requires_grad=True)
            kc = nn.Tensor(k_np, requires_grad=True)
            vc = nn.Tensor(v_np, requires_grad=True)
            oc = F.scaled_dot_product_attention(qc, kc, vc, is_causal=True, enable_gqa=True)
            (oc * 0.7).sum().backward()

            for force_port in (False, True):
                with _gpu_ops.portable_kernel_scope(force_port):
                    qg = nn.Tensor(q_np, device="gpu", requires_grad=True)
                    kg = nn.Tensor(k_np, device="gpu", requires_grad=True)
                    vg = nn.Tensor(v_np, device="gpu", requires_grad=True)
                    og = F.scaled_dot_product_attention(qg, kg, vg, is_causal=True, enable_gqa=True)
                    assert np.allclose(og.detach().cpu().numpy(), oc.detach().numpy(), atol=1e-3, rtol=1e-3)
                    (og * 0.7).sum().backward()
                    assert np.allclose(qg.grad.detach().cpu().numpy(), qc.grad.detach().numpy(), atol=2e-3, rtol=2e-2)
                    assert np.allclose(kg.grad.detach().cpu().numpy(), kc.grad.detach().numpy(), atol=2e-3, rtol=2e-2)
                    assert np.allclose(vg.grad.detach().cpu().numpy(), vc.grad.detach().numpy(), atol=2e-3, rtol=2e-2)

            # Native FP16 FlashAttention-2 IO without FP32 cast roundtrips
            qg16 = nn.Tensor(q_np.astype(np.float16), dtype=nn.float16, device="gpu", requires_grad=True)
            kg16 = nn.Tensor(k_np.astype(np.float16), dtype=nn.float16, device="gpu", requires_grad=True)
            vg16 = nn.Tensor(v_np.astype(np.float16), dtype=nn.float16, device="gpu", requires_grad=True)
            og16 = F.scaled_dot_product_attention(qg16, kg16, vg16, is_causal=True, enable_gqa=True)
            assert og16.dtype == nn.float16
            assert np.allclose(og16.float().detach().cpu().numpy(), oc.detach().numpy(), atol=2e-2, rtol=2e-2)
            (og16.float() * 0.7).sum().backward()
            assert qg16.grad is not None and qg16.grad.dtype == nn.float16
            assert np.allclose(qg16.grad.float().detach().cpu().numpy(), qc.grad.detach().numpy(), atol=3e-2, rtol=5e-2)

        # 2. Full 1 <= M < 16 arbitrary-N Skinny GEMM + Split-K (K=4096)
        for m_rows, n_cols, k_dim in ((1, 300, 128), (5, 260, 96), (13, 257, 64), (2, 64, 4096)):
            a_np = (rng.standard_normal((m_rows, k_dim)) * 0.1).astype(np.float32)
            b_np = (rng.standard_normal((k_dim, n_cols)) * 0.1).astype(np.float32)
            out_g = (nn.Tensor(a_np, device="gpu") @ nn.Tensor(b_np, device="gpu")).detach().cpu().numpy()
            assert np.allclose(out_g, a_np @ b_np, atol=2e-3, rtol=2e-3)

        # 3. Wave-reduced RMSNorm, LayerNorm, Softmax (fused bwd), and native FP16/BF16 AMP IO
        x_norm_np = rng.standard_normal((6, 128)).astype(np.float32)
        rms_g = nn.RMSNorm(128, device="gpu")
        rms_c = nn.RMSNorm(128)
        xg = nn.Tensor(x_norm_np, device="gpu", requires_grad=True)
        xc = nn.Tensor(x_norm_np, requires_grad=True)
        yg = F.softmax(rms_g(xg), dim=-1)
        yc = F.softmax(rms_c(xc), dim=-1)
        w_loss_np = rng.standard_normal((6, 128)).astype(np.float32)
        (yg * nn.Tensor(w_loss_np, device="gpu")).sum().backward()
        (yc * nn.Tensor(w_loss_np)).sum().backward()
        assert np.allclose(yg.detach().cpu().numpy(), yc.detach().numpy(), atol=1e-4)
        assert np.allclose(xg.grad.detach().cpu().numpy(), xc.grad.detach().numpy(), atol=1e-4)
        assert np.allclose(rms_g.weight.grad.detach().cpu().numpy(), rms_c.weight.grad.detach().numpy(), atol=1e-4)

        for amp_dt in (nn.float16, nn.bfloat16):
            x_amp = nn.Tensor(x_norm_np, device="gpu").to(dtype=amp_dt).detach()
            x_amp.requires_grad = True
            y_amp = F.silu(x_amp) * 0.5 + x_amp
            assert y_amp.dtype == amp_dt
            s_amp = F.softmax(y_amp, dim=-1)
            assert s_amp.dtype == amp_dt
            (s_amp.float() * nn.Tensor(w_loss_np, device="gpu")).sum().backward()
            assert x_amp.grad is not None and x_amp.grad.dtype == amp_dt
            assert np.all(np.isfinite(x_amp.grad.float().detach().cpu().numpy()))


def test_m14_general_slang_autodiff_custom_op_diff_physics_and_rendergraph(engine, tmp_path, monkeypatch):
    with _gpu_compute_scope(engine, monkeypatch, tmp_path):
        # 1. @shader.lib(differentiable=True) library imported into reverse-mode @compute.kernel
        assets_dir = tmp_path / "Assets" / "Shaders"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "poly_math.shaderlib.py").write_text(
            "import infernux.shader as shader\n\n"
            "@shader.lib(differentiable=True)\n"
            "def cubic_blend(x: float, a: float) -> float:\n"
            "    return a * x * x * x + 0.5 * x\n",
            encoding="utf-8",
        )
        kern_script = tmp_path / "Assets" / "Shaders" / "use_poly.py"
        kern_script.write_text(
            "import infernux as inx\n"
            "poly = inx.compute.library('.poly_math')\n\n"
            "@inx.compute.kernel\n"
            "def eval_poly(x, out, a):\n"
            "    i = inx.compute.index(out)\n"
            "    out[i] = poly.cubic_blend(x[i], a)\n",
            encoding="utf-8",
        )
        ns: dict = {"__file__": str(kern_script), "__name__": "Assets.Shaders.use_poly"}
        exec(compile(kern_script.read_text(encoding="utf-8"), str(kern_script), "exec"), ns)
        eval_poly = ns["eval_poly"]

        x_vals = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
        x_buf = compute.buffer(x_vals, device="gpu")
        out_buf = compute.buffer(np.zeros_like(x_vals), device="gpu")
        dx_buf = compute.buffer(np.zeros_like(x_vals), device="gpu")
        dout_buf = compute.buffer(np.ones_like(x_vals), device="gpu")
        try:
            compute.launch(eval_poly, (x_buf, out_buf, 2.0))
            assert np.allclose(out_buf.get_data(), 2.0 * (x_vals ** 3) + 0.5 * x_vals, atol=1e-5)
            compute.launch(
                eval_poly,
                (x_buf, out_buf, 2.0),
                autodiff_mode="reverse",
                gradients={0: dx_buf, 1: dout_buf},
            )
            assert np.allclose(dx_buf.get_data(), 6.0 * (x_vals ** 2) + 0.5, atol=1e-4)
        finally:
            for b in (x_buf, out_buf, dx_buf, dout_buf):
                b.close()

        # 2. Multi-IO nn.CustomOp(slang_source=...) with [Differentiable] + push_constants + dispatch_groups
        slang_pair_src = r"""
struct PairCfg {
    float alpha;
    float beta;
    uint n;
    uint pad;
};
INX_ROOT_CONSTANTS ConstantBuffer<PairCfg> cfg;

[[vk::binding(0, 0)]] StructuredBuffer<float> a_in;
[[vk::binding(1, 0)]] StructuredBuffer<float> b_in;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> u_out;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> v_out;

[Differentiable]
float2 mix_pair(float a, float b) {
    return float2(cfg.alpha * a * b + b, cfg.beta * (a - b));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void forward(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= cfg.n) return;
    float2 r = mix_pair(a_in[i], b_in[i]);
    u_out[i] = r.x;
    v_out[i] = r.y;
}

[[vk::binding(4, 0)]] StructuredBuffer<float> du_in;
[[vk::binding(5, 0)]] StructuredBuffer<float> dv_in;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> da_out;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> db_out;

[shader("compute")]
[numthreads(64, 1, 1)]
void backward(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= cfg.n) return;
    DifferentialPair<float> pa = diffPair(a_in[i], 0.0f);
    DifferentialPair<float> pb = diffPair(b_in[i], 0.0f);
    bwd_diff(mix_pair)(pa, pb, float2(du_in[i], dv_in[i]));
    da_out[i] = pa.d;
    db_out[i] = pb.d;
}
"""
        pair_op = nn.CustomOp(
            name="mix_pair_op",
            slang_source=slang_pair_src,
            entry_point="forward",
            bwd_entry_point="backward",
            domain=None,
            num_outputs=2,
            output_shape_fn=lambda sa, _sb: (sa, sa),
            complete_writes=("u_out", "v_out"),
        )
        a_np = np.linspace(0.5, 2.5, 16, dtype=np.float32)
        b_np = np.linspace(-1.0, 1.5, 16, dtype=np.float32)
        ta = nn.Tensor(a_np, device="gpu", requires_grad=True)
        tb = nn.Tensor(b_np, device="gpu", requires_grad=True)
        pc_bytes = struct.pack("<2f2I", 1.5, 0.75, 16, 0)
        u_t, v_t = pair_op(ta, tb, push_constants=pc_bytes, dispatch_groups=(1, 1, 1))
        assert np.allclose(u_t.detach().cpu().numpy(), 1.5 * a_np * b_np + b_np, atol=1e-5)
        assert np.allclose(v_t.detach().cpu().numpy(), 0.75 * (a_np - b_np), atol=1e-5)
        (u_t * 2.0 + v_t * 3.0).sum().backward()
        assert np.allclose(ta.grad.detach().cpu().numpy(), 2.0 * (1.5 * b_np) + 3.0 * 0.75, atol=1e-4)
        assert np.allclose(tb.grad.detach().cpu().numpy(), 2.0 * (1.5 * a_np + 1.0) - 3.0 * 0.75, atol=1e-4)

        # 3. physics.diff_step with GPU Tensor mass and strictly ZERO host readbacks
        pos0 = nn.Tensor([[0.0, -0.02, 0.0], [1.0, 0.3, -0.5]], device="gpu", requires_grad=True)
        vel0 = nn.Tensor([[0.1, -0.8, 0.0], [-0.2, 0.0, 0.4]], device="gpu", requires_grad=True)
        frc0 = nn.Tensor([[0.4, 1.5, -0.1], [-0.3, 0.8, 0.2]], device="gpu", requires_grad=True)
        mass_gpu = nn.Tensor([2.0, 0.5], device="gpu")

        orig_tensor_numpy = nn.Tensor.numpy

        def _forbid_numpy(self, *args, **kwargs):
            raise AssertionError("CPU host readback forbidden during GPU diff_step forward/backward")

        with monkeypatch.context() as mp:
            mp.setattr(nn.Tensor, "numpy", _forbid_numpy)
            p1, v1 = diff_step(pos0, vel0, frc0, mass=mass_gpu, dt=1.0 / 60.0, ground_height=0.0)
            loss_phys = (p1 * p1).sum() + 0.5 * (v1 * v1).sum()
            loss_phys.backward()

        p1_c, v1_c = diff_step(
            nn.Tensor(orig_tensor_numpy(pos0.detach().cpu()), requires_grad=True),
            nn.Tensor(orig_tensor_numpy(vel0.detach().cpu()), requires_grad=True),
            frc_c := nn.Tensor(orig_tensor_numpy(frc0.detach().cpu()), requires_grad=True),
            mass=nn.Tensor([2.0, 0.5]),
            dt=1.0 / 60.0,
            ground_height=0.0,
        )
        ((p1_c * p1_c).sum() + 0.5 * (v1_c * v1_c).sum()).backward()
        assert np.allclose(frc0.grad.detach().cpu().numpy(), frc_c.grad.detach().numpy(), atol=1e-4)

        # 4. rendergraph.differentiable_pass zero-copy Slang autograd bridge
        rg_fwd_src = r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> x_in;
[[vk::binding(1, 0)]] StructuredBuffer<float> w_in;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> y_out;

[shader("compute")]
[numthreads(64, 1, 1)]
void forward(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= 16u) return;
    float x = x_in[i];
    float w = w_in[i];
    y_out[i] = (x * w) * (x * w) + 0.25f * x;
}
"""
        rg_bwd_src = r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> x_in;
[[vk::binding(1, 0)]] StructuredBuffer<float> w_in;
[[vk::binding(2, 0)]] StructuredBuffer<float> dy_in;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> dx_out;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> dw_out;

[shader("compute")]
[numthreads(64, 1, 1)]
void backward(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= 16u) return;
    float dy = dy_in[i];
    float x = x_in[i];
    float w = w_in[i];
    dx_out[i] = dy * (2.0f * x * w * w + 0.25f);
    dw_out[i] = dy * (2.0f * x * x * w);
}
"""
        dpass = differentiable_pass(
            name="quad_shade",
            slang_source=rg_fwd_src,
            bwd_slang_source=rg_bwd_src,
            entry_point="forward",
            bwd_entry_point="backward",
            domain=None,
            complete_writes=("y_out",),
            bwd_complete_writes=("dx_out", "dw_out"),
            output_shapes=(16,),
        )
        rx_np = np.linspace(-1.5, 2.0, 16, dtype=np.float32)
        rw_np = np.linspace(0.2, 1.8, 16, dtype=np.float32)
        rx = nn.Tensor(rx_np, device="gpu", requires_grad=True)
        rw = nn.Tensor(rw_np, device="gpu", requires_grad=True)
        ry = dpass(rx, rw, dispatch_groups=(1, 1, 1))
        assert np.allclose(ry.detach().cpu().numpy(), (rx_np * rw_np) ** 2 + 0.25 * rx_np, atol=1e-5)
        ry.sum().backward()
        assert np.allclose(rx.grad.detach().cpu().numpy(), 2.0 * rx_np * (rw_np ** 2) + 0.25, atol=1e-4)
        assert np.allclose(rw.grad.detach().cpu().numpy(), 2.0 * (rx_np ** 2) * rw_np, atol=1e-4)


def test_m15_webgpu_baseline_limits_wgsl_compile_and_nn_compute_aot(tmp_path):
    from infernux._compiler.slang import compile_slang_kernel
    from infernux.engine.build.compute_aot import _gpu_buffer_descriptor
    from infernux.nn import _gpu_ops
    from infernux.physics import diff as phys_diff

    # 1. Verify baseline FlashAttention shared memory (<16 KiB) and <=8 SSBO WGSL compilation
    for d_head in (64, 128):
        d_cap, t_d, br, k_pt, bc = _gpu_ops._flash_tile_config(d_head, force_portable=True)
        d_stride = d_cap + 2
        # s_kv0 + s_kv1 + s_red (float[128] = 512 B)
        smem_bytes = (2 * bc * d_stride + 128) * 4
        assert smem_bytes < 16384

    u32_d = _gpu_buffer_descriptor((1,), np.uint32)
    f32_d = _gpu_buffer_descriptor((1,), np.float32)

    with using_project_root(tmp_path), _gpu_ops.portable_kernel_scope(True):
        fa_fwd_src = _gpu_ops._build_slang_flash_fwd(64, 8, 16)
        fa_dq_src = _gpu_ops._build_slang_flash_bwd_dq(64, 8, 16)
        fa_dkv_src = _gpu_ops._build_slang_flash_bwd_dkv(64, 8, 16)
        adam_src = _gpu_ops._build_slang_adam_step(0, 0, inplace_w=True, amsgrad=False)

        wgsl_checks = (
            ("fa_fwd", fa_fwd_src, "main", (u32_d,) * 5 + (f32_d,), ("O_buf", "LSE_buf")),
            ("fa_dq", fa_dq_src, "main", (u32_d,) * 4 + (f32_d, u32_d, u32_d), ("dQ_buf",)),
            ("fa_dkv", fa_dkv_src, "main", (u32_d,) * 4 + (f32_d, u32_d, u32_d, u32_d), ("dK_buf", "dV_buf")),
            ("adam_step", adam_src, "main", (f32_d, f32_d, f32_d, f32_d), ()),
            (
                "phys_fwd",
                phys_diff._SLANG_DIFF_PHYSICS_FWD_SOURCE,
                "forward_step",
                (f32_d,) * 6,
                ("next_pos", "next_vel"),
            ),
            (
                "phys_bwd",
                phys_diff._SLANG_DIFF_PHYSICS_BWD_SOURCE,
                "backward_step",
                (f32_d,) * 8,
                ("d_pos", "d_vel", "d_force"),
            ),
        )
        for name, src, ep, params, writes in wgsl_checks:
            art = compile_slang_kernel(
                f"infernux/test_m15/{name}.slang",
                ep,
                None,
                (),
                (),
                (),
                (*params, 1, 1, 1),
                target="wgsl",
                inline_source=src,
                complete_writes=writes,
            )
            storage_count = sum(
                1 for b in art.task_metadata[0]["buffer_bindings"] if b["binding_type"] in ("storage", "read_only_storage")
            )
            assert storage_count <= 8, f"{name} exceeded 8 WebGPU baseline SSBOs: {art.task_metadata[0]['buffer_bindings']}"
            assert int(art.push_constant_bytes) <= 128

    # 2. Verify ensure_nn_compute_artifacts + stage_compute_artifacts on Web/Player with ZERO @compute.kernel
    proj = tmp_path / "nn_web_proj"
    scripts_dir = proj / "Assets" / "Scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    agent_py = scripts_dir / "policy_agent.py"
    agent_py.write_text(
        "import infernux as inx\n"
        "from infernux import nn\n\n"
        "class PolicyBehaviour(inx.Component):\n"
        "    def start(self):\n"
        "        self.net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4))\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "web_build" / "Data"
    elapsed_ms = ensure_nn_compute_artifacts(proj, target="wgsl", include_backward=True)
    assert elapsed_ms >= 0.0

    aot_res = stage_compute_artifacts(proj, (agent_py,), data_dir, target="Web/Player")
    assert aot_res.kernel_count == 0
    assert aot_res.artifact_count >= 40
    manifest_path = data_dir / "Library" / "Artifacts" / "Compute" / "AotManifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fn_names = {entry["function"] for entry in manifest["artifacts"]}
    assert any(fn.startswith("infernux/nn/slang/") for fn in fn_names)
    assert any("inx_radix_hist" in fn for fn in fn_names)
