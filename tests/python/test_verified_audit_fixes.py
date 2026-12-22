"""Verification tests for unified CPU/GPU data containers, GPU-only ops, WorldSnapshot Python state, and parallel world stepping."""

from __future__ import annotations

import math
import random
import time
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest

import infernux as inx
from infernux import compute, nn
from infernux.application import Application
from infernux.channel import Channel, load as channel_load, store as channel_store
from infernux.components import FixedShape, InxComponent, serialized_field
from infernux.components.script_loader import load_and_create_component
from infernux.core.assets import AssetManager
from infernux.engine.project_context import using_project_root
from infernux.lib import PixelFormat, PrimitiveType, SceneManager, Vector3, _Infernux
from infernux.nn import functional as F
from infernux.nn.checkpoint import checkpoint
from infernux.nn.custom_op import CustomOp
from infernux.nn.neural_asset import load_neural_asset, save_neural_asset
from infernux.renderstack.render_stack_pipeline import RenderStackPipeline
from infernux.world import WorldManager, WorldSnapshot
from tests.python.test_play_enter_recovery import authoring_project  # noqa: F401


class _AuditAgentComponent(InxComponent):
    energy: float = serialized_field(default=1.0)
    obs: Annotated[list[float], FixedShape(4)] = serialized_field(default=[0.0, 0.0, 0.0, 0.0])

    def awake(self) -> None:
        self.episode_steps = 0
        self.history = np.zeros(3, dtype=np.float32)

    def fixed_update(self, dt: float) -> None:
        self.episode_steps += 1
        self.energy = float(self.energy) + float(dt)
        self.history[self.episode_steps % 3] = float(self.episode_steps)


def test_gpu_static_arena_reuse_grid_sample_vjp_fft_and_embedding(engine, tmp_path, monkeypatch) -> None:
    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    try:
        with using_project_root(tmp_path):
            # 1. GPU static Sequential packs non-result hidden intermediates into 1 TransientArena backing buffer
            rng = np.random.default_rng(77)
            cpu_mlp = nn.Sequential(
                nn.Linear(16, 32), nn.ReLU(),
                nn.Linear(32, 32), nn.SiLU(),
                nn.Linear(32, 32), nn.GELU(),
                nn.Linear(32, 8),
            )
            gpu_mlp = nn.Sequential(
                nn.Linear(16, 32, device="gpu"), nn.ReLU(),
                nn.Linear(32, 32, device="gpu"), nn.SiLU(),
                nn.Linear(32, 32, device="gpu"), nn.GELU(),
                nn.Linear(32, 8, device="gpu"),
            )
            for (_, cp), (_, gp) in zip(cpu_mlp.named_parameters(), gpu_mlp.named_parameters()):
                w = rng.normal(0.0, 0.15, size=cp.shape).astype(np.float32)
                cp.copy_(nn.tensor(w))
                gp.copy_(nn.tensor(w, device="gpu"))

            x_np = rng.normal(size=(8, 16)).astype(np.float32)
            with nn.no_grad():
                yc = cpu_mlp(nn.tensor(x_np))
                yg = gpu_mlp(nn.tensor(x_np, device="gpu"))
            np.testing.assert_allclose(yg.cpu().numpy(), yc.numpy(), rtol=2e-4, atol=2e-5)
            assert gpu_mlp._plan.arena_plan is not None
            assert gpu_mlp._plan.arena_plan.total_arena_bytes <= 2 * 8 * 32 * 4 + 512

            # Autocast on GPU bypasses cached FP32 static Plan and produces FP16 activations
            with nn.autocast("gpu", dtype=inx.float16):
                yg_fp16 = gpu_mlp(nn.tensor(x_np, device="gpu"))
            assert yg_fp16.dtype == inx.float16

            # 2. GPU eager 4D & 5D grid_sample forward & backward VJP + static Plan 4D GPU grid_sample backward
            img_np = rng.normal(size=(2, 3, 6, 6)).astype(np.float32)
            grid_np = rng.uniform(-0.85, 0.85, size=(2, 4, 5, 2)).astype(np.float32)
            seed_np = rng.normal(size=(2, 3, 4, 5)).astype(np.float32)

            img_c = nn.tensor(img_np, requires_grad=True)
            grid_c = nn.tensor(grid_np, requires_grad=True)
            out_c = F.grid_sample(img_c * 1.0, grid_c * 1.0, mode="bilinear", padding_mode="border", align_corners=False)
            d_img_c, d_grid_c = nn.autograd.grad(out_c, (img_c, grid_c), grad_outputs=nn.tensor(seed_np))

            img_g = nn.tensor(img_np, device="gpu", requires_grad=True)
            grid_g = nn.tensor(grid_np, device="gpu", requires_grad=True)
            out_g = F.grid_sample(img_g, grid_g, mode="bilinear", padding_mode="border", align_corners=False)
            d_img_g, d_grid_g = nn.autograd.grad(out_g, (img_g, grid_g), grad_outputs=nn.tensor(seed_np, device="gpu"))

            np.testing.assert_allclose(out_g.detach().cpu().numpy(), out_c.detach().numpy(), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(d_img_g.cpu().numpy(), d_img_c.numpy(), rtol=2e-4, atol=2e-5)
            np.testing.assert_allclose(d_grid_g.cpu().numpy(), d_grid_c.numpy(), rtol=5e-4, atol=5e-4)

            class _StaticGridSampleMod(nn.Module):
                def forward(self, img: nn.Tensor, grd: nn.Tensor) -> nn.Tensor:
                    return F.grid_sample(img, grd, mode="bilinear", padding_mode="zeros", align_corners=True)

            gs_cpu_mod = _StaticGridSampleMod()
            gs_gpu_mod = _StaticGridSampleMod()
            ic_s = nn.tensor(img_np, requires_grad=True)
            gc_s = nn.tensor(grid_np, requires_grad=True)
            yc_s = gs_cpu_mod(ic_s, gc_s)
            (yc_s * nn.tensor(seed_np)).sum().backward()

            ig_s = nn.tensor(img_np, device="gpu", requires_grad=True)
            gg_s = nn.tensor(grid_np, device="gpu", requires_grad=True)
            yg_s = gs_gpu_mod(ig_s, gg_s)
            (yg_s * nn.tensor(seed_np, device="gpu")).sum().backward()
            np.testing.assert_allclose(ig_s.grad.cpu().numpy(), ic_s.grad.numpy(), rtol=2e-4, atol=2e-5)
            np.testing.assert_allclose(gg_s.grad.cpu().numpy(), gc_s.grad.numpy(), rtol=5e-4, atol=5e-4)

            vol_np = rng.normal(size=(2, 2, 4, 4, 4)).astype(np.float32)
            g3_np = rng.uniform(-0.8, 0.8, size=(2, 3, 3, 3, 3)).astype(np.float32)
            s3_np = rng.normal(size=(2, 2, 3, 3, 3)).astype(np.float32)
            vc = nn.tensor(vol_np, requires_grad=True)
            gc3 = nn.tensor(g3_np, requires_grad=True)
            oc3 = F.grid_sample(vc, gc3, mode="bilinear", padding_mode="border", align_corners=True)
            dvc, dgc3 = nn.autograd.grad(oc3, (vc, gc3), grad_outputs=nn.tensor(s3_np))

            vg = nn.tensor(vol_np, device="gpu", requires_grad=True)
            gg3 = nn.tensor(g3_np, device="gpu", requires_grad=True)
            og3 = F.grid_sample(vg, gg3, mode="bilinear", padding_mode="border", align_corners=True)
            assert og3.device == "gpu"
            dvg, dgg3 = nn.autograd.grad(og3, (vg, gg3), grad_outputs=nn.tensor(s3_np, device="gpu"))
            np.testing.assert_allclose(og3.detach().cpu().numpy(), oc3.detach().numpy(), rtol=2e-4, atol=2e-5)
            np.testing.assert_allclose(dvg.cpu().numpy(), dvc.numpy(), rtol=3e-4, atol=3e-5)
            np.testing.assert_allclose(dgg3.cpu().numpy(), dgc3.numpy(), rtol=5e-4, atol=5e-4)

            # 3. AvgPool2d static Plan backward + exact erf vs tanh GELU parity
            pool_cpu = nn.AvgPool2d(kernel_size=2, stride=2)
            pool_gpu = nn.AvgPool2d(kernel_size=2, stride=2)
            px_np = rng.normal(size=(2, 3, 4, 4)).astype(np.float32)
            px_c = nn.tensor(px_np, requires_grad=True)
            px_g = nn.tensor(px_np, device="gpu", requires_grad=True)
            pool_cpu(px_c).sum().backward()
            pool_gpu(px_g).sum().backward()
            np.testing.assert_allclose(px_c.grad.numpy(), np.full_like(px_np, 0.25), rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(px_g.grad.cpu().numpy(), np.full_like(px_np, 0.25), rtol=1e-5, atol=1e-6)

            gx_np = np.array([-1.5, -0.7, 0.0, 0.8, 1.4], dtype=np.float32)
            exact_ref = np.array([0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in gx_np], dtype=np.float32)
            tanh_ref = np.array(
                [0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v**3))) for v in gx_np],
                dtype=np.float32,
            )
            gx_g = nn.tensor(gx_np, device="gpu", requires_grad=True)
            gy_exact = F.gelu(gx_g, approximate="none")
            gy_tanh = F.gelu(gx_g, approximate="tanh")
            np.testing.assert_allclose(gy_exact.detach().cpu().numpy(), exact_ref, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(gy_tanh.detach().cpu().numpy(), tanh_ref, rtol=1e-5, atol=1e-6)
            assert not np.allclose(gy_exact.detach().cpu().numpy(), gy_tanh.detach().cpu().numpy(), atol=1e-4)

            # 4. GPU rfft -> irfft Hermitian expand & VJP on GPU
            sig_np = rng.normal(size=(3, 64)).astype(np.float32)
            sig_g = nn.tensor(sig_np, device="gpu", requires_grad=True)
            spec_g = nn.fft.rfft(sig_g, norm="ortho")
            rec_g = nn.fft.irfft(spec_g, n=64, norm="ortho")
            assert rec_g.device == "gpu"
            np.testing.assert_allclose(rec_g.detach().cpu().numpy(), sig_np, rtol=1e-4, atol=1e-4)
            rec_g.sum().backward()
            assert sig_g.grad is not None and sig_g.grad.device == "gpu"
            np.testing.assert_allclose(sig_g.grad.cpu().numpy(), np.ones_like(sig_np), rtol=1e-4, atol=1e-4)

            # 5. GPU Embedding(padding_idx=0) zeroes padding row and padding gradient on GPU
            emb = nn.Embedding(6, 4, padding_idx=0, device="gpu")
            np.testing.assert_array_equal(emb.weight.detach().cpu().numpy()[0], np.zeros(4, dtype=np.float32))
            idx_g = nn.tensor([[0, 2, 0, 4]], dtype="int64", device="gpu")
            emb_out = emb(idx_g)
            emb_out.sum().backward()
            np.testing.assert_array_equal(emb.weight.grad.cpu().numpy()[0], np.zeros(4, dtype=np.float32))
            np.testing.assert_array_equal(emb.weight.grad.cpu().numpy()[2], np.ones(4, dtype=np.float32))

            # 6. checkpoint preserves RNG state across Dropout recomputation + CustomOp inline Slang + mmap NeuralAsset
            drop = nn.Dropout(p=0.5)
            drop.train()
            nn.manual_seed(999)
            cx1 = nn.ones((4, 16), device="gpu", requires_grad=True)
            cy1 = drop(cx1)
            cy1.sum().backward()

            nn.manual_seed(999)
            cx2 = nn.ones((4, 16), device="gpu", requires_grad=True)
            cy2 = checkpoint(lambda t: drop(t), cx2)
            cy2.sum().backward()
            np.testing.assert_allclose(cy2.detach().cpu().numpy(), cy1.detach().cpu().numpy())
            np.testing.assert_allclose(cx2.grad.cpu().numpy(), cx1.grad.cpu().numpy())

            scale_slang = r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> x_in;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> y_out;
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint n, stride;
    y_out.GetDimensions(n, stride);
    if (tid.x < n) y_out[tid.x] = x_in[tid.x] * 3.0f;
}
"""
            cop = CustomOp(
                name="audit_triple",
                slang_source=scale_slang,
                entry_point="main",
                domain="y_out",
                complete_writes=("y_out",),
                output_shape_fn=lambda s: s,
            )
            cop_out = cop(nn.tensor([1.0, 2.0, 4.0], device="gpu"))
            np.testing.assert_allclose(cop_out.cpu().numpy(), [3.0, 6.0, 12.0])

            inm_path = tmp_path / "audit_weights.inm"
            save_neural_asset(cpu_mlp, inm_path)
            loaded_asset = load_neural_asset(inm_path, device="cpu", prefer_mmap=True)
            w_loaded = loaded_asset.get_tensor("0.weight")
            assert w_loaded._data._ownership == "borrowed" and getattr(w_loaded._data, "_mmap_owner", None) is not None
            np.testing.assert_allclose(w_loaded.numpy(), cpu_mlp[0].weight.detach().numpy())

            # 7. Negative capture cache avoids re-tracing eager fallback modules
            class _CustomEagerMod(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.w = nn.Parameter(nn.ones((4, 4), device="gpu"))
                    self.trace_count = 0

                def forward(self, x: nn.Tensor) -> nn.Tensor:
                    from infernux.nn._plan import _Symbol
                    if isinstance(x, _Symbol):
                        self.trace_count += 1
                    return x @ self.w

            emod = _CustomEagerMod()
            xg = nn.ones((2, 4), device="gpu")
            _ = emod(xg)
            _ = emod(xg)
            assert emod.trace_count == 1
    finally:
        host._release_lease()


def test_tensor_buffer_texture_copy_and_dlpack_interop(engine, tmp_path, monkeypatch) -> None:
    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    monkeypatch.setattr(
        Application,
        "_current_engine",
        staticmethod(lambda: SimpleNamespace(get_native_engine=lambda: engine, _cpu_work=lambda: None)),
    )
    try:
        with using_project_root(tmp_path):
            # 1. GPU Tensor / _TensorBuffer <-> RenderTexture direct copy without CPU staging
            rt = inx.RenderTexture(8, 8, format=PixelFormat.RGBA8_UNORM)
            pixels_in = np.arange(8 * 8 * 4, dtype=np.uint8).reshape(8, 8, 4)
            src_t = nn.Tensor(pixels_in, dtype="uint8", device="gpu")
            dst_t = nn.Tensor.zeros((8, 8, 4), dtype="uint8", device="gpu")

            src_t.copy_to_texture(rt)
            dst_t.copy_from_texture(rt)
            compute.flush()
            np.testing.assert_array_equal(dst_t.cpu().numpy(), pixels_in)
            rt_ten = rt.to_tensor()
            np.testing.assert_array_equal(rt_ten.cpu().numpy(), pixels_in)

            # 2. Bidirectional zero-copy container interop & slice offset preservation
            base_g = nn.tensor(np.arange(10, dtype=np.float32), device="gpu")
            sub_g = base_g[3:7]
            sub_buf = sub_g.as_buffer(writable=True)
            assert sub_buf.shape == (4,) and sub_buf.device == "gpu"
            np.testing.assert_allclose(sub_buf.get_data().numpy(copy=False), [3.0, 4.0, 5.0, 6.0])

            @compute.kernel
            def _add_ten_inplace(buf):
                i = compute.index(buf)
                buf[i] = buf[i] + 10.0

            # Direct compute.launch on sliced Tensor writes into exact backing storage offset
            compute.launch(_add_ten_inplace, (sub_g,))
            np.testing.assert_allclose(
                base_g.cpu().numpy(),
                [0.0, 1.0, 2.0, 13.0, 14.0, 15.0, 16.0, 7.0, 8.0, 9.0],
            )

            wrapped_back = nn.as_tensor(sub_buf)
            np.testing.assert_allclose(wrapped_back.cpu().numpy(), [13.0, 14.0, 15.0, 16.0])

            # 3. DLPack CPU zero-copy & cross-device (1, 0) copy protocol on Tensor, Buffer & _TensorBuffer
            arr = np.linspace(-3.0, 5.0, 12, dtype=np.float32).reshape(3, 4)
            imported = nn.from_dlpack(arr)
            assert imported.device == "cpu" and imported.shape == (3, 4)
            np.testing.assert_array_equal(imported.numpy(), arr)
            roundtrip = np.from_dlpack(imported)
            np.testing.assert_array_equal(roundtrip, arr)

            cpu_buf = compute.from_dlpack(arr)
            np.testing.assert_array_equal(np.from_dlpack(cpu_buf), arr)
            tb_gpu = sub_g._ensure_native_tensor_buffer()
            assert tb_gpu.__dlpack_device__()[0] == 7
    finally:
        host._release_lease()


def test_unified_channel_cds_dirty_tile_mirror_and_fixed_shape_lists(engine, tmp_path, monkeypatch) -> None:
    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    sm = SceneManager.instance()
    scene = sm.create_scene("ChannelUnificationScene")
    try:
        with using_project_root(tmp_path):
            gos = [scene.create_game_object(f"Agent_{i}") for i in range(4)]
            comps = [go.add_py_component(_AuditAgentComponent()) for go in gos]
            for i, c in enumerate(comps):
                c.energy = float(10.0 + i)
                c.obs = [float(i), float(i + 1), float(i + 2), float(i + 3)]

            # 1. Multi-world style (2, 2) Channel on CDS scalar + FixedShape(4) list across CPU & GPU Tensor/Buffer
            grouped = ((comps[0], comps[1]), (comps[2], comps[3]))
            ch_energy = Channel(grouped, "energy")
            gpu_buf = ch_energy.read(device="gpu")
            assert isinstance(gpu_buf, compute.Buffer) and gpu_buf.device == "gpu" and gpu_buf.shape == (2, 2)
            np.testing.assert_allclose(gpu_buf.get_data().numpy(copy=False), [[10.0, 11.0], [12.0, 13.0]])

            gpu_ten = ch_energy.read(device="gpu", as_tensor=True)
            assert isinstance(gpu_ten, nn.Tensor) and gpu_ten.device == "gpu" and gpu_ten.shape == (2, 2)
            np.testing.assert_allclose(gpu_ten.cpu().numpy(), [[10.0, 11.0], [12.0, 13.0]])

            # Write updated GPU Tensor back through CDS scatter -> verify Python & C++ CDS see updated values
            ch_energy.write(gpu_ten + 100.0)
            assert [c.energy for c in comps] == [110.0, 111.0, 112.0, 113.0]

            # A CPU edit before any read must preserve the other GPU-authored slots.
            ch_energy.write(gpu_ten + 200.0)
            comps[0].energy = 110.0
            assert [c.energy for c in comps] == [110.0, 211.0, 212.0, 213.0]

            # FixedShape(4) list field via Channel on CPU and GPU
            ch_obs = Channel(grouped, "obs")
            obs_ten = ch_obs.read(device="gpu", as_tensor=True)
            assert obs_ten.shape == (2, 2, 4) and obs_ten.device == "gpu"
            np.testing.assert_allclose(obs_ten.cpu().numpy()[1, 1], [3.0, 4.0, 5.0, 6.0])
            ch_obs.write(obs_ten * 2.0)
            np.testing.assert_allclose(comps[3].obs, [6.0, 8.0, 10.0, 12.0])

            # Single-target channel.load / channel.store
            t_single = channel_load(comps[0], "energy", device="gpu", as_tensor=True)
            assert t_single.shape == (1,) and float(t_single.cpu().numpy()[0]) == pytest.approx(110.0)
            channel_store(comps[0], nn.tensor([777.0], device="gpu"), "energy")
            assert comps[0].energy == pytest.approx(777.0)
    finally:
        sm.unload_scene(scene)
        host._release_lease()


def test_world_snapshot_python_state_gpu_mask_and_parallel_world_stepping(authoring_project, monkeypatch) -> None:  # noqa: F811
    state = authoring_project
    host = state.host._engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)

    for index in range(int(state.native.scene_count) - 1, -1, -1):
        resident = state.native.get_scene_at(index)
        if resident is not state.scene:
            state.native.unload_scene(resident)

    pipeline = RenderStackPipeline()
    state.host._engine.set_render_pipeline(pipeline)

    def tick_host() -> None:
        state.runner.tick()
        state.host.tick(0.0)

    def until(predicate, label: str) -> None:
        deadline = time.monotonic() + 60.0
        while not predicate():
            assert time.monotonic() < deadline, label
            tick_host()

    script_path = state.path.parent / "AuditAgentScript.py"
    script_path.write_text(
        "import numpy as np\n"
        "from infernux.components import InxComponent, serialized_field\n"
        "class AuditAgentScript(InxComponent):\n"
        "    energy: float = serialized_field(default=3.0)\n"
        "    def awake(self):\n"
        "        self.episode_steps = 0\n"
        "        self.history = np.zeros(3, dtype=np.float32)\n"
        "    def fixed_update(self, dt: float):\n"
        "        self.episode_steps += 1\n"
        "        self.energy = float(self.energy) + float(dt)\n"
        "        self.history[self.episode_steps % 3] = float(self.episode_steps)\n",
        encoding="utf-8",
    )
    imported = AssetManager.import_asset(str(script_path), database=state.manager._asset_database)
    assert imported.succeeded and imported.guid

    ball = state.scene.create_primitive(PrimitiveType.Sphere, "Ball")
    ball.transform.position = Vector3(0.0, 5.0, 0.0)
    rb = ball.add_component("Rigidbody")
    rb.use_gravity = True
    col = ball.add_component("SphereCollider")
    col.radius = 0.5
    agent = load_and_create_component(
        str(script_path), state.manager._asset_database, "AuditAgentScript", script_guid=imported.guid
    )
    assert agent is not None
    ball.add_py_component(agent)

    state.path.write_text(state.scene.serialize_asset(), encoding="utf-8")
    assert state.manager._asset_database.import_asset(str(state.path)).succeeded

    try:
        state.manager.initial_world_count = 2
        assert state.manager.enter_play_mode()

        def both_ready() -> bool:
            if not state.manager.is_playing:
                return False
            worlds = WorldManager.get_worlds()
            assert all(w.state not in ("failed", "cancelled", "destroyed") for w in worlds)
            return len(worlds) == 2 and all(w.is_ready for w in worlds)

        until(both_ready, "Two-world Play preparation timed out")
        worlds = WorldManager.get_worlds()
        assert state.manager.pause()

        with _Infernux._RuntimeWorldScope(worlds[0].id):
            random.seed(12345)
            np.random.seed(12345)
            nn.manual_seed(12345)

            snaps = [w.save_snapshot() for w in worlds]
            snaps = [WorldSnapshot.from_bytes(s.to_bytes()) for s in snaps]

            def _world_ball_and_agent(w):
                sc = w.get_active_scene()
                go = sc.find("Ball")
                comp = go.get_py_components()[0]
                return go, comp

            go0_init, ag0_init = _world_ball_and_agent(worlds[0])
            y0_saved = float(go0_init.transform.position.y)
            steps0_saved = int(ag0_init.episode_steps)
            energy0_saved = float(ag0_init.energy)
            expected_rand = random.random()

            for _ in range(5):
                stepped = WorldManager.step_worlds_parallel(1.0 / 50.0, worlds=worlds, run_fixed_update=True)
                assert stepped == 2

            go0_after, ag0_after = _world_ball_and_agent(worlds[0])
            go1_after, ag1_after = _world_ball_and_agent(worlds[1])
            y0_stepped = float(go0_after.transform.position.y)
            y1_stepped = float(go1_after.transform.position.y)
            assert y0_stepped < y0_saved - 0.01
            assert ag0_after.episode_steps == steps0_saved + 5
            assert ag1_after.episode_steps == steps0_saved + 5

            # Partial reset using a GPU Tensor mask: reset world 0 only, keep world 1 advanced
            gpu_mask = nn.tensor([True, False], dtype="bool", device="gpu")
            restored_count = WorldManager.reset_masked(gpu_mask, snaps, worlds=worlds)
            assert restored_count == 1

            assert float(go0_after.transform.position.y) == pytest.approx(y0_saved, abs=1e-5)
            assert ag0_after.episode_steps == steps0_saved
            assert float(ag0_after.energy) == pytest.approx(energy0_saved, abs=1e-5)
            assert float(go1_after.transform.position.y) == pytest.approx(y1_stepped, abs=1e-5)
            assert ag1_after.episode_steps == steps0_saved + 5

            # Full reset of all worlds restores global RNG + replays identically
            full_gpu_mask = compute.buffer(np.array([1, 1], dtype=np.uint8), device="gpu")
            assert WorldManager.reset_masked(full_gpu_mask, snaps, worlds=worlds) == 2
            assert random.random() == expected_rand

            for _ in range(5):
                WorldManager.step_worlds_parallel(1.0 / 50.0, worlds=worlds, run_fixed_update=True)
            assert float(go0_after.transform.position.y) == pytest.approx(y0_stepped, abs=1e-5)
            assert ag0_after.episode_steps == steps0_saved + 5
    finally:
        try:
            if state.manager.is_playing:
                assert state.manager.exit_play_mode()
                until(
                    lambda: state.manager.is_edit_mode
                    and not state.host._world_runtimes
                    and state.host._runtime_world_session is None,
                    "Stop did not retire runtime worlds",
                )
        finally:
            state.host._engine.set_render_pipeline(None)
            host._release_lease()
