"""Regression tests for VFS reads, neural checkpoints, and hot reload."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Annotated

import numpy as np
import pytest

import infernux as inx
from infernux import nn
import infernux.nn.functional as F
from infernux.core.vfs import VfsRegistry, prune_unreachable_assets, write_streaming_inxpack
from infernux.engine.reload.epoch_transaction import (
    EpochReloadTransaction,
    PreloadPluginUnit,
    TransitiveIrCacheRegistry,
    clear_column_gpu_authoritative,
    clear_field_rename_chains,
    get_gpu_authoritative_column,
    graft_module_and_optimizer_state,
    mark_column_gpu_authoritative,
    register_field_rename_chain,
)
from infernux.engine.undo import ComponentFieldDeltaCommand, SetPropertyCommand, UndoManager


# 1. Streaming VFS (4KB Page-Aligned mmap + Ranged IO + Priority + Pruning)


def test_streaming_vfs_page_aligned_mmap_ranged_zstd_and_dead_asset_pruning(tmp_path: Path) -> None:
    # Build synthetic Mip0..Mip3 texture stream (uncompressed Store) and Zstd shader/text entries
    mip_blob = np.arange(0, 16384, dtype=np.uint32)  # 64 KB
    compressed_text = ("Infernux VFS Zstandard Streaming Payload Line!\n" * 600).encode("utf-8")
    src_text_file = tmp_path / "shader_code.txt"
    src_text_file.write_bytes(compressed_text)

    pkg_store = tmp_path / "StreamStore.inxpkg"
    manifest_store = write_streaming_inxpack(
        [
            ("textures/hero_albedo.mips", mip_blob.view(np.uint8)),
            ("models/lod2_mesh.bin", np.arange(1024, dtype=np.float32).view(np.uint8)),
        ],
        pkg_store,
        page_align=True,
        force_store=True,
    )
    assert manifest_store["file_count"] == 2
    for f_entry in manifest_store["files"]:
        assert f_entry["codec"] == "store"
        assert f_entry["alignment"] == 4096

    pkg_zstd = tmp_path / "CompressedContent.inxpkg"
    manifest_zstd = write_streaming_inxpack(
        [("shaders/uber.txt", str(src_text_file))],
        pkg_zstd,
        page_align=False,
        force_store=False,
        profile="release",
    )
    assert manifest_zstd["files"][0]["codec"] == "zstd"
    assert manifest_zstd["files"][0]["stored_bytes"] < manifest_zstd["files"][0]["raw_bytes"]

    vfs = VfsRegistry()
    m_store = vfs.mount_inxpack("content", pkg_store, priority=10, mmap=True)
    m_zstd = vfs.mount_inxpack("content", pkg_zstd, priority=5, mmap=True)

    # Verify 4KB OS page alignment of archive_file_offset & zero-extraction read-only mmap view
    st_tex = vfs.stat("content/textures/hero_albedo.mips")
    assert st_tex is not None
    assert st_tex.archive_file_offset % 4096 == 0
    assert st_tex.memory_mapped is True
    assert st_tex.compressed is False

    # Stream only Mip2 sub-slice [offset=4096*4, bytes=1024*4] zero-copy via mmap
    mip2_slice = vfs.stream_mip_or_lod_chunk(
        "content/textures/hero_albedo.mips",
        chunk_offset=4096 * 4,
        chunk_bytes=1024 * 4,
        dtype=np.uint32,
    )
    np.testing.assert_array_equal(mip2_slice, mip_blob[4096 : 4096 + 1024])

    # Bounded sub-range read from Zstandard-compressed entry without extracting to disk
    st_shd = vfs.stat("content/shaders/uber.txt")
    assert st_shd is not None and st_shd.compressed is True
    sub_zstd = vfs.read_range("content/shaders/uber.txt", 1234, 512)
    assert sub_zstd == compressed_text[1234 : 1234 + 512]

    # A higher-priority loose-file mount overrides the packaged entry.
    patch_dir = tmp_path / "hotpatch"
    (patch_dir / "shaders").mkdir(parents=True)
    patched_bytes = b"// Hot-patched shader override"
    (patch_dir / "shaders" / "uber.txt").write_bytes(patched_bytes)
    m_patch = vfs.mount_directory("content", patch_dir, priority=100)
    assert vfs.read_all("content/shaders/uber.txt") == patched_bytes

    # Unmount patch -> immediately falls back to InxPack archive
    assert vfs.unmount(m_patch) is True
    assert vfs.read_range("content/shaders/uber.txt", 0, 47) == compressed_text[:47]
    vfs.unmount(m_store)
    vfs.unmount(m_zstd)

    # Dead-asset reachability pruning for Player cook
    dep_graph = {
        "scene_main": ["prefab_player", "mat_ground"],
        "prefab_player": ["mesh_bot", "policy_inm"],
        "mat_ground": ["tex_albedo"],
        "unused_test_scene": ["huge_debug_tex", "old_ckpt_inm"],
    }
    all_guids = [*dep_graph.keys(), "mesh_bot", "policy_inm", "tex_albedo", "huge_debug_tex", "old_ckpt_inm"]
    reachable, pruned = prune_unreachable_assets(["scene_main"], dep_graph, all_guids)
    assert reachable == frozenset({"scene_main", "prefab_player", "mat_ground", "mesh_bot", "policy_inm", "tex_albedo"})
    assert pruned == frozenset({"unused_test_scene", "huge_debug_tex", "old_ckpt_inm"})


@pytest.mark.parametrize("raw_bytes", [2, 4])
def test_streaming_vfs_rejects_inconsistent_store_entry_sizes(tmp_path: Path, raw_bytes: int) -> None:
    archive = tmp_path / "invalid_store.inxpkg"
    write_streaming_inxpack([("payload.bin", b"abc")], archive, force_store=True)
    data = bytearray(archive.read_bytes())
    # InxPack v1: header.tocOffset, followed by the 24-byte TOC prefix
    # and the first entry's rawBytes field at byte 32 of that record.
    toc_offset = struct.unpack_from("<Q", data, 24)[0]
    struct.pack_into("<Q", data, toc_offset + 24 + 32, raw_bytes)
    archive.write_bytes(data)
    with pytest.raises(RuntimeError, match="stored entry byte counts disagree"):
        VfsRegistry().mount_inxpack("content", archive)


# 2. Multi-Precision NeuralAsset (.inm v3), Cross-World Shared Bank & Checkpoints


class _HybridQuantPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_f16 = nn.Parameter(np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(8, 4), dtype=nn.float16, requires_grad=False)
        self.head_f32 = nn.Linear(4, 3)
        q_w = nn.Tensor.from_float_quantized(
            np.linspace(-0.9, 0.9, 64, dtype=np.float32).reshape(4, 16),
            dtype=nn.nf4,
            group_size=32,
        )
        self.register_buffer("nf4_codebook_weights", q_w)
        self.register_buffer("obs_running_mean", nn.Tensor(np.array([0.5, -0.5, 1.25, -1.25], dtype=np.float32)))

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        normed = x - self.obs_running_mean
        h = normed @ self.proj_f16.to(nn.float32).T[:, :4]
        return self.head_f32(F.silu(h))


def test_multi_precision_neural_asset_shared_worlds_vfs_stream_and_adamw_checkpoint(tmp_path: Path) -> None:
    nn.clear_shared_neural_asset_cache()
    src_model = _HybridQuantPolicy()
    inm_path = tmp_path / "policy_v3.inm"

    manifest = nn.save_neural_asset(src_model, inm_path, page_align=True, extra_metadata={"robot": "microduck"})
    assert manifest["file_count"] == 5  # proj_f16, head.weight, head.bias, nf4_codebook_weights, obs_running_mean
    for item in manifest["files"]:
        assert item["codec"] == "store"
        assert item["alignment"] == 4096

    # Load through process-wide NeuralWeightRegistry and bind across 4 concurrent worlds
    asset_w0 = nn.load_neural_asset(inm_path, asset_key="guid-microduck-policy")
    asset_w1 = nn.load_neural_asset(inm_path, asset_key="guid-microduck-policy")
    assert asset_w0 is asset_w1
    assert asset_w0.header["metadata"]["robot"] == "microduck"

    world_models = [asset_w0.bind_shared_module(_HybridQuantPolicy, world_id=w, trainable=False) for w in range(4)]
    # Verify zero-copy shared backing buffer across worlds (no 4x weight duplication)
    p0 = world_models[0].head_f32.weight
    p3 = world_models[3].head_f32.weight
    assert np.shares_memory(p0.numpy(), p3.numpy())

    # Verify numerical & quantized fidelity across FP16, FP32, and NF4 buffers
    x_in = nn.Tensor(np.ones((2, 4), dtype=np.float32))
    np.testing.assert_allclose(world_models[0](x_in).numpy(), src_model(x_in).detach().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        world_models[2].nf4_codebook_weights.dequantize().numpy(),
        src_model.nf4_codebook_weights.dequantize().numpy(),
        rtol=1e-5,
        atol=1e-6,
    )

    # Also embed the .inm inside an outer Content.inxpkg and load via VFS without extracting
    outer_pkg = tmp_path / "GameContent.inxpkg"
    write_streaming_inxpack([("neural/microduck.inm", inm_path.read_bytes())], outer_pkg, page_align=True, force_store=True)
    vfs = VfsRegistry()
    vfs.mount_inxpack("pkg", outer_pkg, mmap=True)
    vfs_asset = nn.load_neural_asset("pkg/neural/microduck.inm", vfs=vfs)
    vfs_mod = vfs_asset.bind_shared_module(_HybridQuantPolicy, world_id=99)
    np.testing.assert_allclose(vfs_mod(x_in).numpy(), src_model(x_in).detach().numpy(), rtol=1e-5, atol=1e-6)

    # Save & restore an AdamW training checkpoint (.inm v3) with gradients & momentums
    train_net = nn.Sequential(nn.Linear(6, 12), nn.GELU(), nn.Linear(12, 2))
    opt = nn.optim.AdamW(train_net.parameters(), lr=3e-3, weight_decay=0.02)
    bx = nn.Tensor(np.random.randn(8, 6).astype(np.float32))
    by = nn.Tensor(np.zeros((8, 2), dtype=np.float32))
    for _ in range(3):
        opt.zero_grad()
        loss = F.mse_loss(train_net(bx), by)
        loss.backward()
        opt.step()

    ckpt_path = tmp_path / "train_ckpt_v3.inm"
    nn.save_neural_asset(train_net, ckpt_path, optimizer=opt)

    # Step original once more to get reference post-step weights
    opt.zero_grad()
    F.mse_loss(train_net(bx), by).backward()
    opt.step()
    expected_w0 = train_net[0].weight.detach().numpy().copy()

    # Restore into a fresh model + fresh AdamW and run the exact same 4th step -> identical results
    restored_net = nn.Sequential(nn.Linear(6, 12), nn.GELU(), nn.Linear(12, 2))
    restored_opt = nn.optim.AdamW(restored_net.parameters(), lr=3e-3, weight_decay=0.02)
    nn.load_neural_checkpoint(ckpt_path, restored_net, restored_opt)
    restored_opt.zero_grad()
    F.mse_loss(restored_net(bx), by).backward()
    restored_opt.step()
    np.testing.assert_allclose(restored_net[0].weight.detach().numpy(), expected_w0, rtol=1e-6, atol=1e-6)


def test_inm_fixed_graph_and_named_state_capabilities(tmp_path: Path) -> None:
    class Offset(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 2)
            self.register_buffer("offset", nn.tensor([[0.25, -0.75]]))

        def forward(self, x):
            return self.linear(x) + self.offset + nn.tensor([[2.0, 3.0]])

    source = Offset()
    batch = nn.tensor([[1.0, 2.0]])
    expected = source(batch).detach().numpy().copy()
    executable = tmp_path / "fixed.inm"
    state = tmp_path / "state.inm"
    nn.export(source, executable)
    loaded = nn.load(executable)
    np.testing.assert_allclose(loaded(batch).detach().numpy(), expected)
    copied = tmp_path / "fixed-again.inm"
    nn.export(loaded, copied)
    np.testing.assert_allclose(nn.load(copied)(batch).detach().numpy(), expected)
    asset = nn.load_neural_asset(executable)
    assert set(asset.tensor_names) == {"linear.weight", "linear.bias", "offset"}
    rebound = asset.bind_shared_module(Offset)
    np.testing.assert_allclose(rebound(batch).detach().numpy(), expected)
    nn.save_neural_asset(source, state)
    with pytest.raises(ValueError, match="named tensor state.*executable fixed graph"):
        nn.load(state)
    with pytest.raises(ValueError, match="checkpoint"):
        nn.load_neural_checkpoint(state, Offset())


def test_inm_shared_views_and_same_path_replacement(tmp_path: Path) -> None:
    import os
    from infernux import lib

    nn.clear_shared_neural_asset_cache()
    source = nn.Linear(2, 1)
    source.eval()
    path = tmp_path / "replace.inm"
    nn.save_neural_asset(source, path)
    original_stat = path.stat()
    native_first = lib._Infernux._neural_registry_load_or_get("direct-replace-policy", str(path), True)
    first = nn.load_neural_asset(path, asset_key="replace-policy")
    assert first.bind_shared_module(lambda: nn.Linear(2, 1)).training is False
    old = first.get_tensor("weight").numpy().copy()
    with pytest.raises(ValueError, match="read-only"):
        first.get_tensor("weight").copy_(nn.tensor([[42.0, 42.0]]))
    writable = first.get_tensor("weight", writable_copy=True)
    writable.copy_(nn.tensor([[42.0, 42.0]]))
    np.testing.assert_array_equal(first.get_tensor("weight").numpy(), old)
    source.weight.copy_(nn.tensor([[90.0, 90.0]]))
    nn.save_neural_asset(source, path)
    # A replacement may preserve mtime and size; the native bank must also
    # compare file identity/change time without relying on the Python cache.
    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    native_second = lib._Infernux._neural_registry_load_or_get("direct-replace-policy", str(path), True)
    assert native_second is not native_first
    np.testing.assert_array_equal(np.frombuffer(native_second.blob_memoryview("weight"), dtype=np.float32), [90.0, 90.0])
    second = nn.load_neural_asset(path, asset_key="replace-policy")
    assert second is not first
    assert nn.load_neural_asset(path, asset_key="replace-policy") is second
    np.testing.assert_array_equal(first.get_tensor("weight").numpy(), old)
    np.testing.assert_array_equal(second.get_tensor("weight").numpy(), [[90.0, 90.0]])


@pytest.mark.parametrize("axis", [1, -1])
def test_inm_per_channel_quantization_metadata_round_trip(tmp_path: Path, axis: int) -> None:
    source = nn.Module()
    quantized = nn.Tensor.from_float_quantized(
        np.array([[0.2, 2.0, 30.0], [-0.1, -1.0, -15.0]], dtype=np.float32),
        dtype=nn.int8, scheme="per_channel", axis=axis)
    source.register_buffer("quantized", quantized)
    path = tmp_path / "per-channel.inm"
    nn.save_neural_asset(source, path)
    restored = nn.load_neural_asset(path).get_tensor("quantized")
    assert restored._quant_spec.axis == axis
    assert restored._quant_spec.amax == quantized._quant_spec.amax
    np.testing.assert_array_equal(restored.dequantize().numpy(), quantized.dequantize().numpy())

    class QuantizedParameter(nn.Module):
        def __init__(self, magnitude: float = 1.0) -> None:
            super().__init__()
            self.weight = nn.Parameter(nn.Tensor.from_float_quantized(
                np.array([[0.2, 2.0, 30.0], [-0.1, -1.0, -15.0]], dtype=np.float32) * magnitude,
                dtype=nn.float8_e4m3fn, scheme="per_channel", axis=axis), requires_grad=False)

    source_param = QuantizedParameter()
    param_path = tmp_path / "fp8-parameter.inm"
    nn.save_neural_asset(source_param, param_path)
    bound = nn.load_neural_asset(param_path).bind_shared_module(lambda: QuantizedParameter(10.0))
    np.testing.assert_array_equal(bound.weight.dequantize().numpy(), source_param.weight.dequantize().numpy())
    copied = QuantizedParameter(10.0)
    copied.load_state_dict(source_param.state_dict())
    np.testing.assert_array_equal(copied.weight.dequantize().numpy(), source_param.weight.dequantize().numpy())


@pytest.mark.parametrize("kind", ["sgd", "adam", "adamw"])
def test_inm_checkpoint_restores_hyperparameters_and_update_state(tmp_path: Path, kind: str) -> None:
    source = nn.Linear(2, 1)
    factory = {"sgd": nn.optim.SGD, "adam": nn.optim.Adam, "adamw": nn.optim.AdamW}[kind]
    options = dict(momentum=0.7, weight_decay=0.03) if kind == "sgd" else dict(betas=(0.8, 0.95), eps=1e-6, weight_decay=0.03)
    optimizer = factory(source.parameters(), lr=0.123, **options)
    batch, target = nn.tensor([[1.0, 2.0]]), nn.tensor([[0.5]])

    def step(model, opt):
        opt.zero_grad()
        F.mse_loss(model(batch), target).backward()
        opt.step()

    step(source, optimizer)
    checkpoint = tmp_path / f"{kind}.inm"
    nn.save_neural_asset(source, checkpoint, optimizer=optimizer)
    restored = nn.Linear(2, 1)
    restored_opt = factory(restored.parameters(), lr=0.001)
    nn.load_neural_checkpoint(checkpoint, restored, restored_opt)
    assert restored_opt.param_groups[0]["lr"] == pytest.approx(0.123)
    assert restored_opt._committed_steps == optimizer._committed_steps
    for name, value in options.items():
        assert restored_opt.param_groups[0][name] == pytest.approx(value)
    step(source, optimizer)
    step(restored, restored_opt)
    for expected, actual in zip(source.parameters(), restored.parameters()):
        np.testing.assert_allclose(actual.detach().numpy(), expected.detach().numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("kind", ["sgd", "adam", "adamw"])
def test_fixed_checkpoint_restores_static_optimizer(tmp_path: Path, kind: str) -> None:
    model = nn.Linear(2, 1)
    factory = {"sgd": nn.optim.SGD, "adam": nn.optim.Adam, "adamw": nn.optim.AdamW}[kind]
    optimizer = factory(model.parameters(), lr=0.02)
    batch, target = nn.tensor([[1.0, 2.0]]), nn.tensor([[0.5]])
    F.mse_loss(model(batch), target).backward()
    optimizer.step()
    path = tmp_path / "static-checkpoint.inm"
    nn.save_checkpoint(model, optimizer, path)
    restored, restored_optimizer = nn.load_checkpoint(path)
    assert restored_optimizer._kind == kind
    assert restored_optimizer._committed_steps == optimizer._committed_steps
    for current_model, current_optimizer in ((model, optimizer), (restored, restored_optimizer)):
        current_optimizer.zero_grad()
        F.mse_loss(current_model(batch), target).backward()
        current_optimizer.step()
    for expected, actual in zip(model.parameters(), restored.parameters()):
        np.testing.assert_allclose(actual.detach().numpy(), expected.detach().numpy(), rtol=1e-6, atol=1e-6)


# Hot reload preserves state and invalidates dependent artifacts.


def test_epoch_hot_reload_module_grafting_undo_remap_gpu_auth_merkle_and_preload(tmp_path: Path, scene) -> None:
    clear_field_rename_chains()

    # Transfer model and optimizer state during reload.
    class _NetV1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Linear(4, 8)
            self.hidden = nn.Linear(8, 6)
            self.register_buffer("step_scale", nn.Tensor(np.array([2.0, 3.0], dtype=np.float32)))

    class _NetV2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Linear(4, 8)       # Reuse storage for unchanged shapes.
            self.hidden_wide = nn.Linear(8, 10)  # Preserve overlap for renamed, resized parameters.
            self.extra_head = nn.Linear(10, 2)   # Keep the initialization for newly added layers.
            self.register_buffer("step_scale", nn.Tensor(np.array([0.0, 0.0], dtype=np.float32)))

    v1 = _NetV1()
    opt_v1 = nn.optim.AdamW(v1.parameters(), lr=1e-2)
    inp = nn.Tensor(np.random.randn(5, 4).astype(np.float32))
    opt_v1.zero_grad()
    ((v1.hidden(F.relu(v1.stem(inp)))) ** 2).mean().backward()
    opt_v1.step()

    stem_w_before = v1.stem.weight
    hidden_w_before = v1.hidden.weight.detach().numpy().copy()
    st_hidden_before = opt_v1.get_param_state(v1.hidden.weight)
    assert st_hidden_before is not None
    hidden_m1_before = st_hidden_before["exp_avg"].copy()

    v2 = _NetV2()
    tx = EpochReloadTransaction()
    tx.stage_module_graft(
        v1,
        v2,
        old_optimizer=opt_v1,
        rename_map={"hidden.weight": "hidden_wide.weight", "hidden.bias": "hidden_wide.bias"},
    )

    # B. Plugin preload() deterministic unload & reload inside the same Epoch transaction
    lifecycle_log: list[str] = []
    plugin_v1 = PreloadPluginUnit(
        "physics_gizmo_plugin",
        preload_fn=lambda: (lifecycle_log.append("load_v1"), lambda: lifecycle_log.append("teardown_v1"))[1],
    )
    plugin_v1.load()
    plugin_v2 = PreloadPluginUnit(
        "physics_gizmo_plugin",
        preload_fn=lambda: (lifecycle_log.append("load_v2"), lambda: lifecycle_log.append("teardown_v2"))[1],
    )
    tx.stage_plugin_preload(plugin_v1, plugin_v2)

    # C. Transitive AST Merkle Hash IR Cache Invalidation
    helper_py = str(tmp_path / "math_helper.py")
    kernel_py = str(tmp_path / "turbulence_kernel.py")
    unrelated_py = str(tmp_path / "ui_helper.py")

    ir_reg = TransitiveIrCacheRegistry()
    invalidated_hits: list[str] = []
    ir_reg.register_kernel_invalidator(kernel_py, lambda p, h: invalidated_hits.append(p))
    ir_reg.register_kernel_invalidator(unrelated_py, lambda p, h: invalidated_hits.append(p))

    sources_t0 = {
        helper_py: "def curl_gain(x):\n    return x * 2.0\n",
        kernel_py: "from math_helper import curl_gain\ndef step(v):\n    return curl_gain(v)\n",
        unrelated_py: "def label():\n    return 'ok'\n",
    }
    deps = {kernel_py: [helper_py], helper_py: [], unrelated_py: []}
    assert ir_reg.update_and_invalidate(sources_t0, deps) == ()

    # Comment and whitespace edits leave the normalized AST hash unchanged.
    sources_t1 = dict(sources_t0, **{helper_py: "# Added doc comment\ndef curl_gain(x):\n    return x * 2.0\n"})
    assert ir_reg.update_and_invalidate(sources_t1, deps) == ()
    assert invalidated_hits == []

    # An edited dependency invalidates the kernel that imports it.
    sources_t2 = dict(sources_t0, **{helper_py: "def curl_gain(x):\n    return x * 3.5\n"})
    changed_ir = ir_reg.update_and_invalidate(sources_t2, deps)
    assert len(changed_ir) == 2
    assert invalidated_hits == [ir_reg._norm(kernel_py)]

    # D. GPU_AUTH column migration & Live Undo History Field-Rename Remapping
    class _DroneController(inx.InxComponent):
        move_speed: Annotated[float, inx.formerly_serialized_as("speed")] = 5.0

    gpu_sim_col = nn.Tensor(np.array([10.0, 20.0, 30.0], dtype=np.float32))
    mark_column_gpu_authoritative(_DroneController, "speed", gpu_sim_col)
    tx.stage_field_renames(_DroneController, {"speed": "move_speed"})

    epoch_id = tx.commit()
    assert epoch_id >= 1

    # Check preload order: v1 unloaded before v2 loaded
    assert lifecycle_log == ["load_v1", "teardown_v1", "load_v2"]

    # Check Module & Optimizer grafting results:
    rep = tx.graft_reports[0]
    assert "stem.weight" in rep.zero_copy_transferred
    assert v2.stem.weight is not stem_w_before
    assert np.shares_memory(v2.stem.weight.numpy(), stem_w_before.numpy())
    assert "hidden_wide.weight" in rep.sliced_resized
    # First 6 rows of widened (10, 8) weight & AdamW exp_avg match v1's (6, 8) slice
    np.testing.assert_allclose(v2.hidden_wide.weight.detach().numpy()[:6, :], hidden_w_before, rtol=1e-6)
    st_hidden_after = opt_v1.get_param_state(v2.hidden_wide.weight)
    assert st_hidden_after is not None
    np.testing.assert_allclose(
        st_hidden_after["exp_avg"][:6, :],
        hidden_m1_before,
        rtol=1e-6,
    )
    np.testing.assert_allclose(v2.step_scale.numpy(), np.array([2.0, 3.0], dtype=np.float32))

    # Move the GPU column binding to the new field name.
    assert get_gpu_authoritative_column(_DroneController, "speed") is None
    assert get_gpu_authoritative_column(_DroneController, "move_speed") is gpu_sim_col
    clear_column_gpu_authoritative(_DroneController)

    # Check UndoManager Ctrl+Z / Ctrl+Y remapping across field rename `speed -> move_speed`
    drone = scene.create_game_object("Reload Undo target").add_component(_DroneController)
    drone.move_speed = 15.0
    # Construct a historical Undo command recorded before the field was renamed from `speed` -> `move_speed`
    undo_mgr = UndoManager()
    cmd_delta = ComponentFieldDeltaCommand(
        drone,
        "speed",  # Old historical field name
        5.0,
        15.0,
        field_kind="python_field",
    )
    cmd_delta._comp_type_name = "_DroneController"
    undo_mgr.record(cmd_delta)
    assert math_close(drone.move_speed, 15.0)

    undo_mgr.undo()
    assert math_close(drone.move_speed, 5.0)  # Reverted `move_speed` via renamed `speed` history

    undo_mgr.redo()
    assert math_close(drone.move_speed, 15.0)

    # Also verify SetPropertyCommand rename resolution
    cmd_prop = SetPropertyCommand(drone, "speed", 15.0, 22.5)
    undo_mgr.execute(cmd_prop)
    assert math_close(drone.move_speed, 22.5)
    undo_mgr.undo()
    assert math_close(drone.move_speed, 15.0)


def test_epoch_failed_unload_restores_previous_preload() -> None:
    active = set()

    def fail_after_releasing_old():
        active.remove("old")
        raise RuntimeError("teardown failed")

    old = PreloadPluginUnit("old", lambda: active.add("old"), fail_after_releasing_old)
    new = PreloadPluginUnit("new", lambda: active.add("new"))
    old.load()
    tx = EpochReloadTransaction()
    tx.stage_plugin_preload(old, new)

    with pytest.raises(RuntimeError, match="teardown failed"):
        tx.commit()
    assert active == {"old"}
    assert old._active and not new._active


def test_epoch_graft_rollback_preserves_bound_models_and_optimizer_groups(tmp_path: Path) -> None:
    from infernux.engine.reload.epoch_transaction import IR_CACHE_REGISTRY

    old, new = nn.Linear(2, 1), nn.Linear(2, 1)
    x = nn.tensor([[2.0, 3.0]])
    old_out, new_out = old(x).numpy().copy(), new(x).numpy().copy()
    old_params, new_params = tuple(old.parameters()), tuple(new.parameters())
    opt = nn.optim.SGD([{"params": [old.weight], "lr": 0.1}, {"params": [old.bias], "lr": 0.01}])

    def fail_invalidation(_path, _digest):
        assert opt.param_groups[0]["params"] == [new.weight]
        assert opt.param_groups[1]["params"] == [new.bias]
        np.testing.assert_array_equal(new(x).numpy(), old_out)
        raise RuntimeError("migration rejected")

    source = str(tmp_path / "migration.py")
    IR_CACHE_REGISTRY.update_and_invalidate({source: "version = 1"}, {})
    IR_CACHE_REGISTRY.register_kernel_invalidator(source, fail_invalidation)
    tx = EpochReloadTransaction()
    tx.stage_module_graft(old, new, old_optimizer=opt)
    tx.stage_source_closure({source: "version = 2"}, {})
    try:
        with pytest.raises(RuntimeError, match="migration rejected"):
            tx.commit()
        assert tuple(old.parameters()) == old_params
        assert tuple(new.parameters()) == new_params
        assert opt.param_groups[0]["params"] == [old.weight]
        assert opt.param_groups[1]["params"] == [old.bias]
        np.testing.assert_array_equal(old(x).numpy(), old_out)
        np.testing.assert_array_equal(new(x).numpy(), new_out)
    finally:
        IR_CACHE_REGISTRY.clear_invalidators(source)


def math_close(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= 1e-5
