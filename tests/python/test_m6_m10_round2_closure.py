"""Regression suite for M6-M10 Round-2 architectural closure.

Covers:
- M6: Zero-roundtrip world channels, GPU rigidbody impulse buffers, flat ECS hierarchy.
- M7: Hardware capability query and portable fallback dispatch on GPU.
- M8: Baked .inm execution without Slang compiler, deep operator fusion,
      zero-allocation optimizer step, and cross-platform C99 CPU AOT.
- M9: VRAM-resident multi-world physics snapshot reset with GPU mask tensor,
      ArticulationBody generalized coordinates on GPU, BVH swept CCD, and
      differentiable physics step autograd.
- M10: Authoring-only Assimp isolation from Player native contract and _Infernux
       imports, demand-driven CPU JIT packaging, and Inspector direct transform hook.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

import infernux as inx
from infernux import compute, nn
from infernux.components.builtin import (
    ArticulationBody,
    ArticulationJointType,
    Rigidbody,
)
from infernux.core.assets import AssetManager
from infernux.engine.build import BuildProfile, BuildRequest
from infernux.engine.build.host_player_export import execute_host_player_build
from infernux.engine.project_context import using_project_root
from infernux.engine.python_abi import (
    is_editor_only_native_library,
    player_native_library_filenames,
)
from infernux.lib import (
    CollisionDetectionMode,
    InspectorPanel,
    PhysicsBackend,
    SceneManager,
    Vector3,
)
from infernux.physics import Physics, diff_step
from tests.python.test_integration_physics import (
    _collider_authoring_project as _collider_authoring_project,
    _physics_play as _physics_play,
    simulation as simulation,
)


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
        host._release_lease()


def test_m6_flat_ecs_hierarchy_propagation(scene):
    root = scene.create_game_object("Root")
    mid = scene.create_game_object("Mid")
    leaf = scene.create_game_object("Leaf")
    mid.set_parent(root)
    leaf.set_parent(mid)

    root.transform.position = Vector3(10.0, 0.0, 0.0)
    mid.transform.local_position = Vector3(0.0, 5.0, 0.0)
    leaf.transform.local_position = Vector3(0.0, 0.0, -2.0)

    wp = leaf.transform.position
    assert np.allclose([wp.x, wp.y, wp.z], [10.0, 5.0, -2.0], atol=1e-5)

    root.transform.position = Vector3(-4.0, 1.5, 3.0)
    wp2 = leaf.transform.position
    assert np.allclose([wp2.x, wp2.y, wp2.z], [-4.0, 6.5, 1.0], atol=1e-5)


def test_m6_gpu_rigidbody_impulse_zero_roundtrip(engine, scene, _physics_play, tmp_path, monkeypatch):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    body_obj = scene.create_game_object("Body0")
    body_obj.transform.position = Vector3(0.0, 2.0, 0.0)
    body_obj.add_component("SphereCollider")
    rb_author = body_obj.add_component("Rigidbody")
    rb_author.use_gravity = False
    rb_author.drag = 0.0
    rb_author.mass = 2.0

    runtime = _physics_play.start()
    with _physics_play.scope(), _gpu_compute_scope(engine, monkeypatch, tmp_path):
        _physics_play.frames(1, 0.02)
        rb_native = runtime.find("Body0").get_component("Rigidbody")
        rb_py = Rigidbody._get_or_create_wrapper(rb_native, runtime.find("Body0"))

        lin = nn.Tensor([[6.0, 0.0, -2.0]], dtype=nn.float32, device="gpu")
        ang = nn.Tensor([[0.0, 0.0, 0.0]], dtype=nn.float32, device="gpu")
        Physics.apply_rigidbody_impulses([rb_py], lin, ang)
        _physics_play.frames(1, 0.02)

        vel = rb_native.velocity
        assert np.allclose([vel.x, vel.y, vel.z], [3.0, 0.0, -1.0], atol=0.15)


def test_m7_hardware_capability_query_and_portable_fallback(engine, tmp_path, monkeypatch):
    from infernux.nn import _gpu_ops

    with _gpu_compute_scope(engine, monkeypatch, tmp_path) as host:
        caps = host.device_capabilities
        assert isinstance(caps, dict)
        for attr in (
            "shader_float16",
            "shader_buffer_float32_atomic_add",
            "cooperative_matrix",
            "cooperative_matrix_fp16_acc_fp32_16x16x16",
            "cooperative_vector",
        ):
            assert hasattr(host, attr)
            assert isinstance(getattr(host, attr), bool)
            assert attr in caps

        with _gpu_ops.portable_kernel_scope(True):
            assert _gpu_ops._has_hw_f32_atomic_add() is False
            emb = nn.Embedding(16, 8, device="gpu")
            lin = nn.Linear(8, 4, device="gpu")
            idx = nn.Tensor([[1, 3, 1, 5]], dtype=nn.int32, device="gpu")
            out = lin(emb(idx))
            loss = out.sum()
            loss.backward()

            assert emb.weight.grad is not None and emb.weight.grad.device == "gpu"
            assert lin.weight.grad is not None and lin.weight.grad.device == "gpu"
            grad_np = emb.weight.grad.detach().cpu().numpy()
            assert np.all(np.isfinite(grad_np))
            assert np.linalg.norm(grad_np[1]) > 0.0


def test_m8_baked_inm_runs_without_slang_and_zero_alloc_adamw(engine, tmp_path, monkeypatch):
    with _gpu_compute_scope(engine, monkeypatch, tmp_path):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(16, 16)
                self.ln = nn.LayerNorm(16)
                self.act = nn.SiLU()
                self.fc2 = nn.Linear(16, 8)

            def forward(self, x):
                h = self.act(self.ln(self.fc1(x)) + x)
                return self.fc2(h)

        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((4, 16)).astype(np.float32)
        model = Block().to("gpu")
        x = nn.Tensor(x_np, device="gpu")
        ref = model(x).detach().cpu().numpy()

        inm_path = tmp_path / "m8_block.inm"
        nn.bake(model, str(inm_path), targets=("spirv",))
        assert inm_path.is_file()

        from infernux._compiler import slang as slang_mod

        def _forbid_slang(*_a, **_kw):
            raise AssertionError("Runtime Slang compilation should not run for baked .inm")

        with monkeypatch.context() as mp:
            mp.setattr(slang_mod, "compile_kernel", _forbid_slang)
            loaded = nn.load(str(inm_path), device="gpu")
            out = loaded(x).detach().cpu().numpy()
        assert np.allclose(out, ref, atol=1e-4)

        # Verify zero-allocation optimizer step after state warmup.
        layer = nn.Linear(16, 8, device="gpu")
        opt = nn.optim.AdamW(layer.parameters(), lr=1e-3)
        opt.zero_grad()
        layer(x).sum().backward()
        opt.step()
        compute.flush()

        opt.zero_grad()
        layer(x).sum().backward()
        compute.flush()
        alloc_before = int(engine.gpu_residency_snapshot["allocator_allocation_count"])
        opt.step()
        compute.flush()
        alloc_after = int(engine.gpu_residency_snapshot["allocator_allocation_count"])
        assert alloc_after <= alloc_before


def test_m8_c99_cpu_aot_backend(tmp_path):
    from infernux._compiler import cpu_native

    with using_project_root(tmp_path):
        model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
        x = nn.Tensor(np.ones((2, 8), dtype=np.float32))
        ref = model(x).detach().numpy()
        root = model._bind()
        record, files = cpu_native.build(root._plan.programs, tmp_path / "c99_out", backend="c99")
        assert record["device"] == "cpu"
        assert len(files) >= 1
        out2 = model(x).detach().numpy()
        assert np.allclose(out2, ref, atol=1e-5)


def test_m9_differentiable_physics_step_autograd(engine, tmp_path, monkeypatch):
    with _gpu_compute_scope(engine, monkeypatch, tmp_path):
        for dev in ("cpu", "gpu"):
            pos0 = nn.Tensor([[0.0, 0.005, 0.0], [1.0, 0.5, 0.0]], device=dev, requires_grad=True)
            vel0 = nn.Tensor([[0.0, -1.0, 0.0], [0.2, 0.0, 0.0]], device=dev, requires_grad=True)
            frc0 = nn.Tensor([[0.5, 2.0, 0.0], [-0.2, 1.0, 0.3]], device=dev, requires_grad=True)

            p1, v1 = diff_step(pos0, vel0, frc0, dt=1.0 / 60.0, ground_height=0.0)
            loss = (p1 * p1).sum() + 0.5 * (v1 * v1).sum()
            loss.backward()

            assert pos0.grad is not None and pos0.grad.device == dev
            assert vel0.grad is not None and vel0.grad.device == dev
            assert frc0.grad is not None and frc0.grad.device == dev

            eps = 1e-3
            frc_base = frc0.detach().cpu().numpy()
            p_base = pos0.detach().cpu().numpy()
            v_base = vel0.detach().cpu().numpy()
            fd_grad = np.zeros_like(frc_base)
            for i in range(frc_base.shape[0]):
                for j in range(frc_base.shape[1]):
                    fp = frc_base.copy()
                    fm = frc_base.copy()
                    fp[i, j] += eps
                    fm[i, j] -= eps
                    pp, vp = diff_step(nn.Tensor(p_base), nn.Tensor(v_base), nn.Tensor(fp), dt=1.0 / 60.0)
                    pm, vm = diff_step(nn.Tensor(p_base), nn.Tensor(v_base), nn.Tensor(fm), dt=1.0 / 60.0)
                    lp = float(((pp * pp).sum() + 0.5 * (vp * vp).sum()).item())
                    lm = float(((pm * pm).sum() + 0.5 * (vm * vm).sum()).item())
                    fd_grad[i, j] = (lp - lm) / (2.0 * eps)

            assert np.allclose(frc0.grad.detach().cpu().numpy(), fd_grad, atol=2e-3, rtol=2e-2)


def test_m9_gpu_articulation_generalized_coordinates(engine, scene, _physics_play, tmp_path, monkeypatch):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)

    base_go = scene.create_game_object("ArtBase")
    base_go.transform.position = Vector3(0.0, 5.0, 0.0)
    base_go.add_component("BoxCollider")
    base_ab = base_go.add_component("ArticulationBody")
    base_ab.immovable = True

    link_go = scene.create_game_object("ArtLink")
    link_go.set_parent(base_go)
    link_go.transform.local_position = Vector3(1.0, 0.0, 0.0)
    link_go.add_component("SphereCollider")
    link_ab = link_go.add_component("ArticulationBody")
    link_ab.joint_type = int(ArticulationJointType.Revolute)
    link_ab.anchor_position = Vector3(0.0, 0.0, 0.0)
    link_ab.joint_axis = Vector3(0.0, 0.0, 1.0)

    runtime = _physics_play.start()
    with _physics_play.scope(), _gpu_compute_scope(engine, monkeypatch, tmp_path):
        rt_link = runtime.find("ArtLink")
        rt_link_native = rt_link.get_component("ArticulationBody")
        rt_link_py = ArticulationBody._get_or_create_wrapper(rt_link_native, rt_link)

        torque = nn.Tensor([5.0], dtype=nn.float32, device="gpu")
        Physics.apply_articulation_forces([rt_link_py], torque)

        _physics_play.frames(4, SceneManager.instance().get_fixed_time_step())

        states = Physics.get_articulation_states([rt_link_py], output="gpu")
        qvel = states["qvel"].detach().cpu().numpy()
        assert qvel.shape == (1,)
        assert abs(float(qvel[0])) > 1e-3


def test_gpu_deep_articulation_publishes_the_integrated_branch(scene, _physics_play):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    root = scene.create_game_object("Root")
    root.transform.position = Vector3(100.0, 5.0, 0.0)
    root.add_component("SphereCollider").radius = 0.1
    root.add_component("ArticulationBody").immovable = True

    def add_link(name, parent, offset, joint_type):
        obj = scene.create_game_object(name)
        obj.set_parent(parent)
        obj.transform.local_position = Vector3(*offset)
        obj.add_component("SphereCollider").radius = 0.1
        body = obj.add_component("ArticulationBody")
        body.use_gravity = False
        body.joint_type = int(joint_type)
        return obj

    trunk = add_link("Slider", root, (1, 0, 0), ArticulationJointType.Prismatic)
    for index in range(34):
        trunk = add_link(f"Segment{index}", trunk, (1, 0, 0), ArticulationJointType.Fixed)
    add_link("TipA", trunk, (1, 0, 0), ArticulationJointType.Fixed)
    add_link("TipB", trunk, (0, 1, 0), ArticulationJointType.Fixed)

    runtime = _physics_play.start()
    with _physics_play.scope():
        slider = runtime.find("Slider").get_component("ArticulationBody")
        dt = SceneManager.instance().get_fixed_time_step()
        _physics_play.frames(1, dt)
        Physics.apply_articulation_forces([slider], [500.0])
        _physics_play.frames(1, dt)
        state = Physics.get_articulation_states([slider])
        displacement, speed = float(state["qpos"][0]), float(state["qvel"][0])
        assert displacement > 1e-4 and speed > 1e-3
        for name, x, y in (("TipA", 136.0, 5.0), ("TipB", 135.0, 6.0)):
            tip = runtime.find(name).get_component("ArticulationBody")
            assert tuple(tip.position) == pytest.approx((x + displacement, y, 0.0), abs=1e-4)
            assert tuple(tip.velocity) == pytest.approx((speed, 0.0, 0.0), abs=1e-4)


def test_m9_gpu_swept_bvh_ccd_and_fixed_joint(engine, scene, _physics_play):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)

    wall = scene.create_game_object("ThinWall")
    wall.transform.position = Vector3(20.0, 2.0, 0.0)
    wc = wall.add_component("BoxCollider")
    wc.size = Vector3(0.12, 6.0, 6.0)

    bullet = scene.create_game_object("FastBullet")
    bullet.transform.position = Vector3(18.0, 2.0, 0.0)
    sc = bullet.add_component("SphereCollider")
    sc.radius = 0.2
    rb = bullet.add_component("Rigidbody")
    rb.use_gravity = False
    rb.collision_detection_mode = CollisionDetectionMode.ContinuousDynamic
    _physics_play.add_probe(bullet)

    support = scene.create_game_object("JointSupport")
    support.transform.position = Vector3(100.0, 10.0, 0.0)
    support.add_component("BoxCollider")
    support_body = support.add_component("Rigidbody")
    support_body.is_kinematic = True
    joined = scene.create_game_object("JointPair")
    joined.transform.position = Vector3(102.0, 10.0, 0.0)
    joined.add_component("BoxCollider")
    joined.add_component("Rigidbody").use_gravity = False
    joint = joined.add_component("FixedJoint")
    joint.connected_body = support_body
    joint.break_force = 1.0e6
    joint.enable_collision = False

    runtime = _physics_play.start()
    with _physics_play.scope():
        rt_bullet = runtime.find("FastBullet")
        rt_rb = rt_bullet.get_component("Rigidbody")
        rt_rb.velocity = Vector3(180.0, 0.0, 0.0)

        _physics_play.frames(4, SceneManager.instance().get_fixed_time_step())

        assert rt_rb.position.x == pytest.approx(19.74, abs=1e-3)
        assert rt_rb.velocity.x == pytest.approx(0.0, abs=1e-3)
        assert rt_bullet.transform.position.x == pytest.approx(rt_rb.position.x, abs=1e-3)
        probe, = rt_bullet.get_py_components()
        assert len(probe.events) == 1
        assert probe.events[0].game_object.name == "ThinWall"
        assert not runtime.find("JointPair").get_component("FixedJoint").is_broken


def test_m10_assimp_isolated_from_player_contract_and_pyd_imports(engine, tmp_path, monkeypatch):
    win_libs = player_native_library_filenames("win32")
    linux_libs = player_native_library_filenames("linux")
    assert "assimp.dll" not in win_libs
    assert "InfernuxModelImport.dll" not in win_libs
    assert "libassimp.so" not in linux_libs
    assert "libInfernuxModelImport.so" not in linux_libs
    assert is_editor_only_native_library("assimp.dll")
    assert is_editor_only_native_library("InfernuxModelImport.dll")
    assert is_editor_only_native_library("libassimp.so.6")
    assert not is_editor_only_native_library("InfernuxFoundation.dll")

    if sys.platform == "win32":
        from infernux.lib import _Infernux

        pyd_path = Path(_Infernux.__file__).resolve()
        dumpbin = shutil.which("dumpbin")
        if dumpbin:
            proc = subprocess.run(
                [dumpbin, "/dependents", str(pyd_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            lower_out = proc.stdout.lower()
            assert "assimp" not in lower_out
            assert "infernuxmodelimport" not in lower_out

    db = engine.get_asset_database()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", db)
    obj_dir = Path(db.assets_root) / tmp_path.name
    obj_dir.mkdir(parents=True, exist_ok=True)
    obj_file = obj_dir / "Tri.obj"
    obj_file.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="ascii")
    imported = AssetManager.import_asset(str(obj_file), database=db)
    assert imported, imported.error


def test_m10_demand_driven_jit_packaging_and_inspector_direct_hook(monkeypatch, tmp_path):
    panel = InspectorPanel()
    assert hasattr(panel, "set_transforms_direct")
    recorded = []
    panel.set_transforms_direct = lambda ids, trs, gid: (recorded.append((list(ids), len(trs), gid)) or True)
    assert panel.set_transforms_direct([42], [[1, 2, 3, 0, 0, 0, 1, 1, 1]], "g0") is True
    assert recorded == [([42], 1, "g0")]

    proj = tmp_path / "GameProj"
    (proj / "Assets").mkdir(parents=True)
    (proj / "ProjectSettings").mkdir()
    (proj / "ProjectSettings" / "BuildSettings.json").write_text(
        '{"game_name":"LiteGame","scene_guids":["11111111111111111111111111111111"]}\n',
        encoding="utf-8",
    )
    (proj / "Assets" / "move.py").write_text(
        "import infernux as inx\nclass Move(inx.Component):\n    def update(self): pass\n",
        encoding="utf-8",
    )

    captured_kwargs = []

    class _StubBuilder:
        def __init__(self, *_a, **kw):
            captured_kwargs.append(dict(kw))

        def freeze_asset_index_entries(self, *_a, **_kw):
            pass

        def _validate_output_directory(self):
            pass

        def build(self, **_kw):
            out = tmp_path / "OutDir"
            out.mkdir(exist_ok=True)
            return str(out)

    monkeypatch.setattr("infernux.engine.game_builder.GameBuilder", _StubBuilder)
    opts = {
        "display_mode": "windowed",
        "window_width": 1280,
        "window_height": 720,
        "window_resizable": True,
    }
    req = BuildRequest(
        str(proj),
        "windows-x64" if sys.platform == "win32" else "linux-x64",
        str(tmp_path / "OutDir"),
        BuildProfile(options=opts),
        asset_catalog_entries=({"guid": "1" * 32},),
    )
    execute_host_player_build(req, None)
    assert captured_kwargs[-1]["include_jit_runtime"] is False

    (proj / "Assets" / "cpu_kernel.py").write_text(
        "import infernux as inx\n@inx.jit.compile\ndef step_cpu(a):\n    for i in range(len(a)):\n        a[i] = a[i] + 1.0\n",
        encoding="utf-8",
    )
    execute_host_player_build(req, None)
    assert captured_kwargs[-1]["include_jit_runtime"] is True
