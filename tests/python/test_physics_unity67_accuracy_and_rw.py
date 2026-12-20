"""Unity 6.7 physics accuracy, stability, determinism, and 3-mode R/W verification suite.

Covers Master Plan Sections 2, 4.1 (Game Physics), 4.2 (Embodied AI / Articulated Robotics),
and 5.3 (Three Forms of Physics Read/Write: ``inx.buffer`` + INM ``nn.Tensor``,
``numpy.ndarray``, and standalone component properties).
"""

from __future__ import annotations

from contextlib import closing
import math
import time

import numpy as np
import pytest

from infernux import batch_read, batch_write, compute
from infernux.components.builtin import RigidbodyConstraints
from infernux.core.material import Material
from infernux.core.physic_material import PhysicMaterial
from infernux.execution import ExecutionScope
from infernux.lib import (
    CollisionDetectionMode,
    ForceMode,
    PhysicsBackend,
    PhysicsMaterialCombine,
    SceneManager,
    Vector3,
    _Infernux,
    quatf as Quaternion,
)
from infernux.physics import Physics
from infernux.renderstack.render_stack_pipeline import RenderStackPipeline
from infernux.world import WorldManager
from tests.python.test_play_enter_recovery import authoring_project, complete_transition

HINGE_FIELDS = ("current_angle", "current_angular_velocity")

def _enter_play_single_world(state, backend: PhysicsBackend):
    for index in range(int(state.native.scene_count) - 1, -1, -1):
        resident = state.native.get_scene_at(index)
        if resident is not state.scene:
            state.native.unload_scene(resident)
    state.host._engine.set_render_pipeline(RenderStackPipeline())
    state.scene._set_authoring_physics_backend(backend)
    assert state.scene.physics_backend == backend
    state.path.write_text(state.scene.serialize_asset(), encoding="utf-8")
    assert state.manager._asset_database.import_asset(str(state.path)).succeeded
    state.manager.initial_world_count = 1
    assert state.manager.enter_play_mode()
    complete_transition(state)
    assert state.manager.is_playing
    worlds = WorldManager.get_worlds()
    assert len(worlds) == 1 and worlds[0].is_ready
    world = worlds[0]
    with _Infernux._RuntimeWorldScope(world.id):
        SceneManager.instance().set_fixed_time_step(0.02)
    assert state.manager.pause()
    return world


def _step_world(state, substeps: int = 1, *, delta_time: float = 0.02):
    for _ in range(substeps):
        target = state.manager.step_sequence + 1
        assert state.manager.step_fixed(delta_time)
        # Software Vulkan can compile a joint-specific pipeline on its first step.
        deadline = time.monotonic() + (360 if state.scene.physics_backend == PhysicsBackend.GPU else 30)
        while state.manager.step_sequence < target:
            assert time.monotonic() < deadline, "Paused fixed step did not complete"
            state.host.tick(0.0)


def _add_ground(scene, *, friction: float = 0.6, bounciness: float = 0.0):
    ground = scene.create_game_object("Ground")
    ground.transform.position = Vector3(0.0, -0.5, 0.0)
    col = ground.add_component("BoxCollider")
    col.size = Vector3(120.0, 1.0, 120.0)
    mat = PhysicMaterial()
    mat.dynamic_friction = friction
    mat.static_friction = friction
    mat.bounciness = bounciness
    mat.friction_combine = PhysicsMaterialCombine.Average
    mat.bounce_combine = PhysicsMaterialCombine.Average
    col.material = mat
    return ground


# Section 4.1: Game Physics Accuracy & Stability (CPU & GPU)


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_10_box_stack_and_20_layer_pyramid_stability(authoring_project, backend):
    """A 10-box stack and a 20-layer pyramid settle, then wake on impulse."""
    state = authoring_project
    _add_ground(state.scene, friction=0.6, bounciness=0.0)

    # 10-box vertical column at z = -6
    for i in range(10):
        box = state.scene.create_game_object(f"Stack_{i:02d}")
        box.transform.position = Vector3(0.0, 0.5 + i * 1.0, -6.0)
        rb = box.add_component("Rigidbody")
        rb.mass = 1.0
        col = box.add_component("BoxCollider")
        col.size = Vector3(1.2, 1.0, 1.2)

    # 20-layer 2D running-bond masonry pyramid (210 dynamic boxes) at z = +6
    pyr_names = []
    brick_w = 1.6
    brick_pitch = 1.602
    for layer in range(20):
        count = 20 - layer
        x0 = -0.5 * (count - 1) * brick_pitch
        y = 0.5 + layer * 1.0
        for k in range(count):
            nm = f"Pyr_{layer:02d}_{k:02d}"
            pyr_names.append(nm)
            pbox = state.scene.create_game_object(nm)
            pbox.transform.position = Vector3(x0 + k * brick_pitch, y, 6.0)
            prb = pbox.add_component("Rigidbody")
            prb.mass = 1.0
            pcol = pbox.add_component("BoxCollider")
            pcol.size = Vector3(brick_w, 1.0, 1.4)

    world = _enter_play_single_world(state, backend)
    _step_world(state, substeps=450)

    with _Infernux._RuntimeWorldScope(world.id):
        active_scene = world.get_active_scene()
        stack_bodies = [active_scene.find(f"Stack_{i:02d}").get_component("Rigidbody") for i in range(10)]
        apex_body = active_scene.find("Pyr_19_00").get_component("Rigidbody")
        snap = Physics.get_rigidbody_states(stack_bodies + [apex_body], fields=("position", "linear_velocity"))
        top_stack_y = float(snap["position"][9, 1])
        apex_y = float(snap["position"][10, 1])
        assert abs(top_stack_y - 9.5) < 0.06, f"10-box stack top height drifted on {backend}: {top_stack_y}"
        assert apex_y > 18.8, f"20-layer pyramid collapsed on {backend}: apex_y={apex_y}"
        # Unity 6.7 sleepThreshold = 0.005 J/kg -> v = sqrt(2 * 0.005) = 0.10 m/s
        max_lin = float(np.max(np.linalg.norm(snap["linear_velocity"], axis=1)))
        assert max_lin < 0.10, f"Stack/pyramid failed to settle below Unity 6.7 sleep energy on {backend}: max_lin={max_lin}"

        # Dynamic write to bottom box wakes sleeping stack immediately
        stack_bodies[0].add_force(Vector3(6.0, 0.0, 0.0), ForceMode.Impulse)

    _step_world(state, substeps=5)
    with _Infernux._RuntimeWorldScope(world.id):
        snap_after = Physics.get_rigidbody_states([stack_bodies[0]], fields=("position",))
        assert abs(float(snap_after["position"][0, 0])) > 0.01, f"Bottom box did not wake on {backend}"


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_depenetration_velocity_cap_unity67(authoring_project, backend):
    """50% overlapping 1m cubes separate without exceeding Unity 6.7's 10.0 m/s depenetration cap."""
    state = authoring_project
    _add_ground(state.scene)
    for i, x in enumerate((-0.25, 0.25)):
        box = state.scene.create_game_object(f"Overlap_{i}")
        box.transform.position = Vector3(x, 0.5, 0.0)
        rb = box.add_component("Rigidbody")
        rb.mass = 1.0
        col = box.add_component("BoxCollider")
        col.size = Vector3(1.0, 1.0, 1.0)

    world = _enter_play_single_world(state, backend)
    _step_world(state, substeps=1)

    with _Infernux._RuntimeWorldScope(world.id):
        sc = world.get_active_scene()
        b0 = sc.find("Overlap_0").get_component("Rigidbody")
        b1 = sc.find("Overlap_1").get_component("Rigidbody")
        snap = Physics.get_rigidbody_states([b0, b1], fields=("linear_velocity",))
        speeds = np.linalg.norm(snap["linear_velocity"], axis=1)
        assert float(np.max(speeds)) <= 10.5, f"Depenetration speed exceeded 10 m/s cap on {backend}: {speeds}"


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_coulomb_friction_ramp_30deg_hold_32deg_slide(authoring_project, backend):
    """mu = 0.6 (critical angle atan(0.6) = 30.96 deg): holds on 30 deg ramp, slides on 32 deg ramp."""
    state = authoring_project
    for name, deg, z_pos in (("Hold30", 30.0, -3.0), ("Slide32", 32.0, 3.0)):
        rad = math.radians(deg)
        ramp = state.scene.create_game_object(f"Ramp_{name}")
        ramp.transform.position = Vector3(0.0, 1.0, z_pos)
        ramp.transform.rotation = Quaternion(0.0, 0.0, -math.sin(rad * 0.5), math.cos(rad * 0.5))
        rcol = ramp.add_component("BoxCollider")
        rcol.size = Vector3(12.0, 0.4, 2.0)
        rmat = PhysicMaterial()
        rmat.static_friction = 0.6
        rmat.dynamic_friction = 0.6
        rmat.bounciness = 0.0
        rcol.material = rmat

        bx = 0.45 * math.sin(rad)
        by = 1.0 + 0.45 * math.cos(rad)
        box = state.scene.create_game_object(f"Box_{name}")
        box.transform.position = Vector3(bx, by, z_pos)
        box.transform.rotation = Quaternion(0.0, 0.0, -math.sin(rad * 0.5), math.cos(rad * 0.5))
        rb = box.add_component("Rigidbody")
        rb.mass = 1.0
        bcol = box.add_component("BoxCollider")
        bcol.size = Vector3(0.5, 0.5, 0.5)
        bcol.material = rmat

    world = _enter_play_single_world(state, backend)
    with _Infernux._RuntimeWorldScope(world.id):
        sc = world.get_active_scene()
        b_hold = sc.find("Box_Hold30").get_component("Rigidbody")
        b_slide = sc.find("Box_Slide32").get_component("Rigidbody")
        p0 = Physics.get_rigidbody_states([b_hold, b_slide], fields=("position",))["position"].copy()

    _step_world(state, substeps=100)

    with _Infernux._RuntimeWorldScope(world.id):
        p1 = Physics.get_rigidbody_states([b_hold, b_slide], fields=("position",))["position"]
        disp_hold = float(np.linalg.norm(p1[0] - p0[0]))
        disp_slide = float(np.linalg.norm(p1[1] - p0[1]))
        assert disp_hold < 0.025, f"Box slipped on 30-deg ramp (mu=0.6) on {backend}: {disp_hold:.4f} m"
        assert disp_slide > 0.12, f"Box failed to slide on 32-deg ramp (mu=0.6) on {backend}: {disp_slide:.4f} m"


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_restitution_and_bounce_threshold_unity67(authoring_project, backend):
    """e = 0.8 sphere: rebounds to ~h*e^2 when v_impact > 2 m/s, does not bounce when v_impact < 2 m/s."""
    state = authoring_project
    _add_ground(state.scene, friction=0.4, bounciness=0.8)

    mat = PhysicMaterial()
    mat.static_friction = 0.4
    mat.dynamic_friction = 0.4
    mat.bounciness = 0.8
    mat.bounce_combine = PhysicsMaterialCombine.Average

    s_high = state.scene.create_game_object("Sphere_High")
    s_high.transform.position = Vector3(-2.0, 2.5, 0.0)
    rb_high = s_high.add_component("Rigidbody")
    rb_high.linear_damping = 0.0
    c_high = s_high.add_component("SphereCollider")
    c_high.radius = 0.25
    c_high.material = mat

    s_low = state.scene.create_game_object("Sphere_Low")
    s_low.transform.position = Vector3(2.0, 0.35, 0.0)
    rb_low = s_low.add_component("Rigidbody")
    rb_low.linear_damping = 0.0
    c_low = s_low.add_component("SphereCollider")
    c_low.radius = 0.25
    c_low.material = mat

    world = _enter_play_single_world(state, backend)
    max_rebound_high = 0.0
    max_rebound_low = 0.0
    max_upward_vel_low = 0.0
    hit_high = False
    hit_low = False

    with _Infernux._RuntimeWorldScope(world.id):
        sc = world.get_active_scene()
        b_high = sc.find("Sphere_High").get_component("Rigidbody")
        b_low = sc.find("Sphere_Low").get_component("Rigidbody")

    for _ in range(90):
        _step_world(state, substeps=1)
        with _Infernux._RuntimeWorldScope(world.id):
            snap = Physics.get_rigidbody_states([b_high, b_low], fields=("position", "linear_velocity"))
            y_high = float(snap["position"][0, 1]) - 0.25
            y_low = float(snap["position"][1, 1]) - 0.25
            vy_high = float(snap["linear_velocity"][0, 1])
            vy_low = float(snap["linear_velocity"][1, 1])
            if vy_high > 0.5:
                hit_high = True
            if hit_high:
                max_rebound_high = max(max_rebound_high, y_high)
            if y_low <= 0.005 and vy_low >= -1.0e-4:
                hit_low = True
            if hit_low:
                max_rebound_low = max(max_rebound_low, max(0.0, y_low))
            max_upward_vel_low = max(max_upward_vel_low, vy_low)

    expected_rebound = 2.25 * (0.8 ** 2)
    assert abs(max_rebound_high - expected_rebound) / expected_rebound < 0.12, (
        f"Restitution rebound height {max_rebound_high:.3f}m deviated from {expected_rebound:.3f}m on {backend}"
    )
    assert max_upward_vel_low < 0.25 and max_rebound_low < 0.008, (
        f"Sub-threshold (1.4 m/s < 2.0 m/s) impact bounced on {backend}: vy={max_upward_vel_low:.3f}, rebound={max_rebound_low:.4f}m"
    )


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_ccd_300ms_sphere_against_thin_wall(authoring_project, backend):
    """r = 0.05m sphere launched at 300 m/s toward 0.02m thin wall must not tunnel."""
    state = authoring_project
    wall = state.scene.create_game_object("ThinWall")
    wall.transform.position = Vector3(3.0, 1.0, 0.0)
    wall.add_component("BoxCollider").size = Vector3(0.02, 4.0, 4.0)

    bullet = state.scene.create_game_object("Bullet")
    bullet.transform.position = Vector3(0.0, 1.0, 0.0)
    rb = bullet.add_component("Rigidbody")
    rb.use_gravity = False
    rb.collision_detection_mode = CollisionDetectionMode.ContinuousDynamic
    bullet.add_component("SphereCollider").radius = 0.05

    world = _enter_play_single_world(state, backend)
    with _Infernux._RuntimeWorldScope(world.id):
        b_rb = world.get_active_scene().find("Bullet").get_component("Rigidbody")
        b_rb.linear_velocity = Vector3(300.0, 0.0, 0.0)

    _step_world(state, substeps=5)
    with _Infernux._RuntimeWorldScope(world.id):
        pos_x = float(Physics.get_rigidbody_states([b_rb], fields=("position",))["position"][0, 0])
        assert pos_x < 3.01, f"300 m/s sphere tunneled through 2cm wall on {backend}: x={pos_x}"


# Section 4.2: Embodied AI Accuracy (Pendulum, Limits, 1:100 Mass Ratio, PD, GRF)


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_pendulum_period_and_hinge_limits(authoring_project, backend):
    """Physical compound pendulum period matches analytical period within 1%, and hard limit overshoot <= 0.5 deg."""
    state = authoring_project
    pivot = state.scene.create_game_object("Pivot")
    pivot.transform.position = Vector3(0.0, 2.0, 0.0)
    pivot_rb = pivot.add_component("Rigidbody")
    pivot_rb.is_kinematic = True

    bob = state.scene.create_game_object("Bob")
    theta0 = math.radians(5.0)
    L = 1.0
    bob.transform.position = Vector3(0.0, 2.0 - L, 0.0)
    bob_rb = bob.add_component("Rigidbody")
    bob_rb.mass = 1.0
    bob_rb.linear_damping = 0.0
    bob_rb.angular_damping = 0.0
    bob.add_component("SphereCollider").radius = 0.04

    hj = bob.add_component("HingeJoint")
    hj.connected_body = pivot_rb
    hj.anchor = Vector3(0.0, L, 0.0)
    hj.axis = Vector3(0.0, 0.0, 1.0)
    hj.use_limits = False
    hj.motor_enabled = False

    pivot2 = state.scene.create_game_object("Pivot2")
    pivot2.transform.position = Vector3(3.0, 2.0, 0.0)
    pivot2_rb = pivot2.add_component("Rigidbody")
    pivot2_rb.is_kinematic = True

    lim_bob = state.scene.create_game_object("LimitedBob")
    lim_bob.transform.position = Vector3(3.0, 1.0, 0.0)
    lim_rb = lim_bob.add_component("Rigidbody")
    lim_rb.mass = 1.0
    lim_bob.add_component("SphereCollider").radius = 0.05
    lim_hj = lim_bob.add_component("HingeJoint")
    lim_hj.connected_body = pivot2_rb
    lim_hj.anchor = Vector3(0.0, 1.0, 0.0)
    lim_hj.axis = Vector3(0.0, 0.0, 1.0)
    lim_hj.use_limits = True
    lim_hj.minimum_angle = -15.0
    lim_hj.maximum_angle = 45.0

    I_eff = L * L + 0.4 * (0.04 ** 2)
    omega_nat = math.sqrt((9.81 * L) / I_eff)
    v0 = omega_nat * theta0 * L

    world = _enter_play_single_world(state, backend)
    with _Infernux._RuntimeWorldScope(world.id):
        SceneManager.instance().set_fixed_time_step(0.005)
        sc = world.get_active_scene()
        rt_bob_rb = sc.find("Bob").get_component("Rigidbody")
        rt_lim_rb = sc.find("LimitedBob").get_component("Rigidbody")
        rt_bob_rb.linear_velocity = Vector3(v0, 0.0, 0.0)
        rt_bob_rb.angular_velocity = Vector3(0.0, 0.0, v0 / L)
        # Drive LimitedBob gently toward its -15 deg lower stop (natural gravity-scale swing speed)
        rt_lim_rb.linear_velocity = Vector3(-0.8, 0.0, 0.0)
        rt_lim_rb.angular_velocity = Vector3(0.0, 0.0, -0.8)
        joints = [sc.find("Bob").get_component("HingeJoint"), sc.find("LimitedBob").get_component("HingeJoint")]

    motion = compute.buffer(shape=(2, 2), dtype="float32", device="cpu")
    angles = []
    min_lim_deg = 180.0
    for _ in range(1000):
        _step_world(state, delta_time=0.005)
        assert batch_read(joints, fields=HINGE_FIELDS, out=motion) is motion
        m = motion.numpy(copy=False)
        angles.append(float(m[0, 0]))
        min_lim_deg = min(min_lim_deg, float(m[1, 0]))
    motion.close()

    crossings = []
    for k in range(2, len(angles)):
        if (angles[k - 1] > 0.0 and angles[k] <= 0.0) or (angles[k - 1] < 0.0 and angles[k] >= 0.0):
            if angles[k - 1] > 0.0 and angles[k] <= 0.0:
                frac = angles[k - 1] / (angles[k - 1] - angles[k])
                crossings.append((k - 1 + frac) * 0.005)
    assert len(crossings) >= 2, f"Insufficient pendulum zero crossings on {backend}: min={min(angles):.4f}, max={max(angles):.4f}"
    measured_T = (crossings[-1] - crossings[0]) / (len(crossings) - 1)
    I_eff = L * L + 0.4 * (0.04 ** 2)
    analytical_T = 2.0 * math.pi * math.sqrt(I_eff / (9.81 * L)) * (1.0 + (theta0 ** 2) / 16.0)
    rel_err = abs(measured_T - analytical_T) / analytical_T
    assert rel_err <= 0.01, f"Pendulum period error {rel_err:.4%} exceeded 1.0% on {backend} ({measured_T:.4f} vs {analytical_T:.4f})"
    assert min_lim_deg >= -15.5, f"Hinge hard limit overshoot exceeded 0.5 deg on {backend}: min={min_lim_deg:.2f} deg"


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_extreme_mass_ratio_1_to_100_chain_and_pd_armature(authoring_project, backend):
    """1:100 mass-ratio articulated chain remains stable without NaN/divergence, and PD armature scales inertia accurately."""
    state = authoring_project
    anchor = state.scene.create_game_object("RootAnchor")
    anchor.transform.position = Vector3(0.0, 4.0, 0.0)
    anchor_rb = anchor.add_component("Rigidbody")
    anchor_rb.is_kinematic = True

    # 3-link chain: 10.0 kg -> 1.0 kg -> 0.1 kg (100:1 mass ratio)
    masses = (10.0, 1.0, 0.1)
    parent = anchor_rb
    for idx, m in enumerate(masses):
        link = state.scene.create_game_object(f"Chain_{idx}")
        link.transform.position = Vector3(0.4 * (idx + 1), 4.0, 0.0)
        rb = link.add_component("Rigidbody")
        rb.mass = m
        link.add_component("SphereCollider").radius = 0.08
        hj = link.add_component("HingeJoint")
        hj.connected_body = parent
        hj.enable_collision = False
        hj.anchor = Vector3(-0.4, 0.0, 0.0)
        hj.axis = Vector3(0.0, 0.0, 1.0)
        parent = rb

    # Zero-gravity PD + armature test rotor at x = -4: sphere m=1.0, r=0.5 -> I_sphere = 0.4*1*0.25 = 0.10 kg*m^2
    # Add armature = 0.30 kg*m^2 -> I_total = 0.40 kg*m^2, max_torque = 2.0 N*m -> alpha = tau / I_total = 5.0 rad/s^2
    rotor_base = state.scene.create_game_object("RotorBase")
    rotor_base.transform.position = Vector3(-4.0, 2.0, 0.0)
    rb_base = rotor_base.add_component("Rigidbody")
    rb_base.is_kinematic = True

    rotor = state.scene.create_game_object("Rotor")
    rotor.transform.position = Vector3(-4.0, 2.0, 0.0)
    rotor_rb = rotor.add_component("Rigidbody")
    rotor_rb.mass = 1.0
    rotor_rb.use_gravity = False
    rotor_rb.linear_damping = 0.0
    rotor_rb.angular_damping = 0.0
    rotor.add_component("SphereCollider").radius = 0.5
    rhj = rotor.add_component("HingeJoint")
    rhj.connected_body = rb_base
    rhj.anchor = Vector3(0.0, 0.0, 0.0)
    rhj.axis = Vector3(0.0, 1.0, 0.0)
    rhj.motor_enabled = True
    rhj.motor_target_angle = 90.0  # Large error saturates max_torque = 2.0 N*m
    rhj.motor_stiffness = 500.0
    rhj.motor_damping = 0.0
    rhj.motor_max_torque = 2.0
    rhj.armature = 0.30

    world = _enter_play_single_world(state, backend)
    with _Infernux._RuntimeWorldScope(world.id):
        sc = world.get_active_scene()
        chain_bodies = [sc.find(f"Chain_{i}").get_component("Rigidbody") for i in range(3)]
        rotor = [sc.find("Rotor").get_component("HingeJoint")]
    with compute.buffer(shape=1, dtype="float32", device="cpu", data=[90.0]) as target:
        with compute.buffer(shape=(1, 2), dtype="float32", device="cpu") as observation:
            batch_read(rotor, fields=HINGE_FIELDS, out=observation)
            stamp = observation.stamp
            batch_write(rotor, target, prop="motor_target_angle", expected_stamp=stamp)

    _step_world(state, substeps=5)  # t = 0.10 s -> expected omega = 5.0 * 0.10 = 0.50 rad/s
    with compute.buffer(shape=1, dtype="float32", device="cpu", data=[90.0]) as target:
        with pytest.raises(RuntimeError, match="different fixed step"):
            batch_write(rotor, target, prop="motor_target_angle", expected_stamp=stamp)
    with compute.buffer(shape=1, dtype="float32", device="cpu") as motion:
        batch_read(rotor, "current_angular_velocity", out=motion)
        omega_measured = abs(math.radians(float(motion.numpy(copy=False)[0])))
    assert abs(omega_measured - 0.50) / 0.50 <= 0.04, (
        f"PD saturated torque + armature angular speed {omega_measured:.4f} deviated >4% from 0.50 rad/s on {backend}"
    )

    _step_world(state, substeps=95)
    with _Infernux._RuntimeWorldScope(world.id):
        snap = Physics.get_rigidbody_states(chain_bodies, fields=("position", "linear_velocity", "angular_velocity"))
        assert np.all(np.isfinite(snap["position"]))
        assert np.all(np.isfinite(snap["linear_velocity"]))
        # Tip link at distance <= 3 * 0.4 = 1.2m + 0.05m tolerance from RootAnchor (0, 4, 0)
        tip_dist = float(np.linalg.norm(snap["position"][2] - np.array([0.0, 4.0, 0.0], dtype=np.float32)))
        assert tip_dist <= 1.26, f"1:100 mass-ratio chain stretched excessively on {backend}: tip_dist={tip_dist:.4f} m"


@pytest.mark.parametrize("backend", [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=["CPU", "GPU"])
def test_static_grf_equals_weight_and_bitwise_determinism(authoring_project, backend):
    """Solved ground reaction force equals M*g within 1%, and two identical resets produce bitwise-identical state."""
    state = authoring_project
    _add_ground(state.scene)
    mass_kg = 2.5
    block = state.scene.create_game_object("Block")
    block.transform.position = Vector3(0.0, 0.5, 0.0)
    rb = block.add_component("Rigidbody")
    rb.mass = mass_kg
    block.add_component("BoxCollider").size = Vector3(1.0, 1.0, 1.0)

    world = _enter_play_single_world(state, backend)
    with _Infernux._RuntimeWorldScope(world.id):
        Physics.set_contact_impulse_stream_enabled(True)
        sc = world.get_active_scene()
        b_rb = sc.find("Block").get_component("Rigidbody")
        body_id = Physics.get_rigidbody_states([b_rb], fields=("body_id",))["body_id"][0]

    # Measure the contact impulses once the body has settled and before it sleeps.
    _step_world(state, substeps=15)
    with _Infernux._RuntimeWorldScope(world.id):
        contacts = Physics.get_contact_impulses()
    pairs = contacts["body_ids"]
    vertical = contacts["impulse"][:, 1]
    upward = np.where(pairs[:, 1] == body_id, vertical, np.where(pairs[:, 0] == body_id, -vertical, 0))
    expected_weight = mass_kg * 9.81
    measured_fn = float(upward.sum()) / 0.02
    assert abs(measured_fn - expected_weight) / expected_weight <= 0.01, (
        f"Static GRF {measured_fn:.3f}N deviated >1% from M*g={expected_weight:.3f}N on {backend}"
    )

    init_state = {
        "position": np.array([[0.2, 1.8, -0.1]], dtype=np.float32),
        "rotation": np.array([[0.1, 0.2, 0.05, math.sqrt(1.0 - 0.01 - 0.04 - 0.0025)]], dtype=np.float32),
        "linear_velocity": np.array([[1.2, -0.5, 0.4]], dtype=np.float32),
        "angular_velocity": np.array([[0.5, 1.1, -0.8]], dtype=np.float32),
    }
    with _Infernux._RuntimeWorldScope(world.id):
        Physics.reset_rigidbodies([b_rb], init_state)
    _step_world(state, substeps=50)
    with _Infernux._RuntimeWorldScope(world.id):
        run1 = Physics.get_rigidbody_states([b_rb], fields=("position", "rotation", "linear_velocity", "angular_velocity"))
        Physics.reset_rigidbodies([b_rb], init_state)
    _step_world(state, substeps=50)
    with _Infernux._RuntimeWorldScope(world.id):
        run2 = Physics.get_rigidbody_states([b_rb], fields=("position", "rotation", "linear_velocity", "angular_velocity"))

    for key in ("position", "rotation", "linear_velocity", "angular_velocity"):
        assert np.array_equal(run1[key], run2[key]), f"Non-deterministic {key} on {backend}: {run1[key]} vs {run2[key]}"


# Section 5.3: Three Forms of Physics R/W (Buffer, NumPy, Standalone)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_scene_buffer_capture_feeds_managed_program(authoring_project, device):
    from infernux import nn

    state = authoring_project
    anchor = state.scene.create_game_object("Anchor")
    anchor_body = anchor.add_component("Rigidbody")
    anchor_body.is_kinematic = True
    anchor.add_component("BoxCollider")
    arm = state.scene.create_game_object("Arm")
    arm.transform.position = Vector3(0.0, 2.0, 0.0)
    arm.add_component("Rigidbody")
    arm.add_component("BoxCollider")
    arm.add_component("HingeJoint").connected_body = anchor_body
    world = _enter_play_single_world(state, PhysicsBackend.CPU)
    _step_world(state)

    class ReadFields(nn.Module):
        def forward(self, angle, speed, position, metallic):
            return nn.cat((angle, speed, position, metallic), dim=1)

    model = ReadFields().to(device=device)

    @nn.program
    def observe(angle, speed, position, metallic):
        with nn.no_grad():
            return model(angle, speed, position, metallic)

    state.host.work_budget = nn.Budget(owner_ns=10_000_000)
    with closing(ExecutionScope()) as tools, tools.activate(), Material.create_lit("SceneBufferCapture") as material:
        scene = world.get_active_scene()
        joint = scene.find("Arm").get_component("HingeJoint")
        transform = scene.find("AuthorEnterWitness").transform
        motion = batch_read([joint], fields=HINGE_FIELDS, deferred=True)
        angle, speed = (motion[name] for name in HINGE_FIELDS)
        position = batch_read([transform], "position", deferred=True)
        material.set_float("metallic", 0.25)
        metallic = batch_read(material, "metallic", deferred=True)
        tensor = nn.as_tensor(angle)
        assert all(type(value) is compute.Buffer and value.deferred and not value.ready
                   for value in (angle, speed, position, metallic))
        assert tensor.deferred and not tensor.ready
        observe.prepare(tensor, speed, position, metallic)
        request = observe.submit(tensor, speed, position, metallic, result_device="cpu")
        with compute.buffer(shape=(1, 3), dtype="float32", device="cpu", data=[[3.0, 4.0, 5.0]]) as pose:
            batch_write([transform], pose, prop="position")
        with compute.buffer(shape=1, dtype="float32", device="cpu", data=[0.625]) as roughness:
            batch_write(material, roughness, prop="metallic")
        deadline = time.monotonic() + 10.0
        while not request.done:
            assert time.monotonic() < deadline, (
                request.reason, request.metrics, [value.ready for value in (angle, speed, position, metallic)],
                [(type(work).__name__, work.status, work.reason) for work in state.host._cpu_work_owner.requests],
            )
            state.host.tick(1. / 60.)

        assert request.status == "published", request.reason
        assert angle.stamp.world_id == world.id
        assert angle.stamp == speed.stamp == tensor.stamp
        with compute.buffer(shape=(1, 2), dtype="float32", device="cpu") as joints:
            batch_read([joint], fields=HINGE_FIELDS, out=joints)
            assert joints.stamp.tick == angle.stamp.tick
            np.testing.assert_allclose(request.result.numpy()[:, :2], joints.numpy())
        np.testing.assert_allclose(request.result.numpy()[0, 2:], [3.0, 4.0, 5.0, 0.625])
        np.testing.assert_allclose(tensor.numpy(), angle.numpy())
        assert not angle.numpy(copy=False).flags.writeable


def test_three_mode_bidirectional_gpu_rw_and_ryow(authoring_project):
    """Verify Mode 1 (inx.buffer + INM Tensor), Mode 2 (NumPy), and Mode 3 (standalone properties + RYOW) on GPU."""
    from infernux import nn

    class _DampImpulseModule(nn.Module):
        def forward(self, velocity):
            return velocity * -0.5

    state = authoring_project
    _add_ground(state.scene)
    for i in range(4):
        go = state.scene.create_game_object(f"Body_{i}")
        go.transform.position = Vector3(float(i) * 2.0, 1.5, 0.0)
        rb = go.add_component("Rigidbody")
        rb.mass = 1.0
        rb.linear_damping = 0.0
        go.add_component("BoxCollider").size = Vector3(0.5, 0.5, 0.5)

    world = _enter_play_single_world(state, PhysicsBackend.GPU)
    _step_world(state, substeps=2)

    with _Infernux._RuntimeWorldScope(world.id):
        sc = world.get_active_scene()
        bodies = [sc.find(f"Body_{i}").get_component("Rigidbody") for i in range(4)]

        # Mode 3: Standalone Read-Your-Own-Writes (RYOW) before stepping
        bodies[0].position = Vector3(10.0, 3.0, -2.0)
        bodies[0].linear_velocity = Vector3(1.5, 2.5, -0.5)
        bodies[0].add_force(Vector3(2.0, 0.0, 0.0), ForceMode.Impulse)  # M=1.0 -> +2.0 m/s in x
        pos_ryow = bodies[0].position
        vel_ryow = bodies[0].linear_velocity
        assert abs(pos_ryow.x - 10.0) < 1e-5 and abs(pos_ryow.y - 3.0) < 1e-5
        assert abs(vel_ryow.x - 3.5) < 1e-5 and abs(vel_ryow.y - 2.5) < 1e-5

    _step_world(state, substeps=1)

    with _Infernux._RuntimeWorldScope(world.id):
        # Mode 1: GPU inx.buffer read -> infernux.nn Tensor op -> normal impulse API
        gpu_out = {
            "position": compute.buffer(shape=(4,), dtype=compute.vec3, device="gpu"),
            "world_center_of_mass": compute.buffer(shape=(4,), dtype=compute.vec3, device="gpu"),
            "linear_velocity": compute.buffer(shape=(4,), dtype=compute.vec3, device="gpu"),
            "angular_velocity": compute.buffer(shape=(4,), dtype=compute.vec3, device="gpu"),
            "inverse_mass": compute.buffer(shape=(4,), dtype=compute.vec3, device="gpu"),
            "rotation": compute.buffer(shape=(4,), dtype=compute.vec4, device="gpu"),
            "inverse_inertia": compute.buffer(shape=(4, 9), dtype="float32", device="gpu"),
        }
        before = compute.statistics()
        assert batch_read(bodies, fields=tuple(gpu_out), out=gpu_out) is gpu_out
        assert compute.statistics().readback_request_count == before.readback_request_count
        velocity = gpu_out["linear_velocity"]
        assert batch_read(bodies, "linear_velocity", out=velocity) is velocity
        assert compute.statistics().readback_request_count == before.readback_request_count
        damp_policy = _DampImpulseModule().to(device="gpu")
        with nn.no_grad():
            vel_tensor = nn.as_tensor(gpu_out["linear_velocity"])
            linear = damp_policy(vel_tensor).detach().cpu().numpy()
        Physics.apply_rigidbody_impulses(bodies, linear, np.zeros_like(linear))

        # Mode 2: Preallocated NumPy R/W
        np_out = {
            "position": np.empty((4, 3), dtype=np.float32),
            "linear_velocity": np.empty((4, 3), dtype=np.float32),
        }
        Physics.get_rigidbody_states(bodies, out=np_out, fields=("position", "linear_velocity"))
        assert np.all(np.isfinite(np_out["position"]))
        assert abs(float(np_out["linear_velocity"][0, 0]) - 1.75) < 0.05
        with compute.buffer(shape=(4, 6), dtype="float32", device="cpu") as packed:
            assert batch_read(bodies, fields=("position", "linear_velocity"), out=packed) is packed
            np.testing.assert_allclose(packed.numpy()[:, :3], np_out["position"])
            np.testing.assert_allclose(packed.numpy()[:, 3:], np_out["linear_velocity"])

        for buf in gpu_out.values():
            buf.close()

        body = bodies[1]
        body.constraints = body.constraints | RigidbodyConstraints.FreezePositionX
        body.linear_velocity = Vector3(0.0, 0.0, 0.0)
        body.add_force(Vector3(4.0, 0.0, 0.0), ForceMode.Impulse)
        single_velocity = body.linear_velocity
        actual_velocity = Physics.get_rigidbody_states([body], fields=("linear_velocity",))["linear_velocity"][0]
        np.testing.assert_allclose([single_velocity.x, single_velocity.y, single_velocity.z], actual_velocity, atol=1e-5)
        assert actual_velocity[0] == pytest.approx(0.0, abs=1e-5)

        body.add_torque(Vector3(0.0, 0.0, 1.0), ForceMode.Impulse)
        single_angular = body.angular_velocity
        actual_angular = Physics.get_rigidbody_states([body], fields=("angular_velocity",))["angular_velocity"][0]
        np.testing.assert_allclose([single_angular.x, single_angular.y, single_angular.z], actual_angular, atol=1e-5)
        assert actual_angular[2] > 0
