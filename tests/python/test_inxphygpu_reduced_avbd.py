"""Normal Play regressions for coupled generalized-coordinate AVBD dispatch."""

import numpy as np
import pytest

from infernux.components.builtin import ArticulationJointType
from infernux.lib import CollisionDetectionMode, EngineConfig, PhysicsBackend, SceneManager, Vector3, _Infernux, quatf
from infernux.physics import Physics
from infernux.world import WorldManager
from tests.python.test_inxphygpu_contact_solver import _NativeContactContracts
from tests.python.test_integration_physics import (
    _assign_physic_material,
    _collider_authoring_project as _collider_authoring_project,
    _physics_play as _physics_play,
)


def test_reduced_islands_keep_mass_and_contact_coupling_in_selected_worlds(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        rows_per_world, columns_per_world, dofs, worlds = 4, 9, 5, 4
        settings = np.zeros((worlds + 3, 4), np.uint32)
        settings[0, 2:] = (rows_per_world, columns_per_world)
        settings[1, 1:3] = (dofs, worlds)
        settings[2:2 + worlds, 0] = np.float32(.02).view(np.uint32)
        rows = np.zeros((worlds, rows_per_world, 12), np.uint32)
        rows[:, :, :2] = [[0, 3], [3, 1], [4, 3], [7, 2]]
        rows[1, :3, 3] = [0, 1, 2]
        rows[1, :3, 10:12] = [[0, 3], [6, 3], [6, 3]]
        columns = np.zeros((worlds, columns_per_world, 2), np.uint32)
        columns[:, :, 0] = [1, 0, 3, 2, 0, 1, 0, 3, 1]
        # In world 1 the first tangent and normal have disjoint coordinates
        # but share a Coulomb bound. World 2 has the same columns without it.
        columns[1:3, :, 0] = [1, 3, 2, 0, 4, 1, 2, 3, 1]
        columns[:, :, 1] = np.float32(1).view(np.uint32)

        # Joint 2 shares inertia with joint 1. World 0 revisits an owner within
        # one row and must still get a unique, ordered incidence list.
        csr_start, stride = 32, 15 + columns_per_world
        topology = np.zeros(csr_start + worlds * stride, np.uint32)
        topology[:8] = [3, 20, 8, 28, stride, csr_start, dofs, 0]
        topology[8:20] = [3, 0, 0, 0, 1, 0, 1, 0, 3, 0, 4, 0]
        topology[20:28] = [0, 1, 1, 0, 1, 1, 1, 2]
        parts = {
            0: contracts.buffer(settings),
            1: contracts.buffer(rows),
            2: contracts.buffer(columns),
            4: contracts.buffer(np.zeros((dofs * worlds, 2), np.float32)),
            6: contracts.buffer(topology),
            7: contracts.buffer(np.array([[4, 9], [3, 7], [3, 7], [4, 9]], np.uint32)),
            13: contracts.buffer(np.zeros(worlds, np.uint32)),
            14: contracts.buffer(np.zeros(4, np.uint32)),
            60: contracts.buffer(np.array([1, 1, 1, 0], np.uint32)),
        }
        for slot in (8, 9):
            parts[slot] = contracts.buffer(np.zeros(dofs * worlds, np.float32))
        for slot in (12, 15, 16, 17):
            parts[slot] = contracts.buffer(np.zeros(worlds, np.uint32))
        def assemble():
            contracts.run("avbd_reduced_seed", '#include "contact_avbd_reduced_primal.slang"\n', parts, worlds=worlds)
            for name in ("check_step", "count_incidence", "prefix_incidence", "scatter_incidence", "sort_incidence"):
                contracts.run("avbd_reduced_" + name, '#include "contact_avbd_reduced_graph.slang"\n', parts, worlds=worlds)

        assemble()
        np.testing.assert_array_equal(contracts.read(parts[13]), [4, 3, 3, 0xffffffff])
        np.testing.assert_array_equal(contracts.read(parts[14])[:3], [1, worlds, 1])
        words = contracts.read(parts[6])
        incidences = (([0, 2], [0, 1, 2, 3], []), ([1], [0, 2], [2]), ([1], [0, 2], [2]))
        roots = ((0, 0, 0), (0, 0, 0), (0, 1, 1))
        links = ((1, 2, 0xffffffff), (1, 2, 0xffffffff), (0xffffffff, 2, 0xffffffff))
        for world, expected in enumerate(incidences):
            base = csr_start + world * stride
            np.testing.assert_array_equal(words[base + 3:base + 12:4], roots[world])
            np.testing.assert_array_equal(words[base + 12:base + 15], links[world])
            for joint, row_ids in enumerate(expected):
                first, count = words[base + 4 * joint:base + 4 * joint + 2]
                np.testing.assert_array_equal(words[base + first:base + first + count], row_ids)

        # Reusing the workspace after a contact disappears must restore the
        # remaining static mass components, not retain the preceding island.
        parts[7].set_bytes(np.array([[4, 9], [0, 0], [3, 7], [4, 9]], np.uint32).tobytes())
        assemble()
        words = contracts.read(parts[6])
        base = csr_start + stride
        np.testing.assert_array_equal(words[base + 3:base + 12:4], roots[2])
        np.testing.assert_array_equal(words[base + 12:base + 15], links[2])
    finally:
        contracts.close()


def test_reduced_penalty_uses_each_touched_factor_with_interleaved_columns(tmp_path, engine):
    contracts = _NativeContactContracts(tmp_path, engine)
    try:
        worlds, dofs, row_count, column_count = 2, 6, 4, 12
        settings = np.zeros((worlds + 3, 4), np.uint32)
        settings[0, 2:] = row_count, column_count
        settings[1, 1:3] = dofs, worlds
        settings[2:worlds + 2, 0] = np.float32(.02).view(np.uint32)
        rows = np.zeros((worlds, row_count, 12), np.uint32)
        ranges = [(0, 8), (8, 1), (9, 0), (9, 3)]
        rows[:, :, :2] = ranges
        column_dofs = np.array([0, 2, 3, 0, 1, 4, 5, 2, 3, 1, 5, 0], np.uint32)
        coefficients = np.array([1, .25, .125, -.5, 1.25, .75, -.75, .5, -1, 2, .25, -.5], np.float32)
        columns = np.column_stack((column_dofs, coefficients.view(np.uint32)))
        # A dense pair (1, 2), a sparse pair (3, 4), and diagonal DOFs (0, 5).
        topology = np.zeros(60, np.uint32)
        topology[:10] = [5, 4, dofs, 10, 34, 54, 1, 2, 0, 0]
        topology[22:30] = [0, 0xffffffff, 0, 1, 0, 3, 0, 2]
        topology[34:54] = [8, 12, 18, 0, 0, 2, 3, 2, 0, 1, 1, 1, 3, 0, 1, 4, 1, 0, 4, 0]
        topology[54:] = [54, 6, 6, 38, 38, 59]
        upper = np.array([[2, 1], [0, 3]], np.float32)
        sparse_upper = np.array([[1, .2], [0, 1]])
        inverse = np.array([.4, 0, 0, .5, .25, 1 / 3], np.float32)
        parts = {
            0: contracts.buffer(settings),
            1: contracts.buffer(np.array([row_count, 0xffffffff], np.uint32)),
            2: contracts.buffer(rows),
            3: contracts.buffer(np.tile(columns, (worlds, 1))),
            4: contracts.buffer(topology),
            5: contracts.buffer(np.tile(np.append(upper.ravel(), np.float32(.2)), worlds)),
            6: contracts.buffer(np.tile(inverse, worlds)),
            7: contracts.buffer(np.zeros(worlds * (row_count + 33 * dofs), np.float32)),
        }
        contracts.run("avbd_reduced_prepare_penalties", '#include "contact_avbd_reduced_mass.slang"\n', parts,
                      worlds=worlds)
        mobility = np.diag(inverse.astype(float))
        mobility[1:3, 1:3] = np.linalg.inv(upper.T.astype(float) @ upper)
        mobility[3:5, 3:5] = np.linalg.inv(sparse_upper @ np.diag([2, 4]) @ sparse_upper.T)
        expected = []
        for first, count in ranges:
            j = np.bincount(column_dofs[first:first + count], weights=coefficients[first:first + count],
                            minlength=dofs)
            value = j @ mobility @ j
            expected.append(1 / (.02 ** 2 * value) if value else 1.)
        scratch = contracts.read(parts[7], np.float32)
        np.testing.assert_allclose(scratch[dofs:dofs + row_count], expected, rtol=1e-6)
        np.testing.assert_array_equal(scratch[2 * dofs + row_count:2 * (dofs + row_count)], 0.)
    finally:
        contracts.close()


def _author_hinged_arm(scene, links):
    scene._set_authoring_physics_backend(PhysicsBackend.GPU)
    base = scene.create_game_object("Base")
    base.transform.position = Vector3(0, 5, 0)
    base.add_component("ArticulationBody").immovable = True
    parent = base
    for index in range(links):
        obj = scene.create_game_object(f"Link{index}")
        obj.set_parent(parent)
        obj.transform.local_position = Vector3(index, 0, 0)
        shape = obj.add_component("SphereCollider")
        shape.radius = .05
        shape.center = Vector3(.5 if index == 0 else .4, 0, 0)
        body = obj.add_component("ArticulationBody")
        body.joint_type = int(ArticulationJointType.Revolute)
        body.joint_axis = Vector3(0, 0, 1)
        body.use_gravity = False
        body.drag = body.angular_drag = 0
        body.set_mass_properties(2 if index == 0 else 3, shape.center,
                                 Vector3(.01, 1 / 6, 1 / 6) if index == 0 else Vector3(.01, .16, .16),
                                 quatf(0, 0, 0, 1))
        parent = obj


@pytest.mark.parametrize("links,world_count", [(1, 1), (2, 2)], ids=("scalar", "coupled-two-worlds"))
def test_reduced_torque_uses_complete_inertia_in_normal_play(scene, _physics_play, links, world_count):
    _author_hinged_arm(scene, links)
    # Keep the ordinary collision/constraint entry active without touching the links.
    floor = scene.create_game_object("DistantFloor")
    floor.transform.position = Vector3(0, -10, 0)
    floor.add_component("BoxCollider").size = Vector3(10, 1, 10)
    _physics_play.start(world_count=world_count)
    dt = SceneManager.instance().get_fixed_time_step()
    worlds = WorldManager.get_worlds()
    inertia = np.array([[2 / 3]]) if links == 1 else np.array([[6.7066666667, 1.84], [1.84, .64]])
    for index, world in enumerate(worlds):
        with _Infernux._RuntimeWorldScope(world.id):
            runtime = world.get_active_scene()
            bodies = [runtime.find(f"Link{joint}").get_component("ArticulationBody") for joint in range(links)]
            forces = np.zeros(links, np.float32)
            forces[-1] = 3 * (index + 1)
            Physics.apply_articulation_forces(bodies, forces)
    _physics_play.frames(1, dt)
    for index, world in enumerate(worlds):
        with _Infernux._RuntimeWorldScope(world.id):
            runtime = world.get_active_scene()
            bodies = [runtime.find(f"Link{joint}").get_component("ArticulationBody") for joint in range(links)]
            actual = Physics.get_articulation_states(bodies)
            forces = np.zeros(links)
            forces[-1] = 3 * (index + 1)
            expected = dt * np.linalg.solve(inertia, forces)
            np.testing.assert_allclose(actual["qvel"], expected, rtol=2e-3, atol=1e-5)
            assert np.isfinite(actual["qpos"]).all()
            if links == 2:
                # Internal coupling accelerates the proximal hinge in the opposite direction.
                assert actual["qvel"][0] < 0 < actual["qvel"][1]


def test_ccd_projectile_impulse_on_moving_distal_hinge(scene, _physics_play, monkeypatch):
    monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
    _author_hinged_arm(scene, 2)
    for index, armature in enumerate((.073, .103)):
        link = scene.find(f"Link{index}")
        shape = link.get_component("SphereCollider")
        shape.radius = .075
        _assign_physic_material(shape, friction=0., bounciness=0.)
        body = link.get_component("ArticulationBody")
        body.armature = armature
        body.max_angular_velocity = 100.
    obj = scene.create_game_object("Projectile")
    obj.transform.position = Vector3(9, 5, 0)
    sphere = obj.add_component("SphereCollider")
    sphere.radius = .075
    _assign_physic_material(sphere, friction=0., bounciness=0.)
    projectile = obj.add_component("Rigidbody")
    projectile.mass = .12
    projectile.use_gravity = False
    projectile.drag = projectile.angular_drag = 0.
    projectile.max_linear_velocity = 1000.
    projectile.collision_detection_mode = CollisionDetectionMode.ContinuousDynamic

    def inertia_at(q):
        # Planar two-link spatial inertia, including both rotor armatures.
        coupling = 1.2 * np.cos(q[1])
        return np.array([[4.3066666667 + 2 * coupling + .073, .64 + coupling],
                         [.64 + coupling, .64 + .103]])

    def bodies(world):
        runtime = world.get_active_scene()
        links = [runtime.find(f"Link{i}").get_component("ArticulationBody") for i in range(2)]
        return links, runtime.find("Projectile").get_component("Rigidbody")

    _physics_play.start(world_count=2)
    dt = SceneManager.instance().get_fixed_time_step()
    struck, control = WorldManager.get_worlds()
    for world in (struck, control):
        with _Infernux._RuntimeWorldScope(world.id):
            links, _ = bodies(world)
            Physics.apply_articulation_forces(links, inertia_at([0, 0]) @ [-4., 25.] / dt)
    _physics_play.frames(1, dt)

    # Both worlds follow the same free trajectory up to impact. Aim one
    # projectile at the distal sphere; the control measures the incident qvel.
    incident = np.array([-72., 0., 0.])
    with _Infernux._RuntimeWorldScope(struck.id):
        links, ball = bodies(struck)
        start = Physics.get_articulation_states(links)
        q = start["qpos"] + .62 * dt * start["qvel"]
        distal = np.array([np.cos(q[0]) + .4 * np.cos(q.sum()), 5 + np.sin(q[0]) + .4 * np.sin(q.sum()), 0.])
        launch = distal + [.15, 0, 0] - .62 * dt * incident
        ball.position = Vector3(*launch)
        ball.velocity = Vector3(*incident)
    _physics_play.frames(1, dt)
    with _Infernux._RuntimeWorldScope(struck.id):
        links, ball = bodies(struck)
        after = Physics.get_articulation_states(links)
        position, outgoing = np.array(tuple(ball.position)), np.array(tuple(ball.velocity))
    with _Infernux._RuntimeWorldScope(control.id):
        links, _ = bodies(control)
        free = Physics.get_articulation_states(links)

    # Recover the impact time from the two straight segments and the contact
    # impulse from the projectile momentum. Both are final published state.
    delta = incident - outgoing
    assert np.linalg.norm(delta) > 1.
    time = np.dot(position - launch - dt * outgoing, delta) / np.dot(delta, delta)
    assert .05 < time / dt < .95
    q = start["qpos"] + time * free["qvel"]
    impulse = .12 * delta
    point = launch + time * incident + .075 * impulse / np.linalg.norm(impulse)
    anchors = [np.array([0., 5., 0.]), np.array([np.cos(q[0]), 5 + np.sin(q[0]), 0.])]
    joint_impulse = [np.cross(point - anchor, impulse)[2] for anchor in anchors]
    expected = np.linalg.solve(inertia_at(q), joint_impulse)
    np.testing.assert_allclose(after["qvel"] - free["qvel"], expected, rtol=.015, atol=.003)
