"""Sweeps return a target surface point, independently of shape travel distance."""
import math

import numpy as np
import pytest

from infernux.lib import PrimitiveType, Vector3, quatf
from infernux.lib import Physics as NativePhysics
from infernux.physics import Physics


def test_resting_box_sweep_ignores_floor_with_residual_tilt(scene):
    # An almost level box can leave the cast's contact points far apart on the
    # floor plane, even though the vertical separation is effectively zero.
    floor = scene.create_game_object("Offset floor")
    floor.transform.position = Vector3(14.1311264, -.5, -29.817442)
    ground = floor.add_component("BoxCollider")
    ground.size = Vector3(18, 1, 10)
    owner = scene.create_game_object("Settled box")
    box = owner.add_component("BoxCollider")
    origin = Vector3(17.5600414, .5, -25.3385582)
    tilt = quatf(-4.6091043e-7, 0, -3.0919233e-7, 1)
    NativePhysics.sync_transforms()

    for motion in (Vector3(0, 0, -.05), Vector3(.02, 0, -.04), Vector3(0, .02, -.04)):
        assert NativePhysics.sweep_box(box, origin, tilt, motion) is None
    hit = NativePhysics.sweep_box(box, origin, tilt, Vector3(.01, -.01, -.04))
    assert hit.collider.component_id == ground.component_id
    assert hit.normal.y == pytest.approx(1, abs=1e-4)


def test_sweep_box_slides_on_floor_and_reaches_first_blocking_surface(scene):
    floor = scene.create_game_object("Floor")
    floor.transform.position = Vector3(0, -.5, 0)
    ground = floor.add_component("BoxCollider")
    ground.size = Vector3(14, 1, 16)
    owner = scene.create_game_object("Sliding box")
    owner.transform.position = Vector3(-2, .5, -3.5)
    box = owner.add_component("BoxCollider")
    NativePhysics.sync_transforms()

    def sweep(dx, dy, dz):
        return NativePhysics.sweep_box(box, owner.transform.position, owner.transform.rotation, Vector3(dx, dy, dz))

    assert sweep(.02, 0, -.04) is None
    assert sweep(.02, .01, -.04) is None
    hit = sweep(.02, -.01, -.04)
    assert hit.collider.component_id == ground.component_id
    assert hit.distance == pytest.approx(0, abs=1e-5)
    assert hit.normal.y == pytest.approx(1, abs=1e-4)

    wall = scene.create_game_object("Wall")
    wall.transform.position = Vector3(-.5, 1, -3.5)
    obstacle = wall.add_component("BoxCollider")
    obstacle.size = Vector3(1, 2, 6)
    NativePhysics.sync_transforms()
    hit = sweep(1, 0, -2)
    assert hit.collider.component_id == obstacle.component_id
    assert hit.distance == pytest.approx(math.sqrt(5) / 2, abs=2e-4)
    assert hit.normal.x == pytest.approx(-1, abs=1e-4)


@pytest.mark.parametrize('cast,target,angle,position', [
    ('ray', 'box', 0, (0, 0, 0)), ('sphere', 'box', .61, (30, -10, 25)),
    ('box', 'box', 0, (30, -10, 25)), ('capsule', 'box', .61, (0, 0, 0)),
    ('capsule_sphere', 'box', .61, (30, -10, 25)), ('ray', 'mesh', .61, (30, -10, 25)),
    ('sphere', 'mesh', 0, (0, 0, 0)), ('box', 'mesh', .61, (30, -10, 25)),
    ('capsule', 'mesh', 0, (30, -10, 25)), ('capsule_sphere', 'mesh', 0, (0, 0, 0)),
])
def test_cast_point_belongs_to_target_surface(scene, cast, target, angle, position):
    if target == "mesh":
        owner = scene.create_primitive(PrimitiveType.Cube, "Mesh surface")
        assert owner.remove_component(owner.get_component("BoxCollider"))
        collider = owner.add_component("MeshCollider")
        owner.transform.local_scale = Vector3(10, 1, 10)
    else:
        owner = scene.create_game_object("Box surface")
        collider = owner.add_component("BoxCollider")
        collider.size = Vector3(10, 1, 10)
    rotation = quatf(0, 0, math.sin(angle / 2), math.cos(angle / 2))
    owner.transform.rotation = rotation
    owner.transform.position = Vector3(*position)
    NativePhysics.sync_transforms()
    if target == "mesh":
        assert not collider.is_cooking and collider.shape_error == ""
    normal = np.array([-math.sin(angle), math.cos(angle), 0])
    tangent = np.array([.3 * math.cos(angle), .3 * math.sin(angle), .2])
    origin = np.array(position) + normal * 3 + tangent
    # A non-unit direction verifies that distance remains world-space travel.
    direction = -normal * 7
    if cast == "ray":
        hit = Physics.raycast(origin, direction, 6)
        extent = 0
    elif cast == "sphere":
        hit = Physics.sphere_cast(origin, .25, direction, 6)
        extent = .25
    elif cast == "box":
        hit = Physics.box_cast(origin, (.25, .25, .25), direction, rotation, 6)
        extent = .25
    elif cast == "capsule":
        hit = Physics.capsule_cast(origin - normal * .25, origin + normal * .25, .25, direction, 6)
        extent = .5
    else:
        hit = Physics.capsule_cast(origin, origin, .25, direction, 6)
        extent = .25
    assert hit is not None
    assert hit.collider.component_id == collider.component_id
    point = np.array([hit.point.x, hit.point.y, hit.point.z])
    assert hit.distance == pytest.approx(2.5 - extent, abs=2e-4)
    np.testing.assert_allclose([hit.normal.x, hit.normal.y, hit.normal.z], normal, atol=2e-3)
    assert np.dot(point - position, normal) == pytest.approx(.5, abs=2e-4)
    assert np.linalg.norm(point - position) < 5


@pytest.mark.parametrize('cast,offset', [('sphere', 0), ('box', 30), ('capsule', 30)])
def test_initial_overlap_reports_target_surface(scene, cast, offset):
    owner = scene.create_game_object("Overlapping surface")
    owner.transform.position = Vector3(offset, 0, 0)
    collider = owner.add_component("BoxCollider")
    collider.size = Vector3(10, 1, 10)
    origin = (offset + .3, .6, .2)
    if cast == "sphere":
        hit = Physics.sphere_cast(origin, .25, (0, -1, 0), 2)
    elif cast == "box":
        hit = Physics.box_cast(origin, (.25, .25, .25), (0, -1, 0), max_distance=2)
    else:
        hit = Physics.capsule_cast((offset + .3, .6, .2), (offset + .3, 1.1, .2), .25, (0, -1, 0), 2)
    assert hit is not None
    assert hit.collider.component_id == collider.component_id
    assert hit.distance == pytest.approx(0, abs=1e-5)
    assert hit.point.y == pytest.approx(.5, abs=2e-4)
    np.testing.assert_allclose([hit.normal.x, hit.normal.y, hit.normal.z], [0, 1, 0], atol=2e-3)


@pytest.mark.parametrize('query_triggers,cast', [(True, 'sphere'), (False, 'box'), (True, 'capsule')])
def test_filtered_compound_hit_point_matches_selected_member(scene, query_triggers, cast):
    owner = scene.create_game_object("Compound surface")
    solid = owner.add_component("BoxCollider")
    solid.size = Vector3(10, 1, 10)
    trigger = owner.add_component("SphereCollider")
    trigger.center = Vector3(0, 2, 0)
    trigger.radius = .5
    trigger.is_trigger = True
    if cast == "sphere":
        hit = Physics.sphere_cast((0, 5, 0), .25, (0, -1, 0), 8, query_triggers=query_triggers)
    elif cast == "box":
        hit = Physics.box_cast((0, 5, 0), (.25, .25, .25), (0, -1, 0),
                               max_distance=8, query_triggers=query_triggers)
    else:
        hit = Physics.capsule_cast((0, 4.75, 0), (0, 5.25, 0), .25, (0, -1, 0), 8,
                                   query_triggers=query_triggers)
    assert hit is not None
    assert hit.collider.component_id == (trigger if query_triggers else solid).component_id
    assert hit.point.y == pytest.approx(2.5 if query_triggers else .5, abs=2e-4)
