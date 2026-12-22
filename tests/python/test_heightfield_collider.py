"""Native terrain authoring, queries and contact on both scene backends."""
from __future__ import annotations

import math

import pytest

from infernux.lib import Physics, PhysicsBackend, RigidbodyConstraints, Vector3
from tests.python.test_integration_physics import _physics_play
from tests.python.test_play_enter_recovery import authoring_project as _collider_authoring_project


@pytest.mark.parametrize('backend', [PhysicsBackend.CPU, PhysicsBackend.GPU], ids=['CPU', 'GPU'])
def test_authored_heightfield_preserves_axes_queries_and_resting_height(scene, _physics_play, backend):
    scene._set_authoring_physics_backend(backend)
    terrain = scene.create_game_object('AsymmetricTerrain')
    terrain.transform.position = Vector3(3, 1, -4)
    field = terrain.add_component('HeightfieldCollider')
    field.center = Vector3(0.5, 0.25, -0.5)
    field.size = Vector3(12, 4, 6)
    heights = [0.15 + 0.12 * x + 0.04 * z for z in range(4) for x in range(4)]
    field.set_heights(heights, 4)

    # Grid coordinates are deliberately away from grid lines and the shared
    # cell diagonal. Distinct X/Z spacing and slopes expose transposed axes.
    def surface(u, v):
        return Vector3(3 + 0.5 - 6 + 4 * u,
                       1 + 0.25 + 4 * (0.15 + 0.12 * u + 0.04 * v),
                       -4 - 0.5 - 3 + 2 * v)

    query_point = surface(1.25, 1.65)
    landing = surface(1.75, 0.65)
    normal_length = math.sqrt(1 + 0.12 ** 2 + 0.08 ** 2)
    normal = (-0.12 / normal_length, 1 / normal_length, -0.08 / normal_length)
    radius = 0.35
    ball = scene.create_game_object('TerrainProbe')
    ball.transform.position = Vector3(landing.x, landing.y + radius + 2, landing.z)
    ball.add_component('SphereCollider').radius = radius
    body = ball.add_component('Rigidbody')
    body.constraints = (int(RigidbodyConstraints.FreezePositionX) |
                        int(RigidbodyConstraints.FreezePositionZ) |
                        int(RigidbodyConstraints.FreezeRotation))

    runtime = _physics_play.start()
    with _physics_play.scope():
        field = runtime.find('AsymmetricTerrain').get_component('HeightfieldCollider')
        body = runtime.find('TerrainProbe').get_component('Rigidbody')
        assert field.sample_count == 4
        assert list(field.heights) == pytest.approx(heights, abs=1e-6)
        _physics_play.frames(1, 0.02)

        origin = Vector3(query_point.x, 12, query_point.z)
        hit = Physics.raycast(origin, Vector3(0, -1, 0), 20)
        assert hit is not None
        assert hit.collider.component_id == field.component_id
        assert (hit.point.x, hit.point.y, hit.point.z) == pytest.approx(tuple(query_point), abs=1e-3)
        assert (hit.normal.x, hit.normal.y, hit.normal.z) == pytest.approx(normal, abs=2e-3)
        assert hit.distance == pytest.approx(12 - query_point.y, abs=1e-3)

        above = Vector3(query_point.x + normal[0], query_point.y + normal[1], query_point.z + normal[2])
        closest = field.closest_point(above)
        assert (closest.x, closest.y, closest.z) == pytest.approx(tuple(query_point), abs=1e-3)
        edge = surface(0, 1.65)
        outside = field.closest_point(Vector3(edge.x - 3, edge.y, edge.z))
        assert (outside.x, outside.y, outside.z) == pytest.approx(tuple(edge), abs=1e-3)

        _physics_play.frames(89, 0.02)
        # With X/Z fixed, the sphere center's vertical offset from the plane
        # is radius * |(-slope_x, 1, -slope_z)|, rather than just its radius.
        expected_y = landing.y + radius * normal_length
        assert body.position.y == pytest.approx(expected_y, abs=0.04)
        assert abs(body.velocity.y) < 0.1

        # A normal runtime sample edit must publish a replacement collision
        # revision; neither backend may keep querying its original terrain.
        field.set_heights([value + 0.1 for value in heights], 4)
        Physics.sync_transforms()
        updated = Physics.raycast(origin, Vector3(0, -1, 0), 20)
        assert updated is not None and updated.collider.component_id == field.component_id
        assert updated.point.y == pytest.approx(query_point.y + 0.4, abs=1e-3)
