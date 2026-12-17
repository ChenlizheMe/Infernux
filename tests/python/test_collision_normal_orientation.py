"""Collision normals point from the other collider towards the receiver."""

import pytest

from infernux.components import InxComponent
from infernux.lib import Vector3
from tests.python.test_integration_physics import _collider_authoring_project, _physics_play, simulation


class ContactNormalProbe(InxComponent):
    def awake(self):
        self.contacts = []
        self.colliders = []

    def on_collision_enter(self, collision):
        self.contacts.append(('enter', collision.contact_normal.to_tuple()))
        self.colliders.append((collision.collider_id, collision.collider.component_id))

    def on_collision_stay(self, collision):
        self.contacts.append(('stay', collision.contact_normal.to_tuple()))
        self.colliders.append((collision.collider_id, collision.collider.component_id))


@pytest.mark.parametrize('ball_first', [False, True])
def test_floor_contact_normal_matches_receiver_independent_of_body_order(simulation, ball_first):
    objects = {}
    for name in (('Ball', 'Floor') if ball_first else ('Floor', 'Ball')):
        owner = simulation.scene.create_game_object(name)
        if name == 'Ball':
            owner.transform.position = Vector3(0, 2, 0)
            owner.add_component('SphereCollider')
            owner.add_component('Rigidbody')
        else:
            owner.transform.position = Vector3(0, -.5, 0)
            owner.transform.local_scale = Vector3(20, 1, 20)
            owner.add_component('BoxCollider')
        objects[name] = owner.add_component(ContactNormalProbe)
    simulation.frames(60, .02)
    for name, direction in [('Ball', 1), ('Floor', -1)]:
        contacts = objects[name].contacts
        assert {phase for phase, _ in contacts} == {'enter', 'stay'}, (name, contacts)
        assert all(direct == wrapped != 0 for direct, wrapped in objects[name].colliders)
        for phase, normal in contacts:
            assert normal == pytest.approx((0, direction, 0), abs=.001), (name, phase, normal)
