from typing import Optional
from infernux.lib import Vector3
from infernux.components.builtin_component import BuiltinComponent
from .rigidbody import Rigidbody

class FixedJoint(BuiltinComponent):
    anchor: Vector3
    connected_body: Optional[Rigidbody]
    enable_collision: bool
    break_force: float
    break_torque: float
    report_reaction: bool
    @property
    def is_broken(self) -> bool: ...
    @property
    def reaction_force(self) -> Vector3 | None: ...
    @property
    def reaction_torque(self) -> Vector3 | None: ...
