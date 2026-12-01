from typing import Optional
from infernux.lib import Vector3
from infernux.components.builtin_component import BuiltinComponent
from .rigidbody import Rigidbody

class DistanceJoint(BuiltinComponent):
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
    connected_anchor: Vector3
    auto_distance: bool
    minimum_distance: float
    maximum_distance: float
    stiffness: float
    damping: float
    @property
    def current_distance(self) -> float: ...
    def set_limits(self, minimum: float, maximum: float) -> None: ...
