from __future__ import annotations

from typing import Any, Optional
from infernux.lib import Vector3
from infernux.components.builtin_component import BuiltinComponent
from .rigidbody import Rigidbody

class HingeJoint(BuiltinComponent):
    """A single-axis Rigidbody hinge connected to another body or the world."""
    _cpp_type_name: str
    anchor: Any
    axis: Any
    connected_body: Optional[Rigidbody]
    use_limits: bool
    minimum_angle: float
    maximum_angle: float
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
    motor_enabled: bool
    motor_target_angle: float
    motor_stiffness: float
    motor_damping: float
    motor_max_torque: float
    joint_damping: float
    friction_torque: float
    armature: float
    @property
    def current_angle(self) -> float: ...
    @property
    def current_angular_velocity(self) -> float: ...
    def on_draw_gizmos_selected(self) -> None: ...
