"""Native distance range or spring between two attachment points."""
from infernux.components.builtin_component import BuiltinComponent, CppProperty
from ._joint_fields import joint_fields, joint_motion_field, render_joint_inspector


class DistanceJoint(BuiltinComponent):
    _cpp_type_name = "DistanceJoint"
    _component_category_ = "Physics"
    (anchor, connected_body, enable_collision,
     break_force, break_torque, report_reaction) = joint_fields("DistanceJoint")
    connected_anchor = CppProperty.from_native("DistanceJoint", "connected_anchor")
    auto_distance = CppProperty.from_native("DistanceJoint", "auto_distance")
    minimum_distance = CppProperty.from_native("DistanceJoint", "minimum_distance")
    maximum_distance = CppProperty.from_native("DistanceJoint", "maximum_distance")
    stiffness = CppProperty.from_native("DistanceJoint", "stiffness")
    damping = CppProperty.from_native("DistanceJoint", "damping")
    current_distance = joint_motion_field("current_distance", "Current attachment-point separation in metres")

    def render_inspector(self, ctx):
        render_joint_inspector(ctx, self, ("current_distance",))

    def set_limits(self, minimum: float, maximum: float) -> None:
        """Set both non-negative metre limits in one operation."""
        self._require_cpp_component().set_limits(minimum, maximum)
