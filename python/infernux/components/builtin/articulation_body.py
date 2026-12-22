"""
ArticulationBody — Python BuiltinComponent wrapper for C++ ArticulationBody.

Represents a generalized-coordinate articulated link in a reduced-coordinate
hierarchy (immovable or floating-base root plus Fixed, Revolute, Prismatic,
or Spherical child joints).
"""

from __future__ import annotations

from enum import IntEnum

from infernux.components.builtin_component import CppProperty
from infernux.math.coerce import coerce_vec3

from .rigidbody import Rigidbody


class ArticulationJointType(IntEnum):
    """Generalized-coordinate inbound joint kinds for ArticulationBody."""

    Fixed = 0
    Revolute = 1
    Prismatic = 2
    Spherical = 3


class ArticulationBody(Rigidbody):
    """Python wrapper for the C++ ArticulationBody component."""

    _cpp_type_name = "ArticulationBody"
    _component_user_addable_ = True
    _component_category_ = "Physics"

    joint_type = CppProperty.from_native("ArticulationBody", "joint_type")
    joint_type.metadata.enum_type = ArticulationJointType
    immovable = CppProperty.from_native("ArticulationBody", "immovable")
    anchor_position = CppProperty.from_native("ArticulationBody", "anchor_position")
    joint_axis = CppProperty.from_native("ArticulationBody", "joint_axis")
    stiffness = CppProperty.from_native("ArticulationBody", "stiffness")
    damping = CppProperty.from_native("ArticulationBody", "damping")
    target_position = CppProperty.from_native("ArticulationBody", "target_position")
    armature = CppProperty.from_native("ArticulationBody", "armature")
    use_limits = CppProperty.from_native("ArticulationBody", "use_limits")
    lower_limit = CppProperty.from_native("ArticulationBody", "lower_limit")
    upper_limit = CppProperty.from_native("ArticulationBody", "upper_limit")

    @property
    def is_root(self) -> bool:
        """Return whether this link is the root of its articulation tree."""
        return bool(self._require_cpp_component().is_root)

    @property
    def dof_count(self) -> int:
        """Return the number of generalized velocity coordinates owned by this link."""
        return int(self._require_cpp_component().dof_count)

    def set_anchor_and_axis(self, anchor, axis) -> None:
        """Update local joint anchor and normalized axis."""
        cpp = self._require_cpp_component()
        cpp.anchor_position = coerce_vec3(anchor)
        cpp.joint_axis = coerce_vec3(axis)
