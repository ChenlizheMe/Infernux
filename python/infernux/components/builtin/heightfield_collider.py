"""Static terrain with normalized elevations and the usual Collider lifecycle.

The local X/Z footprint is centered on ``center``; Y is the base elevation.
``size.y`` scales each height in [0, 1]. Samples use row-major Z/X order.
Use an even square grid with at least four samples per side. An enabled
Rigidbody on the same physical actor is unsupported.
"""

from infernux.components.builtin.collider import Collider, _native_collider_properties
from infernux.components.builtin_component import CppProperty


class HeightfieldCollider(Collider):
    """A static square heightfield with immutable collision revisions."""

    _cpp_type_name = "HeightfieldCollider"

    center, is_trigger, physic_material = _native_collider_properties(_cpp_type_name)
    size = CppProperty.from_native(_cpp_type_name, "size")
    sample_count = CppProperty.from_native(_cpp_type_name, "sample_count")
    heights = CppProperty.from_native(_cpp_type_name, "heights")

    def set_heights(self, heights, sample_count):
        """Replace the full square sample grid in one shape update.

        Heights must be finite and normalized to [0, 1]. Setting ``heights``
        directly infers the square side length instead.
        """
        self._require_cpp_component().set_heights(heights, sample_count)
