from __future__ import annotations

from typing import Any, List, Optional, Union

from infernux.components.builtin_component import BuiltinComponent
from infernux.graph.ramp import Gradient

class Light(BuiltinComponent):
    """A Light component that illuminates the scene."""

    _cpp_type_name: str
    _component_category_: str
    _always_show: bool
    _gizmo_icon_color: tuple[float, float, float]

    # ---- CppProperty fields as properties ----

    @property
    def light_type(self) -> int:
        """The type of light (Directional, Point, or Spot)."""
        ...
    @light_type.setter
    def light_type(self, value: int) -> None: ...

    @property
    def color(self) -> List[float]:
        """The color of the light."""
        ...
    @color.setter
    def color(self, value: Union[List[float], tuple[float, ...]]) -> None: ...

    @property
    def color_mode(self) -> int: ...
    @color_mode.setter
    def color_mode(self, value: int) -> None: ...

    @property
    def use_color_temperature(self) -> bool: ...
    @use_color_temperature.setter
    def use_color_temperature(self, value: bool) -> None: ...

    @property
    def color_temperature(self) -> float: ...
    @color_temperature.setter
    def color_temperature(self, value: float) -> None: ...

    @property
    def effective_color(self) -> List[float]: ...

    @property
    def effective_linear_color(self) -> List[float]: ...

    @property
    def intensity(self) -> float:
        """The brightness of the light."""
        ...
    @intensity.setter
    def intensity(self, value: float) -> None: ...

    @property
    def range(self) -> float:
        """The range of the light in world units."""
        ...
    @range.setter
    def range(self, value: float) -> None: ...

    @property
    def spot_angle(self) -> float:
        """The inner cone angle of the spot light in degrees."""
        ...
    @spot_angle.setter
    def spot_angle(self, value: float) -> None: ...

    @property
    def outer_spot_angle(self) -> float:
        """The outer cone angle of the spot light in degrees."""
        ...
    @outer_spot_angle.setter
    def outer_spot_angle(self, value: float) -> None: ...

    @property
    def shadows(self) -> int:
        """The shadow casting mode of the light."""
        ...
    @shadows.setter
    def shadows(self, value: int) -> None: ...

    @property
    def shadow_strength(self) -> float:
        """The strength of the shadows cast by this light."""
        ...
    @shadow_strength.setter
    def shadow_strength(self, value: float) -> None: ...

    @property
    def shadow_bias(self) -> float:
        """Bias value to reduce shadow acne artifacts."""
        ...

    @property
    def shadow_normal_bias(self) -> float: ...

    @property
    def shadow_softness(self) -> float: ...
    @shadow_softness.setter
    def shadow_softness(self, value: float) -> None: ...

    @property
    def sun(self) -> bool: ...
    @sun.setter
    def sun(self, value: bool) -> None: ...

    @property
    def sun_color_gradient(self) -> Gradient:
        """The Sun's linear color over 24 hours; replaces ``color`` while this is the Sun."""
        ...
    @sun_color_gradient.setter
    def sun_color_gradient(self, value: Gradient) -> None: ...

    @property
    def time_of_day(self) -> float:
        """Hour (0-24) picking the Sun's and the sky's colors; the direction stays the transform's."""
        ...
    @time_of_day.setter
    def time_of_day(self, value: float) -> None: ...

    @property
    def affect_geometry(self) -> bool: ...
    @affect_geometry.setter
    def affect_geometry(self, value: bool) -> None: ...

    @property
    def affect_particles(self) -> bool: ...
    @affect_particles.setter
    def affect_particles(self, value: bool) -> None: ...

    # ---- Methods ----

    def serialize(self) -> str:
        """Serialize the component to a JSON string."""
        ...

    def on_draw_gizmos_selected(self) -> None:
        """Draw a type-specific gizmo when the light is selected."""
        ...
