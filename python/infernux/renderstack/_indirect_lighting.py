"""Authoring settings shared by the built-in raster pipelines."""

from infernux.components.fields import serialized_field
from infernux.renderstack._platform_quality import mobile_profile_active
from infernux.renderstack._serialized_field_mixin import SerializedFieldCollectorMixin
from infernux.renderstack.ray_tracer import RayTracingContext, RayTracingQuality


class IndirectLightingParameters(SerializedFieldCollectorMixin):
    def __setattr__(self, name, value):
        if name in {"global_illumination", "ray_quality"} and not getattr(self, "_inf_deserializing", False):
            owner = getattr(self, "_render_stack", None)
            if owner is not None and owner._pipeline is self:
                owner.set_pipeline_parameter(name, value)
                return
            previous = getattr(self, name)
            super().__setattr__(name, value)
            if previous != getattr(self, name) and hasattr(self, "_standalone_graphs"):
                self._standalone_graphs.clear()
                self._standalone_rejected_textures.clear()
                self._standalone_desc = None
            return
        super().__setattr__(name, value)

    ssao: bool = serialized_field(
        default=False, header="renderstack.ssao", display_name_key="renderstack.lighting_enabled",
        info_text="renderstack.ssao_dependency",
    )
    ssao_strength: float = serialized_field(
        default=0.5, range=(0.0, 8.0), slider=False, display_name_key="renderstack.ssao_strength",
    )
    ssao_contrast: float = serialized_field(
        default=1.0, range=(0.25, 8.0), slider=False, display_name_key="renderstack.ssao_contrast",
    )
    ssao_radius: float = serialized_field(
        default=0.5, range=(0.05, 4.0), slider=False, display_name_key="renderstack.ssao_radius",
    )
    ssao_min_visibility: float = serialized_field(
        default=0.4, range=(0.0, 1.0), slider=False, display_name_key="renderstack.ssao_min_visibility",
        tooltip="renderstack.ssao_min_visibility_hint",
    )
    ssao_contact_offset: float = serialized_field(
        default=0.1, range=(0.0, 0.5), slider=False, display_name_key="renderstack.ssao_contact_offset",
        tooltip="renderstack.ssao_contact_offset_hint",
    )
    global_illumination: bool = serialized_field(
        default=False, header="renderstack.global_illumination", display_name_key="renderstack.lighting_enabled",
    )
    gi_intensity: float = serialized_field(
        default=1.0, range=(0.0, 4.0), slider=True, display_name_key="renderstack.gi_intensity",
    )
    gi_saturation: float = serialized_field(
        default=1.0, range=(0.0, 1.0), slider=True, display_name_key="renderstack.gi_saturation",
    )
    ray_quality: RayTracingQuality = serialized_field(
        default=RayTracingQuality.HIGH, display_name_key="renderstack.ray_quality",
        enum_labels=("renderstack.ray_lightweight", "renderstack.ray_standard", "renderstack.ray_high"),
    )

    @property
    def _ambient_visibility_radius(self) -> float:
        return self.ssao_radius

    @property
    def _ambient_visibility_enabled(self):
        return self.ssao or (self.global_illumination and not mobile_profile_active())

    def _ray_context(self, graph, surface, geometry):
        return RayTracingContext(
            graph, surface=surface, geometry=geometry,
            quality=self.ray_quality, gi_intensity=self.gi_intensity, gi_saturation=self.gi_saturation,
            ssao_strength=self.ssao_strength, ssao_contrast=self.ssao_contrast,
            ssao_min_visibility=self.ssao_min_visibility, ssao_contact_offset=self.ssao_contact_offset,
            use_ambient_visibility=self.ssao or not mobile_profile_active(),
        )
