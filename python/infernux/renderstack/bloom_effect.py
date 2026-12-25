"""HDR bloom with a soft-knee prefilter and a progressive mip pyramid."""

from __future__ import annotations

from typing import TYPE_CHECKING

from infernux.renderstack.fullscreen_effect import FullScreenEffect
from infernux.components.fields import Color, serialized_field

if TYPE_CHECKING:
    from infernux.rendergraph.graph import RenderGraph
    from infernux.renderstack.resource_bus import ResourceBus


class BloomEffect(FullScreenEffect):
    """Blend a filtered bright-pass pyramid into scene-linear color."""

    name = "Bloom"
    injection_point = "before_post_process"
    default_order = 100
    menu_path = "Post-processing/Bloom"

    threshold: float = serialized_field(default=1.0, range=(0.0, 10.0), slider=False)
    intensity: float = serialized_field(default=0.8, range=(0.0, 5.0), slider=False)
    scatter: float = serialized_field(default=0.7, range=(0.0, 1.0), slider=False)
    clamp: float = serialized_field(default=65472.0, range=(0.0, 65472.0), slider=False)
    tint: Color = serialized_field(default=Color(1.0, 1.0, 1.0, 1.0), hdr=True)
    max_iterations: int = serialized_field(default=5, range=(1, 8), slider=False)

    def get_shader_list(self) -> list[str]:
        return [
            "infernux/post/bloom_prefilter",
            "infernux/post/bloom_downsample",
            "infernux/post/bloom_upsample",
            "infernux/post/bloom_composite",
        ]

    def get_pass_parameters(self):
        # Only max_iterations changes the pyramid topology. Include the
        # parameterless downsample passes so block indices stay aligned.
        steps = max(1, min(self.max_iterations, 8)) - 1
        return (
            {"threshold": self.threshold, "knee": 0.5, "clamp_max": self.clamp},
            *({} for _ in range(steps)),
            *({"scatter": self.scatter} for _ in range(steps)),
            {"intensity": self.intensity, "tint": tuple(self.tint)},
        )

    def setup_passes(self, graph: "RenderGraph", bus: "ResourceBus") -> None:
        from infernux.rendergraph.graph import Format

        color_in = bus.get("color")
        if color_in is None:
            return

        params = self.get_pass_parameters()
        iterations = len(params) // 2
        _tex = self.get_or_create_texture
        mips = [
            _tex(graph, f"_bloom_mip{i}", format=Format.RGBA16_SFLOAT, size_divisor=2 ** (i + 1))
            for i in range(iterations)
        ]
        with graph.add_pass("Bloom_Prefilter") as p:
            p.set_texture("source_tex", color_in)
            for name, value in params[0].items():
                p.set_param(name, value)
            p.write_color(mips[0])
            p.fullscreen_quad("infernux/post/bloom_prefilter")

        for i in range(1, iterations):
            with graph.add_pass(f"Bloom_Down{i}") as p:
                p.set_texture("source_tex", mips[i - 1])
                p.write_color(mips[i])
                p.fullscreen_quad("infernux/post/bloom_downsample")

        bloom = mips[-1]
        for i, up_params in zip(reversed(range(iterations - 1)), params[iterations:-1], strict=True):
            upsampled = _tex(graph, f"_bloom_up{i}", format=Format.RGBA16_SFLOAT, size_divisor=2 ** (i + 1))
            with graph.add_pass(f"Bloom_Up{i + 1}") as p:
                p.set_texture("source_tex", bloom)
                p.set_texture("destination_tex", mips[i])
                p.write_color(upsampled)
                p.set_param("scatter", up_params["scatter"])
                p.fullscreen_quad("infernux/post/bloom_upsample")
            bloom = upsampled

        # Prefilter and composite read the same original color. Composite
        # writes a separate output so effects can safely chain.
        color_out = _tex(graph, "_bloom_out", format=Format.RGBA16_SFLOAT)
        with graph.add_pass("Bloom_Composite") as p:
            p.set_texture("bloom_tex", bloom)
            p.set_texture("scene_color", color_in)
            p.write_color(color_out)
            for name, value in params[-1].items():
                p.set_param(name, value)
            p.fullscreen_quad("infernux/post/bloom_composite")

        bus.set("color", color_out)
