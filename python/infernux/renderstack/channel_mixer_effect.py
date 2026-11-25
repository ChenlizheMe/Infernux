"""Mix the linear HDR color channels before tone mapping."""

from infernux.components.fields import serialized_field
from infernux.math import Vector3
from infernux.rendergraph.graph import Format
from infernux.renderstack.fullscreen_effect import FullScreenEffect


class ChannelMixerEffect(FullScreenEffect):
    """Set the RGB input percentages for each output channel."""

    name = "Channel Mixer"
    injection_point = "before_post_process"
    default_order = 220
    menu_path = "Post-processing/Channel Mixer"

    red_output: Vector3 = serialized_field(default=Vector3(100, 0, 0), range=(-200, 200))
    green_output: Vector3 = serialized_field(default=Vector3(0, 100, 0), range=(-200, 200))
    blue_output: Vector3 = serialized_field(default=Vector3(0, 0, 100), range=(-200, 200))

    def get_shader_list(self) -> list[str]:
        return ["infernux/post/channel_mixer"]

    def get_pass_parameters(self):
        return ({
            name: (value.x * 0.01, value.y * 0.01, value.z * 0.01)
            for name, value in (
                ("red_output", self.red_output),
                ("green_output", self.green_output),
                ("blue_output", self.blue_output),
            )
        },)

    def setup_passes(self, graph, bus) -> None:
        (params,) = self.get_pass_parameters()
        self.apply_single_source_effect(
            graph,
            bus,
            output_name="_channel_mixer_out",
            pass_name="ChannelMixer_Apply",
            shader_name="infernux/post/channel_mixer",
            format=Format.RGBA16_SFLOAT,
            params=params,
        )
