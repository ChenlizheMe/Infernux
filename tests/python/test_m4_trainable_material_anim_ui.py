"""Runtime UI material and tensor image tests."""

import numpy as np
from infernux import nn
from infernux.ui import UIImage
from infernux.ui.ui_render_dispatch import _bind_runtime_material


def test_neural_ui_runtime_material_and_tensor_image() -> None:
    # Bind runtime materials that have no asset GUID.
    recorded_bindings: list[tuple] = []

    class _MockRenderer:
        def set_material_binding(self, *args):
            recorded_bindings.append(args)

    class _MockRuntimeMaterial:
        guid = ""  # Runtime-created Material has empty disk GUID
        is_builtin = False
        runtime_key = "runtime-material:42"
        shader_name = "custom_ui_holo"
        vert_shader_name = "ui_vert"
        frag_shader_name = "ui_holo_frag"

        def get_version(self):
            return 3

        def get_render_state(self):
            return object()

    _bind_runtime_material(
        _MockRenderer(),
        "screen_list",
        {"_native": _MockRuntimeMaterial(), "color": [0.2, 0.8, 1.0, 1.0]},
    )
    assert len(recorded_bindings) == 1
    assert recorded_bindings[0][1] == "runtime-material:42"
    assert recorded_bindings[0][2] == 3

    # B. UIImage.set_tensor zero-copy RGBA8 & normalized float32 tensor display
    img = UIImage()
    rgba_np = np.random.randint(0, 256, size=(32, 48, 4), dtype=np.uint8)
    rgba_tensor = nn.Tensor(rgba_np, dtype=nn.uint8)
    tsrc = img.set_tensor(rgba_tensor)
    assert img._image_texture_source() is tsrc
    assert tsrc.width == 48 and tsrc.height == 32 and tsrc.channels == 4
    out_view = tsrc.to_rgba8_view_or_array()
    assert np.shares_memory(out_view, rgba_tensor.numpy())  # The image aliases the input storage.

    # Update with CHW float32 neural feature map (auto-normalized)
    chw_feat = nn.Tensor(np.linspace(-2.0, 2.0, 3 * 16 * 24, dtype=np.float32).reshape(3, 16, 24))
    tsrc2 = img.set_tensor(chw_feat, normalize=True)
    rgba_from_chw = tsrc2.to_rgba8_view_or_array()
    assert rgba_from_chw.shape == (16, 24, 4) and rgba_from_chw.dtype == np.uint8
    assert rgba_from_chw.min() == 0 and rgba_from_chw.max() == 255
