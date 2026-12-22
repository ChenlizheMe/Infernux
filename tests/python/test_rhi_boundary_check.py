"""Shared code must stay neutral and native runtime debt cannot grow unnoticed."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _checker():
    spec = importlib.util.spec_from_file_location("check_rhi_boundary", _ROOT / "cmake/check_rhi_boundary.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    renderer = tmp_path / "cpp/infernux/function/renderer"
    for relative, text in files.items():
        target = renderer / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return tmp_path


def test_repository_respects_rhi_boundary_and_runtime_limits():
    checker = _checker()
    assert checker.check(_ROOT) == []


def test_renderer_sources_outside_vk_reject_all_vulkan_headers_types_symbols_and_calls(tmp_path: Path):
    checker = _checker()
    root = _tree(
        tmp_path,
        {
            "vk/Backend.cpp": "#include <vulkan/vulkan.h>\nvoid f(){ vkCmdDraw(c,1,1,0,0); }\n",
            "vk/runtime/Host.cpp": "#include \"../RenderGraph.h\"\nVkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;\n",
            "Neutral.cpp": "// vkCmdDraw( and VkBuffer are only documentation comments here\nint g();\n",
            "Header.h": "#include <vulkan/vulkan.h>\n",
            "VkBackendInclude.h": '#include "vk/RenderGraph.h"\n',
            "gui/Direct.cpp": "void f(){ vkCmdDraw(c,1,1,0,0); }\n",
            "rhi/RhiThing.h": "struct X { VkBuffer buffer; };\n",
            "NamespaceLeak.h": "namespace infernux { using T = vk::DeviceConfig; }\n",
            "MacroLeak.cpp": "constexpr int x = VK_SAMPLE_COUNT_4_BIT;\n",
        },
    )
    errors = checker.check(root)
    assert any("renderer/Header.h:" in error for error in errors)
    assert any("renderer/VkBackendInclude.h:" in error for error in errors)
    assert any("renderer/gui/Direct.cpp:" in error for error in errors)
    assert any("renderer/rhi/RhiThing.h:" in error for error in errors)
    assert any("renderer/NamespaceLeak.h:" in error for error in errors)
    assert any("renderer/MacroLeak.cpp:" in error for error in errors)
    assert any("vk/runtime/Host.cpp:" in error for error in errors)
    assert not any("vk/Backend.cpp" in error or "Neutral.cpp" in error for error in errors)


def test_runtime_limits_are_per_file_and_reference_kind(tmp_path: Path):
    root = _tree(tmp_path, {"vk/runtime/Host.cpp": "void f(){ api->vkCmdDraw(c,1,1,0,0); }"})
    budget = root / "cmake/rhi_runtime_vulkan_budget.json"
    budget.parent.mkdir()
    budget.write_text('{"vk/runtime/Host.cpp": {"calls": 1}}', encoding="utf-8")
    assert not _checker().check(root)
    path = root / "cpp/infernux/function/renderer/vk/runtime/Host.cpp"
    path.write_text(path.read_text(encoding="utf-8") + "\nVkBuffer buffer;\n", encoding="utf-8")
    assert _checker().check(root) == [
        "cpp/infernux/function/renderer/vk/runtime/Host.cpp: Vulkan symbols 1 exceeds limit 0"
    ]
