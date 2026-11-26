"""The RHI boundary check covers renderer code outside the Vulkan backend."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _checker():
    spec = importlib.util.spec_from_file_location("check_rhi_boundary", _ROOT / "cmake/check_rhi_boundary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tree(tmp_path, files):
    renderer = tmp_path / "cpp/infernux/function/renderer"
    for relative, text in files.items():
        (renderer / relative).parent.mkdir(parents=True, exist_ok=True)
        (renderer / relative).write_text(text, encoding="utf-8")
    return tmp_path


def test_repository_passes_the_rhi_boundary_check():
    assert _checker().check(_ROOT) == []


def test_renderer_sources_outside_vk_may_not_include_vulkan_or_call_vk(tmp_path, monkeypatch):
    checker = _checker()
    monkeypatch.setattr(checker, "ALLOWED", {})
    root = _tree(tmp_path, {
        "vk/Backend.cpp": "#include <vulkan/vulkan.h>\nvoid f(){ vkCmdDraw(c,1,1,0,0); }\n",
        "Neutral.cpp": "// vkCmdDraw( is only documentation here\nint g();\n",
        "Header.h": "#include <vulkan/vulkan.h>\n",
        "gui/Direct.cpp": "void f(){ vkCmdDraw(c,1,1,0,0); }\n",
        "rhi/RhiThing.h": "struct X { VkBuffer buffer; };\n",
    })
    errors = checker.check(root)
    assert any("renderer/Header.h: Vulkan header" in error for error in errors)
    assert any("renderer/gui/Direct.cpp: vk* call" in error for error in errors)
    assert any("renderer/rhi/RhiThing.h" in error for error in errors)
    assert not any("vk/Backend.cpp" in error or "Neutral.cpp" in error for error in errors)


def test_allowlist_entries_must_still_be_violations(tmp_path, monkeypatch):
    checker = _checker()
    monkeypatch.setattr(checker, "ALLOWED", {"Migrated.cpp": "reason"})
    root = _tree(tmp_path, {"Migrated.cpp": "int f();\n"})
    assert checker.check(root) == ["cpp/infernux/function/renderer/Migrated.cpp: stale RHI boundary allowlist entry"]
