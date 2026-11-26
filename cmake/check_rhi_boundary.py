"""Fail closed when renderer code outside the Vulkan backend depends on Vulkan.

Two boundaries are enforced over ``cpp/infernux/function/renderer``:

* ``rhi/`` is the backend-neutral interface. It must not mention Vulkan at
  all: no Vulkan/VMA/volk include, no ``vk/`` backend include, no ``Vk*``
  type and no ``vk*`` call. It has no allowlist.
* Every other renderer directory except the ``vk/`` backend must not include
  Vulkan/VMA/volk headers or call ``vk*`` entry points directly. The files
  that still do are listed in ``ALLOWED`` with the reason they still do. An
  allowlisted file that no longer violates is reported as stale so the list
  only shrinks.

Comments are ignored so documentation may name Vulkan concepts.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_SOURCES = {".h", ".hpp", ".cpp", ".inl"}
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_VULKAN_HEADER = re.compile(r'#\s*include\s*[<"](?:vulkan/[^>"]*|vk_mem_alloc\.h|volk\.h)[>"]')
_VULKAN_CALL = re.compile(r"(?<![A-Za-z0-9_:.>])vk[A-Z][A-Za-z0-9]*\s*\(")
_RHI_FORBIDDEN = re.compile(
    r'#\s*include\s*[<"](?:vulkan/|vk_mem_alloc\.h|volk\.h|(?:function/renderer/)?vk/)'
    r"|\bVk[A-Z][A-Za-z0-9_]*|\bVK_[A-Z0-9_]+|(?<![A-Za-z0-9_:.>])vk[A-Z][A-Za-z0-9]*\s*\("
)

_VULKAN_UNIT = "Vulkan implementation unit at the renderer root; belongs in vk/"
_DIRECT_RECORDING = "records Vulkan commands directly; not yet migrated to the RHI command interface"
_VULKAN_TYPES_IN_API = "exposes Vulkan handle types in its interface; not yet migrated to RHI handles"

# Paths are relative to cpp/infernux/function/renderer. Each entry is a
# current violation and the reason it is tolerated; remove an entry when the
# file is migrated (the check reports stale entries).
ALLOWED: dict[str, str] = {
    "InxVkCoreModular.cpp": _VULKAN_UNIT,
    "MaterialDescriptor.cpp": _VULKAN_UNIT + " (descriptor set writes)",
    "MaterialDescriptor.h": _VULKAN_TYPES_IN_API,
    "MaterialPipelineManager.cpp": _VULKAN_UNIT + " (pipeline and shader module creation)",
    "MaterialPipelineManager.h": _VULKAN_TYPES_IN_API,
    "VkCoreDraw.cpp": _VULKAN_UNIT,
    "VkCoreGlobals.cpp": _VULKAN_UNIT,
    "VkCoreMaterial.cpp": _VULKAN_UNIT,
    "VkCorePose.cpp": _VULKAN_UNIT,
    "VkCoreShadow.cpp": _VULKAN_UNIT,
    "VkCoreTexture.cpp": _VULKAN_UNIT,
    "VkSceneMeshVisibility.cpp": _VULKAN_UNIT,
    "VkShaderCache.h": _VULKAN_UNIT,
    "VkTextureCache.h": _VULKAN_UNIT,
    "VulkanFrameSubmission.h": _VULKAN_UNIT,
    "VertexInputFilter.h": _VULKAN_TYPES_IN_API + " (VkVertexInput* descriptions)",
    "shader/ShaderProgram.cpp": _VULKAN_UNIT + " (descriptor/pipeline layouts, shader modules)",
    "shader/ShaderProgram.h": _VULKAN_TYPES_IN_API,
    "shader/ShaderReflection.h": _VULKAN_TYPES_IN_API + " (VkDescriptorSetLayoutBinding)",
    "GameScreenOutputs.h": _DIRECT_RECORDING + " (screen output copies)",
    "OutlineRenderer.cpp": _DIRECT_RECORDING,
    "OutlineRenderer.h": _VULKAN_TYPES_IN_API,
    "SceneGraphLowering.cpp": _DIRECT_RECORDING + " (attachment clears)",
    "ScenePickingService.cpp": _DIRECT_RECORDING + " (picking readback)",
    "ScenePickingService.h": _VULKAN_TYPES_IN_API,
    "SceneRenderGraph.cpp": _DIRECT_RECORDING + " (barriers and clears)",
    "SceneRenderTarget.cpp": _DIRECT_RECORDING + " (layout barriers)",
    "SceneRenderTarget.h": _VULKAN_TYPES_IN_API,
    "particle/ParticleGpuSystemManager.cpp": _DIRECT_RECORDING + " (compute barriers)",
    "particle/ParticleGpuSystemManager.h": _VULKAN_TYPES_IN_API,
    "gui/InxGUI.cpp": "ImGui Vulkan backend owner (device idle before backend teardown)",
    "gui/InxGUI.h": "ImGui Vulkan backend owner",
    "gui/InxScreenUIRenderer.h": _VULKAN_TYPES_IN_API + " (screen UI buffers)",
    "gui/backend/ImGuiTextureOwnership.h": "ImGui Vulkan backend extension (VkDescriptorSet textures)",
    "gui/GPUMaterialPreview.cpp": _DIRECT_RECORDING + " (editor material preview)",
    "gui/GPUMeshPreview.cpp": _DIRECT_RECORDING + " (editor mesh preview)",
    "gui/PreviewDisplay.cpp": _DIRECT_RECORDING + " (editor preview viewport)",
}


def _sources(directory: Path):
    return sorted(path for path in directory.rglob("*") if path.suffix in _SOURCES)


def check(root: Path) -> list[str]:
    renderer = root / "cpp" / "infernux" / "function" / "renderer"
    errors: list[str] = []
    for path in _sources(renderer / "rhi"):
        if _RHI_FORBIDDEN.search(_COMMENT.sub("", path.read_text(encoding="utf-8"))):
            errors.append(f"{path.relative_to(root).as_posix()}: Vulkan reference in the backend-neutral RHI")
    violating: set[str] = set()
    for path in _sources(renderer):
        relative = path.relative_to(renderer).as_posix()
        if relative.startswith(("vk/", "rhi/")):
            continue
        text = _COMMENT.sub("", path.read_text(encoding="utf-8"))
        kinds = [name for name, pattern in (("Vulkan header", _VULKAN_HEADER), ("vk* call", _VULKAN_CALL))
                 if pattern.search(text)]
        if not kinds:
            continue
        violating.add(relative)
        if relative not in ALLOWED:
            errors.append(f"{path.relative_to(root).as_posix()}: {' and '.join(kinds)} outside the vk/ backend")
    for relative in sorted(set(ALLOWED) - violating):
        errors.append(f"cpp/infernux/function/renderer/{relative}: stale RHI boundary allowlist entry")
    return errors


def main(root: Path) -> int:
    errors = check(root)
    if errors:
        print("RHI boundary violation:", file=sys.stderr)
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"RHI boundary check passed ({len(ALLOWED)} allowlisted legacy Vulkan files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parents[1]))
