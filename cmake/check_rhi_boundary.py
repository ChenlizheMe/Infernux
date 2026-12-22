"""Keep Vulkan out of the engine core and shared renderer code, and track
native runtime debt.

No Vulkan references are allowed outside ``vk/``; that includes the engine
lifecycle translation units in ``cpp/infernux/`` itself. The high-level native
``vk/runtime/`` implementation must stay within its checked-in per-file
limits. The low-level Vulkan backend implements the native API and is
outside this check.

* No Vulkan, VMA, volk, ``imgui_impl_vulkan``, or ``vk/`` backend ``#include``
* No ``vk::`` namespace symbols
* No ``Vk*`` handle/struct/enum types or ``VK_*`` constants
* No ``vk*(`` entry-point calls

Comments and C++ raw string literals are ignored so documentation and embedded
shader source text may name concepts freely.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_SOURCES = {".h", ".hpp", ".cpp", ".inl"}
_STRIP = re.compile(r'//[^\n]*|/\*.*?\*/|R"([A-Za-z0-9_]*)\(.*?\)\1"', re.S)
_VULKAN_HEADER = re.compile(
    r'#\s*include\s*[<"](?:vulkan/[^>"]*|vk_mem_alloc\.h|volk\.h|imgui_impl_vulkan\.h|(?:(?:\.\./)*|function/renderer/)vk/[^>"]*)[>"]'
)
_VULKAN_SYMBOL = re.compile(r"\bvk::|\bVk[A-Z][A-Za-z0-9_]*|\bVK_[A-Z0-9_]+")
_VULKAN_CALL = re.compile(r"\bvk[A-Z][A-Za-z0-9_]*\s*\(")
_RUNTIME_BUDGET = "rhi_runtime_vulkan_budget.json"
_PATTERNS = {
    "headers": _VULKAN_HEADER,
    "calls": _VULKAN_CALL,
    "symbols": _VULKAN_SYMBOL,
}


def _sources(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.rglob("*") if path.suffix in _SOURCES)


def _vulkan_references(path: Path) -> dict[str, int]:
    text = _STRIP.sub("", path.read_text(encoding="utf-8"))
    return {kind: len(pattern.findall(text)) for kind, pattern in _PATTERNS.items()}


def audit(root: Path) -> tuple[list[str], dict[str, dict[str, int]]]:
    renderer = root / "cpp" / "infernux" / "function" / "renderer"
    engine_core = root / "cpp" / "infernux"
    budget_path = root / "cmake" / _RUNTIME_BUDGET
    budget = json.loads(budget_path.read_text(encoding="utf-8")) if budget_path.exists() else {}
    errors: list[str] = []
    debt = {}

    # The engine lifecycle and platform layer own the backend-neutral boundary.
    # A new Vulkan include here would make the Web Player depend on a desktop
    # backend again.
    for path in sorted(engine_core.glob("*")):
        if path.suffix not in _SOURCES:
            continue
        counts = _vulkan_references(path)
        for kind, count in counts.items():
            if count:
                errors.append(f"{path.relative_to(root).as_posix()}: Vulkan {kind} {count} exceeds limit 0")
    for path in _sources(root / "cpp" / "infernux" / "platform"):
        counts = _vulkan_references(path)
        for kind, count in counts.items():
            if count:
                errors.append(f"{path.relative_to(root).as_posix()}: Vulkan {kind} {count} exceeds limit 0")

    for path in _sources(renderer):
        relative = path.relative_to(renderer).as_posix()
        runtime = relative.startswith("vk/runtime/")
        if relative.startswith("vk/") and not runtime:
            continue
        counts = _vulkan_references(path)
        if runtime and any(counts.values()):
            debt[relative] = counts
        for kind, count in counts.items():
            limit = budget.get(relative, {}).get(kind, 0) if runtime else 0
            if count > limit:
                errors.append(f"{path.relative_to(root).as_posix()}: Vulkan {kind} {count} exceeds limit {limit}")
    return errors, debt


def check(root: Path) -> list[str]:
    return audit(root)[0]


def main(root: Path) -> int:
    errors, debt = audit(root)
    if errors:
        print("RHI boundary violation:", file=sys.stderr)
        print("\n".join(errors), file=sys.stderr)
        return 1
    refs = sum(sum(counts.values()) for counts in debt.values())
    print(f"RHI boundary check passed. Engine core, platform layer and shared renderer have zero Vulkan references. "
          f"vk/runtime has {refs} tracked references in {len(debt)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(__file__).resolve().parents[1]))
