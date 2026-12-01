"""Generate or verify deterministic CMake C++ source manifests (replacing GLOB_RECURSE)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "cmake" / "InfernuxSourceManifest.cmake"


def _posix_rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _collect_sorted(patterns: list[tuple[Path, str]]) -> list[str]:
    found: set[str] = set()
    for base, glob_pat in patterns:
        for p in base.rglob(glob_pat):
            if p.is_file():
                found.add(_posix_rel(p))
    return sorted(found)


def build_manifest_text() -> str:
    cpp_infernux = REPO_ROOT / "cpp" / "infernux"
    cpp_bindings = REPO_ROOT / "cpp" / "bindings" / "python"

    all_runtime = _collect_sorted([(cpp_infernux, "*.cpp"), (cpp_infernux, "*.h")])
    bindings = [
        p
        for p in _collect_sorted([(cpp_bindings, "*.cpp")])
        if p != "cpp/bindings/python/BindingInfernuxBootstrap.cpp"
    ]
    foundation = _collect_sorted(
        [
            (cpp_infernux / "core", "*.cpp"),
            (cpp_infernux / "core", "*.h"),
            (cpp_infernux / "platform" / "filesystem", "*.cpp"),
            (cpp_infernux / "platform" / "filesystem", "*.h"),
        ]
    )
    vk_backend = [
        p
        for p in _collect_sorted(
            [
                (cpp_infernux / "function" / "renderer" / "vk", "*.cpp"),
                (cpp_infernux / "function" / "renderer" / "vk", "*.h"),
            ]
        )
        if "/renderer/vk/runtime/" not in p
    ]
    headers = _collect_sorted([(cpp_infernux, "*.h")])
    include_dirs = sorted({str(Path(h).parent.as_posix()) for h in headers})

    def fmt_list(var_name: str, items: list[str]) -> str:
        body = "\n".join(f'    "${{CMAKE_SOURCE_DIR}}/{item}"' for item in items)
        return f"set({var_name}\n{body}\n)\n"

    parts = [
        "# Auto-verified explicit C++ source manifest (eliminates non-deterministic GLOB_RECURSE).\n"
        "# Regenerate after adding/removing C++ files: python cmake/check_source_manifest.py --write\n\n",
        fmt_list("INFERNUX_ALL_CPP_RUNTIME_FILES", all_runtime),
        "\n",
        fmt_list("BINDING_SOURCES", bindings),
        "\n",
        fmt_list("INFERNUX_FOUNDATION_SOURCES", foundation),
        "\n",
        fmt_list("INFERNUX_VULKAN_BACKEND_SOURCES", vk_backend),
        "\n",
        fmt_list("INFERNUX_INCLUDE_DIRS", include_dirs),
    ]
    return "".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Write cmake/InfernuxSourceManifest.cmake")
    args = parser.parse_args()

    expected = build_manifest_text()
    if args.write:
        MANIFEST_PATH.write_text(expected, encoding="utf-8", newline="\n")
        print(f"Wrote {MANIFEST_PATH}")
        return 0

    if not MANIFEST_PATH.is_file():
        print(
            f"ERROR: Missing {MANIFEST_PATH}. Run: python cmake/check_source_manifest.py --write",
            file=sys.stderr,
        )
        return 1

    actual = MANIFEST_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    if actual != expected:
        print(
            "ERROR: cmake/InfernuxSourceManifest.cmake is out of sync with C++ sources on disk.\n"
            "Run `python cmake/check_source_manifest.py --write` and stage all new/removed C++ files.",
            file=sys.stderr,
        )
        return 1

    print("C++ source manifest check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
