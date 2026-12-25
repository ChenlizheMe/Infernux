"""Validate and stage the compatible payload selected by the export worker."""

from __future__ import annotations

import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path

from infernux.version import ENGINE_RELEASE, ENGINE_VERSION
from .player_package_native import extract_pack

DESKTOP_LAUNCH_FILES = (
    ("InfernuxPlayerHost.exe", "InfernuxPlayer.dll") if sys.platform == "win32" else ("InfernuxPlayerHost",)
)


def inspect_desktop_runtime(root: str) -> dict[str, object]:
    payload = Path(root)
    try:
        manifest = json.loads((payload / "Player.inxmanifest").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(
            "The platform plugin has no precompiled Player. Install the complete "
            "platform release, or rebuild the Player during export."
        ) from exc
    if not isinstance(manifest, dict):
        raise ValueError("Platform Player manifest must be an object")
    machine = platform.machine().casefold().replace("amd64", "x86_64")
    expected = {
        "engine_version": ENGINE_VERSION,
        "engine_release": ENGINE_RELEASE,
        "python_abi": f"cp{sys.version_info.major}{sys.version_info.minor}",
        "platform": sys.platform,
    }
    # A local build can change the Slang lowering contract without a version
    # bump. A mismatched Player would recompile the cooked shaders at runtime.
    from infernux.lib import _Infernux
    from infernux.plugins.platform_releases import PLAYER_SOURCE_REVISION

    if "shader_author_contract" in manifest:
        expected["shader_author_contract"] = _Infernux._shader_author_contract()
    if PLAYER_SOURCE_REVISION is not None:
        expected["engine_source_revision"] = PLAYER_SOURCE_REVISION
    if any(manifest.get(key) != value for key, value in expected.items()) or (
        str(manifest.get("machine", "")).casefold().replace("amd64", "x86_64") != machine
    ):
        differences = [f"{key}: {manifest.get(key)!r} != {value!r}"
                       for key, value in expected.items() if manifest.get(key) != value]
        if str(manifest.get("machine", "")).casefold().replace("amd64", "x86_64") != machine:
            differences.append(f"machine: {manifest.get('machine')!r} != {machine!r}")
        raise RuntimeError("The platform Player does not match the current engine (" + "; ".join(differences) + ")")
    for filename in ("Runtime.inxrt", *DESKTOP_LAUNCH_FILES):
        if not (payload / filename).is_file():
            raise FileNotFoundError(f"Platform Player payload is missing: {payload / filename}")
    return manifest


def stage_desktop_runtime(root: str, staging_root: str, *, parallel: bool = False) -> str:
    inspect_desktop_runtime(root)
    payload = Path(root)
    if parallel and not (payload / "Parallel.inxmod").is_file():
        raise FileNotFoundError("The platform package does not carry Parallel.inxmod")
    Path(staging_root).mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="player-", dir=staging_root))
    destination = workspace / "player.dist"
    try:
        destination.mkdir()
        extract_pack(str(payload / "Runtime.inxrt"), str(destination))
        _require_current_shader_sources(destination / "infernux" / "resources" / "shaders")
        if parallel:
            shutil.copy2(payload / "Parallel.inxmod", destination / "Parallel.inxmod")
        return str(destination)
    except BaseException:
        shutil.rmtree(workspace)
        raise


def _require_current_shader_sources(packaged_root: Path) -> None:
    """Check the actual sources the resident Slang compiler will open."""
    from infernux._source_kinds import is_gpu_source
    from infernux.resources import get_package_resources_path

    def sources(root):
        return {path.relative_to(root): path for path in root.rglob("*")
                if path.is_file() and is_gpu_source(path)}

    expected = sources(Path(get_package_resources_path()) / "shaders")
    packaged = sources(packaged_root)
    diagnostics = [
        (expected.keys() - packaged.keys(), "missing"),
        (packaged.keys() - expected.keys(), "obsolete"),
        ({name for name in expected.keys() & packaged.keys()
          if expected[name].read_bytes() != packaged[name].read_bytes()}, "changed"),
    ]
    differences = [f"{label}: {', '.join(path.as_posix() for path in sorted(paths))}"
                   for paths, label in diagnostics if paths]
    if differences:
        raise RuntimeError(
            "Platform Player built-in Slang sources differ from the current engine. "
            "Rebuild the platform Player payload. " + "; ".join(differences)
        )
