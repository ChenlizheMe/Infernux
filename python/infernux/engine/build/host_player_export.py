"""Platform-neutral support used by host desktop Player plugins."""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path
from typing import Iterable

from .contracts import (
    BuildArtifact,
    BuildConfiguration,
    BuildDiagnostic,
    BuildOption,
    BuildOptionChoice,
    BuildOptionKind,
    BuildPlan,
    BuildRequest,
    BuildResult,
    BuildStep,
    BuildTarget,
    CapabilityReport,
    DiagnosticSeverity,
    PlatformCapabilities,
)


HOST_PLAYER_CAPABILITIES = PlatformCapabilities(
    graphics_api="vulkan",
    threads=True,
    dynamic_loading=True,
    filesystem=True,
    network=True,
    audio=True,
    pointer_input=True,
    text_input=True,
    gamepad_input=True,
    python_native_modules=True,
    cpu_jit=True,
    persistent_storage=True,
    features=frozenset({"gpu-jit"}),
)


def host_machine_is_x64() -> bool:
    return platform.machine().strip().casefold() in {"amd64", "x86_64"}


def current_host_platform() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    return ""


def desktop_window_options(target_id: str) -> tuple[BuildOption, ...]:
    """Author desktop presentation while its host exporter is unavailable."""
    if target_id not in ("windows-x64", "linux-x64"):
        return ()
    windowed = {"display_mode": "windowed"}
    return (
        BuildOption(
            "display_mode", "build.display_mode", BuildOptionKind.ENUM, "fullscreen_borderless",
            choices=(
                BuildOptionChoice("fullscreen_borderless", "build.fullscreen_borderless"),
                BuildOptionChoice("windowed", "build.windowed"),
            ),
        ),
        BuildOption("window_width", "build.width", BuildOptionKind.INTEGER, 1280,
                    minimum=320, maximum=7680, visible_when=windowed),
        BuildOption("window_height", "build.height", BuildOptionKind.INTEGER, 720,
                    minimum=240, maximum=4320, visible_when=windowed),
        BuildOption("window_resizable", "build.window_resizable", BuildOptionKind.BOOLEAN, True,
                    visible_when=windowed),
    )


def current_host_player_target(
    targets: Iterable[BuildTarget],
) -> BuildTarget | None:
    """Select the installed target matching the current host and architecture."""

    if not host_machine_is_x64():
        return None
    host_platform = current_host_platform()
    if not host_platform:
        return None
    return next(
        (
            target
            for target in targets
            if target.platform.casefold() == host_platform
            and target.architecture.casefold() in {"amd64", "x86_64"}
        ),
        None,
    )


def inspect_host_player_request(
    request: BuildRequest,
    target: BuildTarget | None,
    *,
    exporter_id: str,
    player_runtime_root: str = "",
) -> CapabilityReport:
    if target is None or request.target != target.id:
        return CapabilityReport(
            False,
            (
                BuildDiagnostic(
                    DiagnosticSeverity.ERROR,
                    "host-player.target.unsupported",
                    "This Player target is not supported by the current host.",
                    source=exporter_id,
                ),
            ),
        )
    project = Path(request.project_root)
    diagnostics = []
    if player_runtime_root:
        from infernux.engine.precompiled_player import inspect_desktop_runtime

        try:
            inspect_desktop_runtime(player_runtime_root)
        except (OSError, ValueError, RuntimeError) as exc:
            from infernux.engine.player_runtime_repair import rebuild_diagnostic
            diagnostics.append(rebuild_diagnostic(exc, source=exporter_id))
    if not (project / "Assets").is_dir() or not (
        project / "ProjectSettings"
    ).is_dir():
        diagnostics.append(
            BuildDiagnostic(
                DiagnosticSeverity.ERROR,
                "host-player.project.invalid",
                "Project root must contain Assets and ProjectSettings directories.",
                source=exporter_id,
            )
        )
    return CapabilityReport(
        not any(item.severity is DiagnosticSeverity.ERROR for item in diagnostics),
        tuple(diagnostics),
        {
            "host_platform": sys.platform,
            "host_architecture": platform.machine(),
        },
    )


def create_host_player_plan(request: BuildRequest) -> BuildPlan:
    return BuildPlan(
        request.target,
        (
            BuildStep("runtime", "Prepare desktop runtime", "prepare"),
            BuildStep("cook", "Cook project content", "cook"),
            BuildStep("package", "Assemble desktop Player", "package"),
            BuildStep("audit", "Audit desktop Player", "audit"),
        ),
        {"graphics_api": "vulkan"},
    )


class _CancellationEvent:
    def __init__(self, request: BuildRequest) -> None:
        self._request = request

    def is_set(self) -> bool:
        return self._request.cancellation.cancelled


def execute_host_player_build(
    request: BuildRequest,
    plan: BuildPlan,
    *,
    player_runtime_root: str = "",
) -> BuildResult:
    del plan
    from infernux.engine.game_builder import GameBuilder
    from infernux.engine.platform_content_cook import (
        build_settings_for_request,
    )

    started = time.perf_counter()
    if player_runtime_root:
        from infernux.engine.player_runtime_repair import prepare_player_runtime
        from infernux.engine.precompiled_player import inspect_desktop_runtime
        player_runtime_root = str(prepare_player_runtime(
            request, player_runtime_root, inspect_desktop_runtime,
        ))
    settings = build_settings_for_request(request)
    game_name = str(settings["game_name"]).strip()
    if not game_name:
        game_name = Path(request.project_root).name
    if request.asset_catalog_entries:
        catalog_entries = [dict(item) for item in request.asset_catalog_entries]
        runtime_types = request.runtime_type_records
    else:
        from infernux.engine.player_build_preflight import (
            publish_player_asset_catalog_for_host,
        )

        catalog = publish_player_asset_catalog_for_host(request.project_root)
        catalog_entries = [dict(item) for item in catalog["entries"]]
        runtime_types = catalog["runtime_type_records"]

    def _project_uses_cpu_jit_runtime(project_root: str) -> bool:
        import ast
        import os
        import infernux._jit_kernels as _jit_kernels
        from infernux.engine.project_requirements import (
            _parse_requirements,
            requirements_path,
        )

        req_file = requirements_path(project_root)
        if os.path.isfile(req_file):
            for _spec, mod in _parse_requirements(req_file):
                if mod.casefold() in {"numba", "llvmlite"}:
                    return True

        assets_dir = Path(project_root) / "Assets"
        if not assets_dir.is_dir():
            return False
        for py_path in assets_dir.rglob("*.py"):
            if "__pycache__" in py_path.parts:
                continue
            try:
                source = py_path.read_text(encoding="utf-8")
            except OSError:
                continue
            if _jit_kernels.cpu_jit_declarations(source):
                return True
            try:
                tree = ast.parse(source, filename=str(py_path))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in {"numba", "llvmlite"}:
                            return True
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    if node.module.split(".")[0] in {"numba", "llvmlite"}:
                        return True
        return False

    explicit_jit_option = request.profile.options.get("include_jit_runtime")
    if explicit_jit_option is not None:
        include_jit_runtime = bool(explicit_jit_option) and HOST_PLAYER_CAPABILITIES.cpu_jit
    else:
        include_jit_runtime = (
            HOST_PLAYER_CAPABILITIES.cpu_jit
            and _project_uses_cpu_jit_runtime(request.project_root)
        )

    builder = GameBuilder(
        request.project_root,
        request.output_dir,
        game_name=game_name,
        icon_guid=str(settings["icon_guid"]).strip(),
        display_mode=str(settings["display_mode"]),
        window_width=int(settings["window_width"]),
        window_height=int(settings["window_height"]),
        window_resizable=bool(settings["window_resizable"]),
        render_output=settings["render_output"],
        frame_pacing=settings["frame_pacing"],
        player_initial_world_count=settings["player_initial_world_count"],
        splash_items=list(settings["splash_items"]),
        debug_mode=(
            request.profile.configuration is BuildConfiguration.DEVELOPMENT
        ),
        lto=bool(settings["lto"]),
        include_jit_runtime=include_jit_runtime,
        player_runtime_root=player_runtime_root,
        build_scene_guids=list(settings["scene_guids"]),
    )
    builder.freeze_asset_index_entries(catalog_entries, runtime_type_records=runtime_types)
    builder._validate_output_directory()

    def _progress(message: str, fraction: float) -> None:
        bounded = max(0.0, min(1.0, float(fraction)))
        request.report("desktop", int(round(bounded * 1000.0)), 1000, message)

    output = builder.build(
        on_progress=_progress,
        cancel_event=_CancellationEvent(request),
    )
    return BuildResult(
        request.target,
        True,
        artifacts=(BuildArtifact(str(output), "player-directory"),),
        manifest={
            "output_dir": str(output),
            "graphics_api": "vulkan",
            "configuration": request.profile.configuration.value,
        },
        elapsed_seconds=time.perf_counter() - started,
    )
__all__ = [
    "HOST_PLAYER_CAPABILITIES",
    "create_host_player_plan",
    "current_host_platform",
    "current_host_player_target",
    "execute_host_player_build",
    "host_machine_is_x64",
    "inspect_host_player_request",
]
