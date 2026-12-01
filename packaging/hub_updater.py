"""Runtime update discovery and staging for the packaged Infernux Hub."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from packaging.version import Version

from deelevate import is_process_elevated, launch_deelevated
from hub_utils import get_app_dir, is_frozen
from installer_safety import read_install_marker
from hub_release import (
    MANIFEST_SCHEMA,
    PRODUCT_NAME,
    host_platform_id,
    load_manifest,
    manifest_asset_name,
    validate_manifest,
    project_hub_version,
    safe_update_path,
)
from style import StyleManager


HUB_CATALOG_URL = "https://infernux-engine.com/hub-catalog.json"
HUB_CATALOG_FALLBACK_URL = (
    "https://raw.githubusercontent.com/ChenlizheMe/Infernux/master/docs/hub-catalog.json"
)
HUB_CATALOG_SCHEMA = "infernux.hub_catalog"
_VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")


class HubUpdateStatus(str, Enum):
    UP_TO_DATE = "up-to-date"
    UPDATE_AVAILABLE = "update-available"
    UNSUPPORTED_CURRENT_VERSION = "unsupported-current-version"
    NETWORK_UNAVAILABLE = "network-unavailable"
    CATALOG_INVALID = "catalog-invalid"


@dataclass(frozen=True)
class HubUpdate:
    current_version: str
    target_version: str
    release_url: str
    asset_name: str
    asset_url: str
    asset_fallback_url: str
    size: int
    manifest_url: str
    manifest_fallback_url: str
    platform: str


@dataclass(frozen=True)
class HubUpdateCheck:
    status: HubUpdateStatus
    current_version: str
    latest_version: str = ""
    update: HubUpdate | None = None
    installer_url: str = ""
    detail: str = ""


def _version_key(value: str) -> Version:
    if not _VERSION_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid Infernux Hub version: {value!r}")
    # Numeric post-releases identify rebuilt Hubs without changing engine metadata.
    return Version(value.split("+", 1)[0])


def current_hub_version() -> str:
    if is_frozen():
        candidate = Path(get_app_dir()) / "hub-version.json"
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or set(payload) != {"version"}:
            raise ValueError("hub-version.json does not match the current schema")
        version = str(payload["version"])
    else:
        version = project_hub_version()
    _version_key(version)
    return version


def _request_bytes(url: str, fallback_url: str = "") -> bytes:
    candidates = tuple(dict.fromkeys(value for value in (url, fallback_url) if value))
    if not candidates:
        raise OSError("No Hub download URL was provided")
    for index, candidate in enumerate(candidates):
        request = urllib.request.Request(
            candidate,
            headers={
                "Accept": "application/json",
                "User-Agent": "InfernuxHub-Updater",
                "Cache-Control": "no-cache",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return response.read()
        except OSError:
            if index == len(candidates) - 1:
                raise


def _catalog_release(document: object) -> dict[str, object]:
    if not isinstance(document, dict) or set(document) != {
        "$schema",
        "stable",
        "releases",
    }:
        raise ValueError("Hub release catalog does not match the current contract")
    stable = document["stable"]
    releases = document["releases"]
    if (
        document["$schema"] != HUB_CATALOG_SCHEMA
        or not isinstance(stable, str)
        or not _VERSION_PATTERN.fullmatch(stable)
        or not isinstance(releases, list)
    ):
        raise ValueError("Hub release catalog does not match the current contract")
    matching = [
        item
        for item in releases
        if isinstance(item, dict) and item.get("version") == stable
    ]
    if len(matching) != 1:
        raise ValueError("Hub release catalog must contain its stable release exactly once")
    release = matching[0]
    if set(release) != {
        "version",
        "channel",
        "published_at",
        "release_url",
        "minimum_updatable_version",
        "platforms",
    } or release["channel"] != "stable":
        raise ValueError("Stable Hub release does not match the current contract")
    if (
        (release["published_at"] is not None and (
            not isinstance(release["published_at"], str) or not release["published_at"]
        ))
        or not isinstance(release["release_url"], str)
        or not release["release_url"]
        or not isinstance(release["minimum_updatable_version"], str)
        or not _VERSION_PATTERN.fullmatch(release["minimum_updatable_version"])
        or not isinstance(release["platforms"], dict)
    ):
        raise ValueError("Stable Hub release platforms must be an object")
    _version_key(stable)
    _version_key(release["minimum_updatable_version"])
    return release


def check_for_update(
    current_version: str | None = None,
    *,
    platform_id: str | None = None,
) -> HubUpdateCheck:
    current = current_version or current_hub_version()
    current_key = _version_key(current)
    try:
        # These are two transports of the same published catalog. A malformed
        # or current catalog is authoritative; only network failure tries its mirror.
        catalog_bytes = _request_bytes(HUB_CATALOG_URL, HUB_CATALOG_FALLBACK_URL)
    except OSError as exc:
        return HubUpdateCheck(
            HubUpdateStatus.NETWORK_UNAVAILABLE,
            current,
            detail=str(exc),
        )
    try:
        release = _catalog_release(json.loads(catalog_bytes.decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return HubUpdateCheck(
            HubUpdateStatus.CATALOG_INVALID,
            current,
            detail=str(exc),
        )
    target = str(release["version"])
    if release["published_at"] is None:
        return HubUpdateCheck(
            HubUpdateStatus.CATALOG_INVALID, current, target,
            detail=f"Stable Hub release {target} is not published",
        )
    if _version_key(target) <= current_key:
        return HubUpdateCheck(HubUpdateStatus.UP_TO_DATE, current, target)
    target_platform = platform_id or host_platform_id()
    platform_release = release["platforms"].get(target_platform)
    if not isinstance(platform_release, dict) or set(platform_release) != {
        "installer",
        "update",
        "manifest",
    }:
        return HubUpdateCheck(
            HubUpdateStatus.CATALOG_INVALID,
            current,
            target,
            detail=f"Infernux Hub {target} has no {target_platform} release",
        )
    full_name = f"InfernuxHub-{target}-{target_platform}-full.zip"
    manifest_name = manifest_asset_name(target_platform)
    installer_name = (
        f"InfernuxHubInstaller-{target}-windows-x64.exe"
        if target_platform == "windows-x64"
        else f"InfernuxHubInstaller-{target}-linux-x64"
    )
    installer_asset = platform_release["installer"]
    if (
        not isinstance(installer_asset, dict)
        or set(installer_asset) - {"fallback_url"} != {"name", "url"}
        or not isinstance(installer_asset.get("url"), str)
        or not installer_asset["url"]
    ):
        return HubUpdateCheck(
            HubUpdateStatus.CATALOG_INVALID,
            current,
            target,
            detail=f"Hub release catalog has an invalid {target_platform} installer",
        )
    minimum = str(release["minimum_updatable_version"])
    if current_key < _version_key(minimum):
        return HubUpdateCheck(
            HubUpdateStatus.UNSUPPORTED_CURRENT_VERSION,
            current,
            target,
            installer_url=installer_asset["url"],
            detail=f"Infernux Hub {minimum} or newer is required for in-app update",
        )
    update_asset = platform_release["update"]
    manifest_asset = platform_release["manifest"]
    if (
        installer_asset.get("name") != installer_name
        or not isinstance(update_asset, dict)
        or set(update_asset) - {"fallback_url"} != {"name", "url", "size"}
        or update_asset.get("name") != full_name
        or not isinstance(update_asset.get("url"), str)
        or not update_asset["url"]
        or not isinstance(update_asset.get("size"), int)
        or update_asset["size"] <= 0
        or not isinstance(manifest_asset, dict)
        or set(manifest_asset) - {"fallback_url"} != {"name", "url"}
        or manifest_asset.get("name") != manifest_name
        or not isinstance(manifest_asset.get("url"), str)
        or not manifest_asset["url"]
    ):
        return HubUpdateCheck(
            HubUpdateStatus.CATALOG_INVALID,
            current,
            target,
            detail=f"Hub release catalog has an invalid {target_platform} update pair",
        )
    update = HubUpdate(
        current_version=current,
        target_version=target,
        release_url=str(release["release_url"]),
        asset_name=full_name,
        asset_url=update_asset["url"],
        asset_fallback_url=update_asset.get("fallback_url", ""),
        size=update_asset["size"],
        manifest_url=manifest_asset["url"],
        manifest_fallback_url=manifest_asset.get("fallback_url", ""),
        platform=target_platform,
    )
    return HubUpdateCheck(
        HubUpdateStatus.UPDATE_AVAILABLE,
        current,
        target,
        update=update,
        installer_url=installer_asset["url"],
    )


def _download(
    update: HubUpdate,
    destination: Path,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    received = 0
    urls = tuple(dict.fromkeys(url for url in (update.asset_url, update.asset_fallback_url) if url))
    if not urls:
        raise OSError("No Hub download URL was provided")
    for index, url in enumerate(urls):
        request = urllib.request.Request(url, headers={"User-Agent": "InfernuxHub-Updater"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as stream:
                total = int(response.headers.get("Content-Length", update.size or 0))
                while True:
                    chunk = response.read(1024 * 512)
                    if not chunk:
                        break
                    stream.write(chunk)
                    received += len(chunk)
                    if progress:
                        progress(received, total)
            break
        except OSError:
            destination.unlink(missing_ok=True)
            received = 0
            if index == len(urls) - 1:
                raise
    if update.size and received != update.size:
        destination.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded update is incomplete: expected {update.size} bytes, received {received}"
        )


def stage_update(
    update: HubUpdate,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    from hub_utils import get_hub_shared_data_dir

    base = Path(get_hub_shared_data_dir()) / "Updates" / update.target_version
    if base.exists():
        shutil.rmtree(base)
    stage = base / "stage"
    stage.mkdir(parents=True)
    archive_path = base / update.asset_name
    _download(update, archive_path, progress)

    manifest_name = manifest_asset_name(update.platform)
    manifest_path = base / manifest_name
    manifest_bytes = _request_bytes(
        update.manifest_url, update.manifest_fallback_url
    )
    manifest_path.write_bytes(manifest_bytes)
    target_manifest = validate_manifest(json.loads(manifest_bytes.decode("utf-8")))
    if target_manifest["version"] != update.target_version:
        raise ValueError("Hub update manifest does not match the target release")
    if target_manifest["platform"] != update.platform:
        raise ValueError("Hub update manifest does not match the target platform")

    local_manifest = load_manifest(Path(get_app_dir()) / manifest_name)
    if local_manifest["version"] != update.current_version:
        raise ValueError("Installed Hub manifest does not match the running version")
    if local_manifest["platform"] != update.platform:
        raise ValueError("Installed Hub manifest does not match the running platform")
    old_paths = {entry["path"] for entry in local_manifest["files"]}
    target_entries = list(target_manifest["files"])
    target_paths = {entry["path"] for entry in target_entries}
    metadata = {
        "$schema": MANIFEST_SCHEMA,
        "product": PRODUCT_NAME,
        "base_version": update.current_version,
        "target_version": update.target_version,
        "files": target_entries,
        "delete": sorted(old_paths - target_paths),
    }

    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        if names != target_paths:
            missing = sorted(target_paths - names)
            unexpected = sorted(names - target_paths)
            raise ValueError(
                "Hub update archive does not match its manifest: "
                f"missing={missing}, unexpected={unexpected}"
            )
        stage_root = stage.resolve()
        destinations = []
        for entry in target_entries:
            relative = safe_update_path(entry["path"])
            destination = stage.joinpath(*relative.parts).resolve()
            if not destination.is_relative_to(stage_root):
                raise ValueError(f"Update path resolves outside the staging directory: {entry['path']!r}")
            destinations.append((relative, destination))
        for relative, destination in destinations:
            destination.parent.mkdir(parents=True, exist_ok=True)
            archive_entry = archive.getinfo(relative.as_posix())
            with archive.open(archive_entry) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
            archived_mode = (archive_entry.external_attr >> 16) & 0o777
            if sys.platform != "win32" and archived_mode:
                destination.chmod(archived_mode)

    shutil.copy2(manifest_path, stage / manifest_name)
    metadata["files"] = target_entries + [{"path": manifest_name}]

    metadata_path = base / "hub-update.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return base


def launch_external_updater(staged_root: str | Path, *, is_dark: bool) -> None:
    if not is_frozen():
        raise RuntimeError("Automatic replacement requires a packaged Infernux Hub")
    root = Path(staged_root).resolve()
    if sys.platform == "win32":
        script = root / "apply-update.ps1"
        script.write_text(_powershell_updater_script(is_dark), encoding="utf-8-sig")
        _launch_elevated_powershell(
            script,
            [
                "-ParentPid", str(os.getpid()),
                "-InstallDir", str(Path(get_app_dir()).resolve()),
                "-StageDir", str((root / "stage").resolve()),
                "-MetadataPath", str((root / "hub-update.json").resolve()),
            ],
            root,
        )
        return
    if sys.platform == "linux":
        from python_runtime import PythonRuntimeManager

        python_executable = PythonRuntimeManager().get_runtime_path()
        if not python_executable:
            raise RuntimeError("The managed Python runtime required by the Hub updater is missing")
        script = Path(get_app_dir()) / "InfernuxHubData" / "updater" / "hub_update_apply.py"
        if not script.is_file():
            raise RuntimeError(f"The packaged Linux Hub updater is missing: {script}")
        subprocess.Popen(
            [
                python_executable,
                os.fspath(script),
                "--parent-pid",
                str(os.getpid()),
                "--install-dir",
                os.fspath(Path(get_app_dir()).resolve()),
                "--stage-dir",
                os.fspath((root / "stage").resolve()),
                "--metadata",
                os.fspath((root / "hub-update.json").resolve()),
            ],
            cwd=root,
            start_new_session=True,
        )
        return
    raise RuntimeError(f"Infernux Hub has no updater contract for {sys.platform}")


def _launch_elevated_powershell(
    script: Path,
    arguments: list[str],
    working_directory: Path,
) -> None:
    """Launch the staged replacement step at Medium IL for per-user installs or elevated for machine-wide."""
    import ctypes

    install_marker = read_install_marker(get_app_dir()) or {}
    if install_marker.get("scope") == "user":
        subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-WindowStyle",
                "Hidden",
                "-File",
                str(script),
                *arguments,
            ],
            cwd=str(working_directory),
            creationflags=0x08000000,
            close_fds=True,
        )
        return

    parameters = subprocess.list2cmdline(
        [
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-File", str(script),
            *arguments,
        ]
    )
    # Machine-wide Program Files installations require UAC elevation to replace
    # application files; the restarted Hub is de-elevated back to Medium IL.
    result = ctypes.windll.shell32.ShellExecuteW(
        None,
        "runas",
        "powershell.exe",
        parameters,
        str(working_directory),
        0,
    )
    if int(result) <= 32:
        raise OSError(int(result), "Could not start the elevated Hub updater")


def _powershell_updater_script(is_dark: bool) -> str:
    palette = StyleManager.palette(is_dark)
    return (
        _POWERSHELL_UPDATER_TEMPLATE.replace("@BG_BASE@", palette.bg_base)
        .replace("@TEXT_PRIMARY@", palette.text_primary)
        .replace("@TEXT_SECONDARY@", palette.text_secondary)
        .replace("@ACCENT@", palette.accent)
        .replace("@DANGER@", palette.danger)
    )


_POWERSHELL_UPDATER_TEMPLATE = r'''param(
    [int]$ParentPid,
    [string]$InstallDir,
    [string]$StageDir,
    [string]$MetadataPath
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$form = New-Object Windows.Forms.Form
$form.Text = "Infernux Hub Update"
$form.Size = New-Object Drawing.Size(460,170)
$form.StartPosition = "CenterScreen"
$form.FormBorderStyle = "FixedDialog"
$form.MaximizeBox = $false
$form.BackColor = [Drawing.ColorTranslator]::FromHtml("@BG_BASE@")
$label = New-Object Windows.Forms.Label
$label.Text = "INSTALLING INFERNUX HUB UPDATE"
$label.ForeColor = [Drawing.ColorTranslator]::FromHtml("@TEXT_PRIMARY@")
$label.Location = New-Object Drawing.Point(24,24)
$label.Size = New-Object Drawing.Size(400,24)
$label.Font = New-Object Drawing.Font("Segoe UI",11,[Drawing.FontStyle]::Bold)
$bar = New-Object Windows.Forms.Panel
$bar.Location = New-Object Drawing.Point(24,68)
$bar.Size = New-Object Drawing.Size(396,4)
$bar.BackColor = [Drawing.ColorTranslator]::FromHtml("@ACCENT@")
$status = New-Object Windows.Forms.Label
$status.Text = "Waiting for Infernux Hub to close..."
$status.ForeColor = [Drawing.ColorTranslator]::FromHtml("@TEXT_SECONDARY@")
$status.Location = New-Object Drawing.Point(24,92)
$status.Size = New-Object Drawing.Size(396,24)
$form.Controls.AddRange(@($label,$bar,$status))
$form.Show()
[Windows.Forms.Application]::DoEvents()
$backup = Join-Path (Split-Path $MetadataPath) "backup"
$applied = New-Object System.Collections.Generic.List[string]
try {
    while (Get-Process -Id $ParentPid -ErrorAction SilentlyContinue) {
        Start-Sleep -Milliseconds 100
        [Windows.Forms.Application]::DoEvents()
    }
    $status.Text = "Replacing application files..."
    [Windows.Forms.Application]::DoEvents()
    $metadata = Get-Content -LiteralPath $MetadataPath -Raw | ConvertFrom-Json
    foreach ($file in $metadata.files) {
        $source = Join-Path $StageDir $file.path
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Staged file is missing: $($file.path)" }
    }
    New-Item -ItemType Directory -Force -Path $backup | Out-Null
    $affected = @($metadata.files.path) + @($metadata.delete)
    foreach ($relative in $affected) {
        $live = Join-Path $InstallDir $relative
        if (Test-Path -LiteralPath $live -PathType Leaf) {
            $saved = Join-Path $backup $relative
            New-Item -ItemType Directory -Force -Path (Split-Path $saved) | Out-Null
            Copy-Item -LiteralPath $live -Destination $saved -Force
        }
    }
    foreach ($file in $metadata.files) {
        $source = Join-Path $StageDir $file.path
        $destination = Join-Path $InstallDir $file.path
        New-Item -ItemType Directory -Force -Path (Split-Path $destination) | Out-Null
        $applied.Add([string]$file.path)
        Copy-Item -LiteralPath $source -Destination $destination -Force
    }
    foreach ($relative in $metadata.delete) {
        $target = Join-Path $InstallDir $relative
        if (Test-Path -LiteralPath $target -PathType Leaf) {
            $applied.Add([string]$relative)
            Remove-Item -LiteralPath $target -Force
        }
    }
    $status.Text = "Update complete. Restarting..."
    [Windows.Forms.Application]::DoEvents()
    Start-Sleep -Milliseconds 500
    $hubExe = Join-Path $InstallDir "Infernux Hub.exe"
    $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $isAdmin) {
        Start-Process -FilePath $hubExe -WorkingDirectory $InstallDir
    } else {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class InfernuxDeelevate {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct STARTUPINFOW {
        public int cb;
        public string lpReserved, lpDesktop, lpTitle;
        public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
        public short wShowWindow, cbReserved2;
        public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
    }
    [StructLayout(LayoutKind.Sequential)]
    public struct PROCESS_INFORMATION {
        public IntPtr hProcess, hThread;
        public uint dwProcessId, dwThreadId;
    }
    [DllImport("user32.dll")] public static extern IntPtr GetShellWindow();
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
    [DllImport("kernel32.dll", SetLastError = true)] public static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
    [DllImport("kernel32.dll")] public static extern bool CloseHandle(IntPtr h);
    [DllImport("advapi32.dll", SetLastError = true)] public static extern bool OpenProcessToken(IntPtr proc, uint access, out IntPtr token);
    [DllImport("advapi32.dll", SetLastError = true)] public static extern bool DuplicateTokenEx(IntPtr existing, uint access, IntPtr attrs, int impLevel, int tokenType, out IntPtr dup);
    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern bool CreateProcessWithTokenW(IntPtr token, uint logonFlags, string appName, string cmdLine, uint flags, IntPtr env, string cwd, ref STARTUPINFOW si, out PROCESS_INFORMATION pi);

    public static bool LaunchMediumIL(string exePath, string workDir) {
        IntPtr hwnd = GetShellWindow();
        if (hwnd == IntPtr.Zero) return false;
        uint shellPid;
        GetWindowThreadProcessId(hwnd, out shellPid);
        if (shellPid == 0) return false;
        IntPtr hShell = OpenProcess(0x1000, false, shellPid);
        if (hShell == IntPtr.Zero) return false;
        try {
            IntPtr hTok;
            if (!OpenProcessToken(hShell, 0x0002 | 0x0008, out hTok)) return false;
            try {
                IntPtr hDup;
                if (!DuplicateTokenEx(hTok, 0x018B, IntPtr.Zero, 2, 1, out hDup)) return false;
                try {
                    STARTUPINFOW si = new STARTUPINFOW();
                    si.cb = Marshal.SizeOf(si);
                    PROCESS_INFORMATION pi;
                    string cmd = "\"" + exePath + "\"";
                    if (!CreateProcessWithTokenW(hDup, 0, exePath, cmd, 0x00000600, IntPtr.Zero, workDir, ref si, out pi)) return false;
                    CloseHandle(pi.hThread);
                    CloseHandle(pi.hProcess);
                    return true;
                } finally { CloseHandle(hDup); }
            } finally { CloseHandle(hTok); }
        } finally { CloseHandle(hShell); }
    }
}
"@
        if (-not [InfernuxDeelevate]::LaunchMediumIL($hubExe, $InstallDir)) {
            $desktop = (New-Object -ComObject Shell.Application).Windows().FindWindowSW(0, 0, 8, [ref]0, 1)
            if ($null -ne $desktop) {
                $desktop.Document.Application.ShellExecute($hubExe, "", $InstallDir, "open", 1)
            } else {
                Start-Process -FilePath $hubExe -WorkingDirectory $InstallDir
            }
        }
    }
} catch {
    foreach ($relative in $applied) {
        $live = Join-Path $InstallDir $relative
        $saved = Join-Path $backup $relative
        if (Test-Path -LiteralPath $saved -PathType Leaf) {
            New-Item -ItemType Directory -Force -Path (Split-Path $live) | Out-Null
            Copy-Item -LiteralPath $saved -Destination $live -Force
        } elseif (Test-Path -LiteralPath $live -PathType Leaf) {
            Remove-Item -LiteralPath $live -Force
        }
    }
    $bar.BackColor = [Drawing.ColorTranslator]::FromHtml("@DANGER@")
    $status.Text = "Update failed: $($_.Exception.Message)"
    [Windows.Forms.MessageBox]::Show($status.Text,"Infernux Hub Update") | Out-Null
    Start-Sleep -Seconds 2
}
$form.Close()
'''


__all__ = [
    "HubUpdate",
    "HubUpdateCheck",
    "HubUpdateStatus",
    "check_for_update",
    "current_hub_version",
    "is_process_elevated",
    "launch_deelevated",
    "launch_external_updater",
    "stage_update",
]
