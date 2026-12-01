"""Path and metadata helpers shared by Infernux Hub project workflows."""

from __future__ import annotations

import configparser
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path


_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
_INVALID_NAME_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class ProjectPathError(ValueError):
    """Raised when a selected path is not a safe Infernux project path."""


@dataclass(frozen=True)
class ExistingProjectInfo:
    name: str
    path: str
    engine_version: str


def canonical_project_path(path: str) -> str:
    """Return an absolute display path with aliases resolved."""
    if not path or not str(path).strip():
        raise ProjectPathError("Project path cannot be empty.")
    return os.path.realpath(os.path.abspath(os.path.expanduser(str(path).strip())))


def normalize_project_path(path: str) -> str:
    """Return a stable, case-normalized key for database identity."""
    return os.path.normcase(canonical_project_path(path))


def validate_project_name(name: str) -> str:
    """Validate that *name* is one safe directory component."""
    value = str(name or "").strip()
    if not value:
        raise ProjectPathError("Project name cannot be empty.")
    if value in {".", ".."} or os.path.basename(value) != value or _INVALID_NAME_CHARACTERS.search(value):
        raise ProjectPathError("Project name must be a single directory name without path characters.")
    if value.endswith((" ", ".")):
        raise ProjectPathError("Project name cannot end with a space or period.")
    stem = value.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise ProjectPathError(f"'{value}' is a reserved Windows name.")
    return value


def new_project_target(parent: str, name: str) -> tuple[str, str]:
    """Validate a new project location and return ``(parent, target)``."""
    safe_name = validate_project_name(name)
    parent_path = canonical_project_path(parent)
    if not os.path.isdir(parent_path):
        raise ProjectPathError(f"Project location does not exist:\n{parent_path}")
    target = canonical_project_path(os.path.join(parent_path, safe_name))
    try:
        contained = os.path.normcase(os.path.commonpath((parent_path, target))) == os.path.normcase(parent_path)
    except ValueError:
        contained = False
    if not contained or target == parent_path:
        raise ProjectPathError("Project directory must stay inside the selected location.")
    return parent_path, target


_IGNORED_INI_NAMES = frozenset({"desktop.ini", "imgui.ini", "gameview.ini"})


def _has_explicit_project_section(raw_text: str) -> bool:
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            continue
        if stripped == "[Project]":
            return True
    return False


def _read_project_name(project_path: str) -> str:
    project_json = Path(project_path) / "ProjectSettings" / "Project.json"
    if project_json.is_file():
        try:
            payload = json.loads(project_json.read_text(encoding="utf-8-sig"))
            if isinstance(payload, dict):
                configured_name = str(payload.get("name", "")).strip()
                if configured_name:
                    return configured_name
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass

    folder_name = os.path.basename(project_path)
    preferred = Path(project_path) / f"{folder_name}.ini"
    all_inis = [
        item
        for item in sorted(Path(project_path).glob("*.ini"))
        if item.name.casefold() not in _IGNORED_INI_NAMES
    ]
    ordered_candidates: list[Path] = []
    if preferred.is_file() and preferred.name.casefold() not in _IGNORED_INI_NAMES:
        ordered_candidates.append(preferred)
    for item in all_inis:
        if item not in ordered_candidates:
            ordered_candidates.append(item)

    for candidate in ordered_candidates:
        try:
            raw_text = candidate.read_text(encoding="utf-8-sig")
            if not _has_explicit_project_section(raw_text):
                continue
            parser = configparser.ConfigParser(interpolation=None)
            parser.read_string(raw_text)
            if not parser.has_section("Project"):
                continue
            value = parser.get("Project", "name", fallback="").strip()
            if value:
                return value
        except (OSError, UnicodeDecodeError, configparser.Error):
            continue
    return folder_name


def _read_engine_version(project_path: str) -> str:
    version_path = os.path.join(project_path, ".infernux-version")
    try:
        with open(version_path, "r", encoding="utf-8") as stream:
            versions = [line.strip() for line in stream if line.strip() and not line.lstrip().startswith("#")]
            return versions[0] if len(versions) == 1 else ""
    except OSError:
        pass
    return ""


def inspect_existing_project(path: str) -> ExistingProjectInfo:
    """Validate and describe an existing Infernux project directory."""
    project_path = canonical_project_path(path)
    if not os.path.isdir(project_path):
        raise ProjectPathError(f"Project directory does not exist:\n{project_path}")

    missing = [
        name
        for name in ("Assets", "ProjectSettings")
        if not os.path.isdir(os.path.join(project_path, name))
    ]
    if missing:
        raise ProjectPathError(
            "The selected directory is not an Infernux project. "
            f"Missing: {', '.join(missing)}."
        )

    name = _read_project_name(project_path)
    if not name:
        raise ProjectPathError("The selected project has no usable name.")
    return ExistingProjectInfo(name=name, path=project_path, engine_version=_read_engine_version(project_path))


__all__ = [
    "ExistingProjectInfo",
    "ProjectPathError",
    "canonical_project_path",
    "inspect_existing_project",
    "new_project_target",
    "normalize_project_path",
    "validate_project_name",
]
