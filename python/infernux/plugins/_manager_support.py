"""Types and helpers shared by the PluginManager responsibility modules."""

from __future__ import annotations

import importlib.metadata
import importlib.machinery
import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename


from .package import (
    InxPackagePreview,
    validate_reference,
)



_InstallProgress = Callable[[str, float, str], None]
_GIT_PROGRESS_PERCENT = re.compile(r"(?<!\d)(\d{1,3})%(?!\d)")
_SOURCE_DESCRIPTOR_FIELDS = frozenset(
    {
        "type",
        "location",
        "reference",
        "revision",
        "subdirectory",
        "official",
        "builtin",
        "repository",
        "cache_scope",
        "cache_location",
        "release_tag",
        "release_url",
        "version",
        "acquisition",
        "commit",
        "source_snapshot",
        "sha256",
        "release_manifest",
    }
)


def _require_package_identity(
    metadata: Mapping[str, object], *, expected_reference: str = "", expected_version: str = "",
) -> str:
    reference = validate_reference(str(metadata.get("reference", "")))
    if expected_reference and reference.casefold() != validate_reference(expected_reference).casefold():
        raise RuntimeError(
            f"Plugin reference mismatch: expected {expected_reference}, found {reference}"
        )
    version = str(metadata.get("version", ""))
    if expected_version and version != expected_version:
        raise RuntimeError(
            f"Plugin version mismatch: expected {reference}@{expected_version}, found {version}"
        )
    return reference


def _report_progress(
    callback: _InstallProgress | None,
    stage: str,
    progress: float,
    detail: str = "",
) -> None:
    if callback is not None:
        callback(
            str(stage),
            max(0.0, min(1.0, float(progress))),
            str(detail or ""),
        )


def _scaled_progress(
    callback: _InstallProgress | None,
    start: float,
    end: float,
) -> _InstallProgress | None:
    if callback is None:
        return None
    span = float(end) - float(start)
    return lambda stage, value, detail="": callback(
        stage,
        float(start) + span * float(value),
        detail,
    )


class PackageConflictError(RuntimeError):
    """Raised when installation would overwrite a different durable asset."""


class _DependencyInUse(RuntimeError):
    def __init__(self, names: Iterable[str]) -> None:
        self.names = tuple(names)
        super().__init__("Loaded Python dependencies require an editor restart: " + ", ".join(self.names))


@dataclass(slots=True)
class PluginState:
    reference: str
    root: str
    enabled: bool = True
    loaded: bool = False
    error: str = ""
    resources: dict[str, str] = field(default_factory=dict)
    lifecycle: tuple[dict[str, object], ...] = ()
    restart_required: bool = False
    theme_errors: tuple[str, ...] = ()
    asset_errors: tuple[dict[str, str], ...] = ()

    def snapshot(self) -> dict[str, object]:
        return {
            "reference": self.reference,
            "root": self.root,
            "enabled": self.enabled,
            "loaded": self.loaded,
            "error": self.error,
            "theme_errors": list(self.theme_errors),
            "asset_errors": [dict(item) for item in self.asset_errors],
            "resources": sorted(self.resources),
            "preload_instances": sum(
                1 for item in self.lifecycle if bool(item.get("loaded"))
            ),
            "lifecycle": list(self.lifecycle),
            "restart_required": self.restart_required,
        }


@dataclass(frozen=True, slots=True)
class _PlannedFile:
    logical_path: str
    destination: str
    destination_relative: str
    guid: str
    role: str
    payload: bytes
    meta_payload: bytes
    owned: bool


@dataclass(frozen=True, slots=True)
class _PluginRequirement:
    reference: str
    archive: bytes | None = None
    preview: InxPackagePreview | None = None


@dataclass(frozen=True, slots=True)
class _PackageRequirements:
    plugins: tuple[_PluginRequirement, ...] = ()
    python_lines: tuple[str, ...] = ()

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.reference for item in self.plugins))


@dataclass(slots=True)
class _PipInstallEffect:
    before: dict[str, str]
    after: dict[str, str]
    requirements: tuple[dict[str, str], ...]
    command: tuple[str, ...]
    output: str
    rolled_back: bool = False

    @property
    def changes(self) -> tuple[dict[str, str], ...]:
        names = sorted(set(self.before) | set(self.after))
        return tuple(
            {
                "name": name,
                "before": self.before.get(name, ""),
                "after": self.after.get(name, ""),
            }
            for name in names
            if self.before.get(name, "") != self.after.get(name, "")
        )


def _python_environment_changes(
    before: Mapping[str, str], after: Mapping[str, str]
) -> tuple[dict[str, str], ...]:
    return tuple(
        {
            "name": name,
            "before": str(before.get(name, "")),
            "after": str(after.get(name, "")),
        }
        for name in sorted(set(before) | set(after))
        if before.get(name, "") != after.get(name, "")
    )


def _pip_requirement_targets(
    values: Iterable[str],
) -> tuple[dict[str, str], ...]:
    result: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw in values:
        requirement = str(raw).strip()
        if not requirement or requirement.startswith("#"):
            continue
        candidate = requirement
        if candidate.startswith(("-e ", "--editable ")):
            candidate = candidate.split(None, 1)[1].strip()
        if candidate.startswith("-"):
            continue
        name = ""
        try:
            parsed = Requirement(candidate)
            if parsed.marker is not None and not parsed.marker.evaluate():
                continue
            name = parsed.name
        except Exception:
            marker = candidate.rsplit("#egg=", 1)
            if len(marker) == 2:
                name = marker[1].split("&", 1)[0].strip()
            else:
                basename = os.path.basename(
                    unquote(urlsplit(candidate).path or candidate)
                )
                if basename.casefold().endswith(".whl"):
                    try:
                        wheel_name, wheel_version, _, _ = parse_wheel_filename(basename)
                        name = str(wheel_name)
                        requirement = f"{name}=={wheel_version}"
                    except Exception:
                        name = ""
        canonical = canonicalize_name(name) if name else ""
        if canonical == "infernux":
            raise ValueError(
                "Plugin requirements cannot install the engine; use the exact "
                "engine version pinned in .infernux-version"
            )
        key = (canonical, requirement)
        if canonical and key not in seen:
            result.append({"name": canonical, "requirement": requirement})
            seen.add(key)
    return tuple(result)


def _requirements_satisfied(
    requirements: Iterable[str], environment: Mapping[str, str], *, check_sources: bool = False,
) -> bool:
    for value in requirements:
        targets = _pip_requirement_targets((value,))
        if len(targets) != 1:
            return False
        target = targets[0]
        version = environment.get(target["name"], "")
        if not version:
            return False
        try:
            parsed = Requirement(target["requirement"])
        except Exception:
            return False
        if parsed.specifier and not parsed.specifier.contains(
            version, prereleases=True
        ):
            return False
        if check_sources and parsed.url:
            try:
                distribution = importlib.metadata.distribution(parsed.name)
            except importlib.metadata.PackageNotFoundError:
                return False
            direct_url = distribution.read_text("direct_url.json")
            if direct_url is None or json.loads(direct_url).get("url") != parsed.url:
                return False
    return True


def _package_file_identities(files: Iterable[Mapping[str, object]]) -> set[tuple[str, str]]:
    return {
        (str(item.get("logical_path", "")), str(item.get("guid", "")))
        for item in files
        if isinstance(item, Mapping)
    }


def _same_install(record: Mapping[str, object], preview: InxPackagePreview) -> bool:
    current = _package_file_identities(record.get("files", []))
    incoming = _package_file_identities(preview.file_records)
    return current == incoming and str(record.get("version", "")) == str(
        preview.metadata.get("version", "")
    )


def _meta_guid(asset_path: str) -> str:
    try:
        with open(asset_path + ".meta", "r", encoding="utf-8") as stream:
            document = json.load(stream)
        return str(document["metadata"]["guid"]["value"]).strip()
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return ""
