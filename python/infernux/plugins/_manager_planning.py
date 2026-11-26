"""Dependency graph validation and install/update file planning.

Mixed into :class:`infernux.plugins.manager.PluginManager`; methods use its state."""

from __future__ import annotations

import json
import os
import posixpath
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable, Mapping

from packaging.requirements import Requirement

from infernux.engine.path_utils import (
    is_path_within,
    portable_path,
    relative_path,
    resolved_path,
    same_path,
)
from infernux.engine.player_package_native import read_entry

from .package import (
    InxPackage,
    InxPackagePreview,
    PACKAGE_EXTENSION,
    PACKAGE_MANIFEST,
    package_control_root,
    package_destination,
    validate_reference,
)
from .project_index import project_guid_paths
from ._manager_support import (
    _InstallProgress,
    _require_package_identity,
    _report_progress,
    PackageConflictError,
    _PlannedFile,
    _PluginRequirement,
    _PackageRequirements,
    _PipInstallEffect,
    _same_install,
    _meta_guid,
)


class _InstallPlanningMixin:
    """Validate dependency graphs and plan package file placement."""

    def _validate_dependency_plan(
        self, reference: str, dependencies: Iterable[str], *, enabled: bool,
        require_installed: bool = False,
    ) -> None:
        """Validate the candidate graph, including outer in-flight installs."""
        installed = {
            str(item["reference"]).casefold(): item for item in self.registry.installed()
        }
        proposed = tuple(str(item).casefold() for item in dependencies)
        graph = {
            key: tuple(str(item).casefold() for item in record.get("dependencies", ()))
            for key, record in installed.items()
        }
        graph.update({key: tuple(item.casefold() for item in values)
                      for key, values in self._dependency_plans.items()})
        graph[reference.casefold()] = proposed
        visiting: list[str] = []
        complete: set[str] = set()

        def visit(key: str) -> None:
            if key in complete:
                return
            if key in visiting:
                raise RuntimeError("Circular plugin dependency: " + " -> ".join(visiting + [key]))
            visiting.append(key)
            for dependency in graph.get(key, ()):
                visit(dependency)
            visiting.pop()
            complete.add(key)

        for key in graph:
            visit(key)
        unavailable = [
            key for key in proposed
            if (key not in installed and require_installed)
            or (enabled and key in installed and not bool(installed[key].get("enabled", True)))
        ]
        if unavailable:
            raise RuntimeError(
                f"Plugin {reference} requires enabled plugins: " + ", ".join(sorted(unavailable))
            )

    def _plan_requirements(self, preview: InxPackagePreview) -> _PackageRequirements:
        requirement_name = "requirements.txt"
        requirement_record = next(
            (
                item
                for item in preview.file_records
                if str(item.get("logical_path", "")) == requirement_name
            ),
            None,
        )
        if requirement_record is None:
            return _PackageRequirements()
        text = read_entry(
            preview.package_path, str(requirement_record["archive_path"])
        ).decode("utf-8")
        return self._parse_requirements(
            text, reference=str(preview.metadata["reference"]),
            nested=lambda requirement: self._nested_requirement(preview, requirement_name, requirement),
        )

    def local_package_requirements(self, reference: str) -> _PackageRequirements:
        """Read an author's current package through the install requirement parser."""
        root = package_control_root(self.project_root, reference)
        path = Path(root, "requirements.txt")
        if not path.is_file():
            return _PackageRequirements()

        def nested(requirement):
            if requirement.startswith(("-e ", "--editable ")) or not requirement.casefold().endswith(PACKAGE_EXTENSION):
                return None
            candidate = resolved_path(Path(root, requirement))
            if not is_path_within(candidate, root, allow_root=False):
                raise ValueError(f"Nested InxPackage requirement escapes package: {requirement}")
            return Path(candidate).read_bytes()

        return self._parse_requirements(path.read_text(encoding="utf-8"), reference=reference, nested=nested)

    def _parse_requirements(
        self, text: str, *, reference: str, nested: Callable[[str], bytes | None],
    ) -> _PackageRequirements:
        plugins: list[_PluginRequirement] = []
        pip_lines: list[str] = []
        for line in text.splitlines(keepends=True):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                pip_lines.append(line)
                continue
            archive = nested(stripped)
            if archive is not None:
                with self._package_cache().workspace("nested") as workspace:
                    path = os.path.join(workspace, "nested.inxpkg")
                    Path(path).write_bytes(archive)
                    child = InxPackage.inspect(path)
                    child_reference = _require_package_identity(child.metadata)
                    plugins.append(_PluginRequirement(child_reference, archive, child))
                continue
            dependency = self._registry_reference_for_requirement(stripped)
            if stripped.removeprefix("inx:").strip().casefold() == reference.casefold():
                dependency = reference
            if dependency is not None:
                plugins.append(_PluginRequirement(dependency))
            else:
                pip_lines.append(line)
        return _PackageRequirements(tuple(plugins), tuple(pip_lines))

    def _install_requirements(
        self, preview: InxPackagePreview, *, progress: _InstallProgress | None = None,
        plan: _PackageRequirements | None = None,
        before_python_install: Callable[[], None] | None = None,
    ) -> tuple[tuple[str, ...], _PipInstallEffect | None]:
        plan = plan if plan is not None else self._plan_requirements(preview)
        for item in plan.plugins:
            installed = self.registry.installed_record(item.reference)
            if item.archive is not None:
                if installed is not None and _same_install(installed, item.preview):
                    continue
                with self._package_cache().workspace("nested") as workspace:
                    path = os.path.join(workspace, "nested.inxpkg")
                    Path(path).write_bytes(item.archive)
                    self.install_package(path, progress=progress, expected_reference=item.reference)
            elif installed is None:
                self.install_reference(item.reference, progress=progress)
        if before_python_install is not None:
            before_python_install()
        effect = None
        if any(line.strip() and not line.lstrip().startswith("#") for line in plan.python_lines):
            _report_progress(progress, "install_python_dependencies", 0.58)
            effect = self._install_pip_lines(plan.python_lines)
        return plan.references, effect

    def _nested_requirement(
        self, preview: InxPackagePreview, requirement_name: str, requirement: str
    ) -> bytes | None:
        if requirement.startswith(("-e ", "--editable ")):
            return None
        raw = portable_path(requirement)
        if not raw.casefold().endswith(PACKAGE_EXTENSION):
            return None
        base = posixpath.dirname(requirement_name)
        logical = posixpath.normpath(posixpath.join(base, raw)).strip("/")
        if logical == ".." or logical.startswith("../"):
            raise ValueError(f"Nested InxPackage requirement escapes package: {requirement}")
        record = next(
            (
                item
                for item in preview.file_records
                if str(item.get("logical_path", "")) == logical
            ),
            None,
        )
        if record is None:
            raise FileNotFoundError(logical)
        return read_entry(preview.package_path, str(record["archive_path"]))

    def _registry_reference_for_requirement(self, requirement: str) -> str | None:
        candidate = requirement.removeprefix("inx:").strip()
        if requirement.startswith("inx:"):
            return validate_reference(candidate)
        if candidate.casefold() in self._dependency_plans:
            return validate_reference(candidate)
        try:
            direct = self.registry.find(candidate)
        except ValueError:
            direct = None
        if direct is not None:
            return str(direct["reference"])
        lowered = candidate.casefold()
        if (
            candidate.startswith(("-", ".", "/", "\\"))
            or " @ " in candidate
            or lowered.startswith(("git+", "http://", "https://", "file:"))
            or lowered.endswith((".whl", ".tar.gz", ".zip", PACKAGE_EXTENSION))
            or (len(candidate) >= 2 and candidate[1] == ":")
        ):
            return None
        try:
            parsed = Requirement(candidate)
            if parsed.url or (parsed.marker is not None and not parsed.marker.evaluate()):
                return None
            name = parsed.name
        except Exception:
            parsed = None
            name = candidate.split(";", 1)[0].split("@", 1)[0].strip()
            for marker in ("===", "==", ">=", "<=", "~=", "!=", ">", "<", "["):
                name = name.split(marker, 1)[0].strip()
        matched = self.registry.installed_record(name) or self.registry.find(name)
        if matched is not None and parsed is not None and parsed.specifier:
            version = str(matched.get("version", "")).strip()
            if version and not parsed.specifier.contains(version, prereleases=True):
                raise RuntimeError(
                    f"Official InxPackage {matched['reference']} {version} "
                    f"does not satisfy {parsed.specifier}"
                )
        return str(matched["reference"]) if matched is not None else None

    def _plan_update(
        self, current: Mapping[str, object], preview: InxPackagePreview,
    ) -> tuple[list[_PlannedFile], dict[str, object], list[str]]:
        """Overwrite publisher members; keep files the user added independently."""
        reference = str(current["reference"])
        old_files = {str(item["guid"]).casefold(): item for item in current["files"]}
        known = set(current.get("available_files", old_files))
        omitted = known - set(old_files)
        selected = [str(item["logical_path"]) for item in preview.file_records
                    if str(item["guid"]).casefold() not in omitted]
        planned, control = self._plan_install(preview, selected)
        if str(control["guid"]).casefold() != str(current["control"]["guid"]).casefold():
            raise PackageConflictError("An update must preserve the package control GUID")
        if not bool(current["control"].get("owned", True)):
            raise PackageConflictError("Cannot replace another package's control file")
        replacements = []
        relocated = []
        for item in planned:
            previous = old_files.get(item.guid.casefold())
            shared = self.registry.users_for_guid(item.guid.casefold(), excluding=reference)
            if shared or (previous is not None and not bool(previous.get("owned", True))):
                # Shared assets must already have the incoming bytes. Never write
                # through another package's/user's resource identity.
                if Path(item.destination).read_bytes() != item.payload:
                    raise PackageConflictError(f"Cannot replace a shared asset: {item.destination}")
                replacements.append(replace(item, owned=False))
            elif previous is not None:
                old_default = resolved_path(Path(self.project_root, package_destination(reference, str(previous["logical_path"]), project_root=self.project_root)))
                if item.logical_path != previous["logical_path"] and same_path(item.destination, old_default):
                    new_relative = package_destination(reference, item.logical_path, project_root=self.project_root)
                    new_destination = resolved_path(Path(self.project_root, new_relative))
                    if Path(new_destination).exists():
                        raise PackageConflictError(f"Updated destination is occupied: {new_destination}")
                    relocated.append(item.destination)
                    item = replace(item, destination=new_destination, destination_relative=portable_path(new_relative))
                replacements.append(replace(item, owned=True))
            elif not item.owned:
                raise PackageConflictError(f"New package member is occupied: {item.destination}")
            else:
                replacements.append(item)
        new_guids = {item.guid.casefold() for item in replacements}
        index = self._guid_index()
        removed = []
        for guid, old in old_files.items():
            if guid in new_guids or not bool(old.get("owned", True)) or self.registry.users_for_guid(guid, excluding=reference):
                continue
            path = index.get(guid) or resolved_path(Path(self.project_root, old["path_hint"]))
            identity = _meta_guid(path).casefold()
            if identity and identity != guid:
                raise PackageConflictError(f"Removed package member is occupied by another GUID: {path}")
            removed.append(path)
        control["owned"] = True
        return replacements, control, removed + relocated

    def _plan_install(
        self, preview: InxPackagePreview, selected: Iterable[str] | None
    ) -> tuple[list[_PlannedFile], dict[str, object]]:
        selected_set = None if selected is None else {
            portable_path(str(item)).strip("/") for item in selected
        }
        reference = str(preview.metadata["reference"])
        guid_index = self._guid_index()
        planned: list[_PlannedFile] = []
        for record in preview.file_records:
            logical = str(record["logical_path"])
            destination_relative = package_destination(reference, logical)
            if selected_set is not None and not (
                logical in selected_set or destination_relative in selected_set
            ):
                continue
            physical_relative = package_destination(
                reference, logical, project_root=self.project_root
            )
            destination = resolved_path(
                os.path.join(self.project_root, *physical_relative.split("/"))
            )
            payload = read_entry(preview.package_path, str(record["archive_path"]))
            meta_payload = read_entry(
                preview.package_path, str(record["meta_archive_path"])
            )
            owned, actual_destination = self._preflight_file(
                destination,
                str(record["guid"]),
                guid_index,
            )
            planned.append(
                _PlannedFile(
                    logical,
                    actual_destination,
                    portable_path(relative_path(actual_destination, self.project_root)),
                    str(record["guid"]),
                    str(record["role"]),
                    payload,
                    meta_payload,
                    owned,
                )
            )
        control_root = package_control_root(self.project_root, reference)
        control_path = os.path.join(control_root, PACKAGE_MANIFEST)
        control_guid = str(preview.metadata["control_guid"])
        manifest_payload = (
            json.dumps(preview.metadata, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8")
        owned, actual_control = self._preflight_file(
            control_path,
            control_guid,
            guid_index,
        )
        control = {
            "guid": control_guid,
            "owned": owned,
            "absolute_path": actual_control,
            "path_hint": portable_path(relative_path(actual_control, self.project_root)),
        }
        return planned, control

    def _preflight_file(
        self,
        destination: str,
        guid: str,
        guid_index: Mapping[str, str],
    ) -> tuple[bool, str]:
        existing_guid_path = guid_index.get(guid.casefold())
        if existing_guid_path:
            return False, existing_guid_path
        if os.path.exists(destination):
            target_guid = _meta_guid(destination)
            if target_guid.casefold() != guid.casefold():
                raise PackageConflictError(
                    f"Destination is occupied by another GUID: {destination}"
                )
            return False, destination
        return True, destination

    def _guid_index(self) -> dict[str, str]:
        from infernux.application import Application

        if self.runtime and Application.is_player():
            from infernux.engine.project_context import resolve_runtime_asset_guid

            # A sealed Player owns cooked GUID bindings, not the Editor's
            # source/.meta checkout. Resolve exported files through that one
            # authority; the installation control manifest is not exported.
            result = {}
            for package in self.registry.installed():
                for item in package.get("files", []):
                    if not isinstance(item, Mapping):
                        continue
                    guid = str(item.get("guid", "")).casefold()
                    path = resolve_runtime_asset_guid(guid) if guid else None
                    if path:
                        result[guid] = path
            return result
        try:
            result, _native = project_guid_paths(
                self.project_root,
                engine=self.engine,
            )
            for package in self.registry.installed():
                for item in [*package.get("files", []), package.get("control")]:
                    if not isinstance(item, Mapping):
                        continue
                    guid = str(item.get("guid", "")).casefold()
                    hint = portable_path(str(item.get("path_hint", ""))).strip("/")
                    if not guid or not hint or guid in result:
                        continue
                    path = resolved_path(
                        os.path.join(self.project_root, *hint.split("/"))
                    )
                    if os.path.isfile(path) and _meta_guid(path).casefold() == guid:
                        result[guid] = path
            return result
        except ValueError as exc:
            raise PackageConflictError(str(exc)) from exc
