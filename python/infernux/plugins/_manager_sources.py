"""Package source acquisition: releases, downloads and source materialization.

Mixed into :class:`infernux.plugins.manager.PluginManager`; methods use its state."""

from __future__ import annotations

import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

from packaging.specifiers import SpecifierSet
from packaging.version import Version

from infernux.engine.path_utils import (
    process_executable_path,
    is_path_within,
    portable_path,
    resolved_path,
)
from infernux.version import ENGINE_COMPATIBILITY_VERSION, ENGINE_VERSION

from .cache import SharedPackageCache
from .package import (
    InxPackage,
    PACKAGE_EXTENSION,
    REPOSITORY_PACKAGE_DIRECTORY,
    SOURCE_MANIFEST,
    validate_reference,
)
from ._manager_support import (
    _InstallProgress,
    _GIT_PROGRESS_PERCENT,
    _SOURCE_DESCRIPTOR_FIELDS,
    _require_package_identity,
    _report_progress,
    _scaled_progress,
    PluginState,
)


class _PackageSourceMixin:
    """Acquire package archives from local, URL, Git and GitHub sources."""

    def available_releases(self, reference: str) -> tuple[dict[str, object], ...]:
        """Read versions from a package's source without changing its project pin."""

        location = self.release_repository(reference)
        if not location:
            return ()
        from .github_releases import list_github_releases

        return list_github_releases(location, expected_reference=reference)

    def release_repository(self, reference: str) -> str:
        """The installed publisher wins over catalog discovery and local caches."""
        record = self.registry.installed_record(reference) or self.registry.find(reference)
        if record is None:
            raise KeyError(f"Plugin reference was not found: {reference}")
        source = record.get("source", {})
        if source.get("type") == "github":
            location = str(source["location"])
        elif source.get("acquisition") == "github-release" and source.get("repository"):
            # Older cache imports recorded the local archive as their location.
            # Their explicit repository still identifies the original publisher.
            location = str(source["repository"])
        elif source.get("official") and source.get("repository"):
            location = str(source["repository"])
        else:
            return ""
        return location

    def download_update(
        self, reference: str, release_tag: str, *, progress: _InstallProgress | None = None,
    ) -> dict[str, object]:
        """Stage an explicitly selected release without changing any project pin."""
        current = self.registry.installed_record(reference)
        if current is None:
            raise KeyError(f"Plugin is not installed: {reference}")
        if not release_tag.strip():
            raise ValueError("Plugin updates require an explicit release tag")
        repository = self.release_repository(reference)
        if not repository:
            raise ValueError("Local author packages are not replaced by remote updates")
        from .github_releases import resolve_github_release

        with self._package_cache().workspace("update") as workspace:
            release = resolve_github_release(
                repository, workspace, expected_reference=reference,
                release_tag=release_tag, progress=_scaled_progress(progress, 0.35, 1.0),
            )
            assert release is not None  # An exact tag requires the release protocol.
            path, _relative = self._cache_package(
                release.path, reference, str(release.source["version"]),
            )
            source = {**release.source, "type": "github", "location": repository,
                      "repository": repository, "acquisition": "github-release"}
            return {"reference": reference, "path": path, "source": source}

    def update_reference(
        self, reference: str, release_tag: str, *,
        progress: _InstallProgress | None = None,
    ) -> PluginState:
        self.require_edit_mode()
        release = self.download_update(reference, release_tag, progress=progress)
        return self.install_package(
            str(release["path"]), source=release["source"], update=True,
            progress=progress,
        )

    def cached_reference_path(self, reference: str) -> str:
        coordinates = self.registry._download_coordinates(reference)
        if coordinates is None:
            return ""
        cache = self._package_cache()
        version, location = coordinates
        if location:
            location = SharedPackageCache.validate_location(location)

        def prepare(observed):
            candidates = []
            if location:
                candidates.append(os.path.join(cache.root, *location.split("/")))
            if version:
                candidates.append(os.path.join(cache.root, *cache.relative_path(reference, version).split("/")))
            for candidate in dict.fromkeys(candidates):
                observed.watch(candidate)
                if os.path.isfile(candidate):
                    return resolved_path(candidate)
            return ""

        return self._archive_reads.get((reference, location, version), prepare)

    def _installed_archive_path(self, record: Mapping[str, object]) -> str:
        location = SharedPackageCache.validate_location(str(record["source"]["cache_location"]))
        return resolved_path(os.path.join(self._package_cache().root, *location.split("/")))

    def download_reference(
        self,
        reference: str,
        *,
        force: bool = False,
        release_tag: str = "",
        progress: _InstallProgress | None = None,
    ) -> dict[str, object]:
        """Download one registry package into the shared Hub library."""

        record = self.registry.find(reference)
        if record is None:
            raise KeyError(f"Plugin reference was not found: {reference}")
        cached = self.cached_reference_path(reference)
        if cached and not force and not release_tag:
            _require_package_identity(
                InxPackage.inspect(cached).metadata, expected_reference=reference,
                expected_version=str(record.get("version", "")).strip(),
            )
            return {"reference": reference, "path": cached, "cached": True}
        source = record.get("source")
        if not isinstance(source, Mapping):
            raise ValueError(f"Plugin registry source is invalid: {reference}")
        descriptor = self._source_descriptor(source)
        with self._package_cache().workspace("download") as workspace:
            package_path, acquired_source = self._materialize_source(
                descriptor,
                workspace,
                progress=progress,
                release_tag=release_tag,
            )
            preview = InxPackage.inspect(package_path)
            actual_reference = _require_package_identity(
                preview.metadata, expected_reference=reference,
                expected_version="" if release_tag else str(record.get("version", "")).strip(),
            )
            compatibility = str(preview.metadata.get("engine", "")).strip()
            if compatibility and Version(ENGINE_COMPATIBILITY_VERSION) not in SpecifierSet(
                compatibility
            ):
                raise RuntimeError(
                    f"InxPackage requires Infernux {compatibility}, current engine "
                    f"is {ENGINE_COMPATIBILITY_VERSION}"
                )
            version = str(preview.metadata.get("version", ""))
            cache = self._package_cache()
            destination = cache.store(
                package_path,
                reference=actual_reference,
                version=version,
            )
            cached_source = dict(acquired_source)
            cached_source.update(
                {
                    "cache_scope": "hub",
                    "cache_location": cache.relative_path(actual_reference, version),
                }
            )
            planned_dependencies = self._plan_requirements(preview).references
            raw_metadata_deps = preview.metadata.get("dependencies")
            existing_deps = tuple(record.get("dependencies", ()) or ())
            if planned_dependencies:
                preserved_dependencies = (
                    (*existing_deps, *planned_dependencies)
                    if not release_tag
                    else planned_dependencies
                )
            elif isinstance(raw_metadata_deps, (list, tuple)):
                preserved_dependencies = tuple(raw_metadata_deps)
            else:
                preserved_dependencies = existing_deps
            self.registry.add_package(
                actual_reference,
                name=str(preview.metadata.get("name", record.get("name", ""))),
                version=str(preview.metadata.get("version", "")),
                engine=compatibility,
                dependencies=preserved_dependencies,
                intro=str(preview.metadata.get("intro", record.get("intro", ""))),
                intros=preview.metadata.get("intros", record.get("intros", {})),
                pages=preview.metadata.get("pages", record.get("pages", ())),
                category=str(preview.metadata.get("category", record.get("category", "other"))),
                targets=record.get("targets", ()),
                source=cached_source,
            )
            _report_progress(progress, "download_complete", 1.0)
            return {
                "reference": actual_reference,
                "path": destination,
                "cached": False,
            }

    def download_source(
        self, source: Mapping[str, object] | str, *, progress: _InstallProgress | None = None,
        update: bool = False,
    ) -> dict[str, object]:
        """Acquire a source into the shared cache without publishing project state."""
        _report_progress(progress, "resolve_source", 0.04)
        descriptor = self._source_descriptor(source)
        descriptor.update(dict(source) if isinstance(source, Mapping) else {})
        with self._package_cache().workspace("source") as workspace:
            package_path, acquired_source = self._materialize_source(descriptor, workspace, progress=progress)
            preview = InxPackage.inspect(package_path)
            reference = validate_reference(str(preview.metadata["reference"]))
            path, _relative = self._cache_package(package_path, reference, str(preview.metadata["version"]))
            if update:
                current = self.registry.installed_record(reference)
                if current is None:
                    raise KeyError(f"Plugin is not installed: {reference}")
            return {"reference": reference, "path": path, "source": acquired_source}

    def install_source(
        self,
        source: Mapping[str, object] | str,
        *,
        install_dependencies: bool = True,
        progress: _InstallProgress | None = None,
        update: bool = False,
        expected_reference: str = "",
        expected_version: str = "",
    ) -> PluginState:
        self.require_edit_mode()
        _report_progress(progress, "resolve_source", 0.04)
        descriptor = self._source_descriptor(source)
        descriptor.update(dict(source) if isinstance(source, Mapping) else {})
        with self._package_cache().workspace("source") as workspace:
            package_path, acquired_source = self._materialize_source(
                descriptor,
                workspace,
                progress=progress,
            )
            return self.install_package(
                package_path,
                install_dependencies=install_dependencies,
                source=acquired_source,
                progress=progress,
                update=update,
                expected_reference=expected_reference,
                expected_version=expected_version,
            )

    def _materialize_source(
        self,
        source: Mapping[str, object],
        workspace: str,
        *,
        progress: _InstallProgress | None = None,
        release_tag: str = "",
    ) -> tuple[str, dict[str, object]]:
        descriptor = dict(source)
        source_type = str(descriptor["type"])
        location = str(descriptor["location"])
        if release_tag and source_type != "github":
            raise ValueError("A release version can only be selected for a GitHub plugin source")
        if source_type == "local":
            _report_progress(progress, "read_local_source", 0.16)
            if descriptor.get("cache_scope") == "hub" and location == descriptor.get("cache_location"):
                location = SharedPackageCache.validate_location(location)
                local = resolved_path(os.path.join(self._package_cache().root, *location.split("/")))
                if not os.path.isfile(local):
                    raise FileNotFoundError(f"Install the pinned local package archive first: {location}")
                return self._materialize_local(local, descriptor, workspace, progress)
            local = resolved_path(
                location
                if os.path.isabs(location)
                else os.path.join(self.project_root, location)
            )
            return self._materialize_local(local, descriptor, workspace, progress)
        if source_type == "url":
            from ._download import download_file, published_sha256

            target = os.path.join(workspace, "download.inxpkg")
            _report_progress(progress, "download_package", 0.08)
            try:
                download_file(location, target, progress=progress, sha256=published_sha256(descriptor))
            except OSError:
                repository = str(descriptor.get("repository", "")).strip()
                reference = str(descriptor.get("reference", "")).strip()
                fallback_tag = str(descriptor.get("release_tag", "")).strip()
                if not descriptor.get("official") or not all(
                    (repository, reference, fallback_tag)
                ):
                    raise
                from .github_releases import resolve_github_release

                _report_progress(progress, "resolve_releases", 0.08)
                released = resolve_github_release(
                    repository,
                    workspace,
                    expected_reference=reference,
                    progress=progress,
                    release_tag=fallback_tag,
                )
                assert released is not None
                fallback_source = dict(descriptor)
                fallback_source.update(
                    {
                        key: value
                        for key, value in released.source.items()
                        if key not in {"type", "location"}
                    }
                )
                fallback_source["acquisition"] = "github-release"
                return released.path, fallback_source
            return target, descriptor
        revision = str(descriptor.get("commit") or descriptor.get("revision", "")).strip()
        if source_type == "github":
            from .github_releases import (
                download_github_source,
                resolve_github_release,
            )
        if source_type == "github" and not descriptor.get("source_snapshot"):
            _report_progress(progress, "resolve_releases", 0.06)
            released = resolve_github_release(
                location,
                workspace,
                expected_reference=str(descriptor.get("reference", "")),
                progress=progress,
                release_tag=release_tag or str(descriptor.get("release_tag", "")),
            )
            if released is not None:
                released_source = dict(descriptor)
                released_source.update(
                    {
                        key: value
                        for key, value in released.source.items()
                        if key not in {"type", "location"}
                    }
                )
                released_source["acquisition"] = "github-release"
                return released.path, released_source

        subdirectory = portable_path(
            str(descriptor.get("subdirectory", ""))
        ).strip("/")
        if source_type == "github":
            _report_progress(progress, "download_source", 0.08)
            snapshot = download_github_source(
                location,
                workspace,
                revision=revision,
                subdirectory=subdirectory,
                progress=progress,
            )
            descriptor["commit"] = snapshot.commit
            descriptor["source_snapshot"] = True
            return self._materialize_local(
                snapshot.root,
                descriptor,
                workspace,
                progress,
            )

        checkout = os.path.join(workspace, "checkout")
        command = ["git", "clone", "--depth", "1", "--progress"]
        if subdirectory:
            command.extend(["--filter=blob:none", "--sparse"])
        if revision and not descriptor.get("commit"):
            command.extend(["--branch", revision])
        command.extend([location, checkout])
        _report_progress(progress, "clone_repository", 0.08)
        self._run_process_with_progress(
            command,
            stage="clone_repository",
            progress=progress,
            start=0.08,
            end=0.24,
        )
        if descriptor.get("commit"):
            self._run_process(["git", "fetch", "--depth", "1", "origin", revision], cwd=checkout)
            self._run_process(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=checkout)
        if subdirectory:
            self._run_process(
                ["git", "sparse-checkout", "set", subdirectory],
                cwd=checkout,
            )
        commit = self._run_process(
            ["git", "rev-parse", "HEAD"], cwd=checkout
        ).stdout.strip()
        if len(commit) != 40 or any(
            character not in "0123456789abcdefABCDEF" for character in commit
        ):
            raise RuntimeError("Git plugin source did not resolve to a commit SHA")
        if descriptor.get("commit") and commit.casefold() != revision.casefold():
            raise RuntimeError("Git plugin checkout does not match its pinned commit")
        descriptor["commit"] = commit.casefold()
        descriptor["source_snapshot"] = True
        _report_progress(progress, "read_repository", 0.28)
        root = (
            resolved_path(os.path.join(checkout, *subdirectory.split("/")))
            if subdirectory
            else checkout
        )
        if not is_path_within(root, checkout, allow_root=True):
            raise ValueError("Git plugin subdirectory escapes the checkout")
        if not os.path.isdir(root):
            source_revision = revision or "the repository default branch"
            raise RuntimeError(
                f"Git plugin source {location} at {source_revision} does not contain "
                f"the package directory {subdirectory}"
            )
        return self._materialize_local(root, descriptor, workspace, progress)

    def _materialize_local(
        self,
        path: str,
        source: Mapping[str, object],
        workspace: str,
        progress: _InstallProgress | None,
    ) -> tuple[str, dict[str, object]]:
        if os.path.isfile(path):
            if not path.casefold().endswith(PACKAGE_EXTENSION):
                raise ValueError("A local plugin file must be an .inxpkg")
            return path, dict(source)
        if not os.path.isdir(path):
            raise FileNotFoundError(path)
        configured = portable_path(str(source.get("package", ""))).strip("/")
        if configured:
            package_path = resolved_path(os.path.join(path, *configured.split("/")))
            if not is_path_within(package_path, path, allow_root=False):
                raise ValueError("Plugin package path escapes the source root")
            if not os.path.isfile(package_path):
                raise FileNotFoundError(package_path)
            return package_path, dict(source)
        repository_root = os.path.join(path, REPOSITORY_PACKAGE_DIRECTORY)
        repository_manifest = os.path.isfile(os.path.join(repository_root, SOURCE_MANIFEST))
        if bool(source.get("source_snapshot")) and not repository_manifest:
            raise ValueError(
                "Repository plugin source must put distributable files under "
                "package/inx_package.json"
            )
        source_name = Path(path).name
        if bool(source.get("source_snapshot")):
            location_path = urlsplit(str(source.get("location", ""))).path.rstrip("/")
            source_name = Path(location_path).stem or source_name
        package = os.path.join(workspace, f"{source_name}.inxpkg")
        _report_progress(progress, "build_source_package", 0.28)
        InxPackage.export_source(path, package)
        return package, dict(source)

    def _cache_package(
        self,
        package_path: str,
        reference: str,
        version: str,
    ) -> tuple[str, str]:
        cache = self._package_cache()
        destination = cache.store(
            package_path,
            reference=reference,
            version=version,
        )
        return destination, cache.relative_path(reference, version)

    def _source_descriptor(
        self, source: Mapping[str, object] | str
    ) -> dict[str, object]:
        if isinstance(source, str):
            value = source.strip()
            lower = value.casefold()
            if lower.startswith(("http://", "https://")) and lower.endswith(
                PACKAGE_EXTENSION
            ):
                source_type = "url"
            elif lower.startswith(("http://", "https://", "git@")) or lower.endswith(
                ".git"
            ):
                source_type = "github" if "github.com" in lower else "git"
            else:
                source_type = "local"
            return {"type": source_type, "location": value}
        descriptor = dict(source)
        unknown = set(descriptor).difference(_SOURCE_DESCRIPTOR_FIELDS)
        if unknown:
            fields = ", ".join(sorted(map(str, unknown)))
            raise ValueError(f"Plugin source contains unknown fields: {fields}")
        source_type = str(descriptor.get("type", "")).strip().casefold()
        location = str(descriptor.get("location", "")).strip()
        if source_type not in {"local", "github", "git", "url"} or not location:
            raise ValueError(
                "Plugin source must be local, git, github, or url and include location"
            )
        descriptor["type"] = source_type
        descriptor["location"] = location
        return descriptor

    def _run_process(
        self, command: list[str], *, cwd: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        is_pip = command[1:3] == ["-m", "pip"]
        workspace_scope = (
            self._package_cache().workspace("pip") if is_pip else nullcontext(None)
        )
        with workspace_scope as workspace:
            env = None
            if is_pip:
                if command[3:4] == ["install"]:
                    constraint = Path(workspace) / "engine-constraint.txt"
                    constraint.write_text(
                        f"Infernux=={ENGINE_VERSION}\n", encoding="utf-8", newline="\n"
                    )
                    command = [*command[:4], "--constraint", str(constraint), *command[4:]]
                env = dict(os.environ)
                for _borrowed in ("PYTHONHOME", "_MEIPASS", "_MEIPASS2", "PYINSTALLER_RESET_ENVIRONMENT"):
                    env.pop(_borrowed, None)
                shared = env.get("INFERNUX_SHARED_DATA_ROOT", "").strip()
                cache_root = (
                    resolved_path(os.path.expandvars(os.path.expanduser(shared)))
                    if shared else self.project_root
                )
                if not env.get("PIP_CACHE_DIR", "").strip():
                    env["PIP_CACHE_DIR"] = os.path.join(cache_root, "Cache", "Python", "Pip")
                # pip and its build subprocesses own no system-temp residue.
                # Only this invocation sees these paths; the Editor's process
                # environment and unrelated subprocesses remain untouched.
                env.update(TMPDIR=workspace, TEMP=workspace, TMP=workspace)
            result = subprocess.run(
                command,
                executable=process_executable_path(command[0]),
                cwd=cwd,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                check=False,
            )
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(
                f"Command failed ({result.returncode}): {detail[-4000:]}"
            )
        return result

    def _run_process_with_progress(
        self,
        command: list[str],
        *,
        stage: str,
        progress: _InstallProgress | None,
        start: float,
        end: float,
        cwd: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if progress is None:
            return self._run_process(command, cwd=cwd)
        process = subprocess.Popen(
            command,
            executable=process_executable_path(command[0]),
            cwd=cwd,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        output: list[str] = []
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            output.append(line)
            matches = _GIT_PROGRESS_PERCENT.findall(line)
            fraction = int(matches[-1]) / 100.0 if matches else 0.0
            _report_progress(
                progress,
                stage,
                start + (end - start) * fraction,
                line,
            )
        return_code = process.wait()
        combined = "\n".join(output)
        if return_code:
            raise RuntimeError(f"Command failed ({return_code}): {combined[-4000:]}")
        return subprocess.CompletedProcess(command, return_code, combined, "")
