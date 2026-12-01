"""Project Python dependency installation, staging and release.

Mixed into :class:`infernux.plugins.manager.PluginManager`; methods use its state."""

from __future__ import annotations

import importlib.metadata
import importlib.machinery
import json
import os
import shlex
import subprocess
import sys
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType
from typing import Iterable, Mapping

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from infernux.debug import Debug
from infernux.engine.path_utils import (
    path_key,
    resolved_path,
    same_path,
)
from infernux.engine.python_abi import PYTHON_RUNTIME_DIRECTORY

from .package import (
    InxPackage,
    InxPackagePreview,
    validate_reference,
)
from ._manager_support import (
    _InstallProgress,
    _require_package_identity,
    _report_progress,
    _DependencyInUse,
    PluginState,
    _PipInstallEffect,
    _python_environment_changes,
    _pip_requirement_targets,
    _requirements_satisfied,
    _same_install,
)


class _PythonDependencyMixin:
    """Install, stage and release project Python dependencies."""

    def install_pip(
        self,
        syntax: str,
        *,
        progress: _InstallProgress | None = None,
    ) -> dict[str, object]:
        self.require_edit_mode()
        if self.pending_install is not None:
            raise RuntimeError("Complete or cancel the pending dependency installation first.")
        _report_progress(progress, "parse_pip", 0.08)
        raw = str(syntax or "").strip()
        if not raw:
            raise ValueError("pip syntax cannot be empty")
        tokens = [token.strip("\"'") for token in shlex.split(raw, posix=os.name != "nt")]
        lowered = [token.casefold() for token in tokens]
        if len(tokens) >= 2 and os.path.basename(lowered[0]).startswith("pip") and lowered[1] == "install":
            arguments = tokens[2:]
        elif len(tokens) >= 4 and lowered[1:4] == ["-m", "pip", "install"]:
            arguments = tokens[4:]
        elif lowered[:3] == ["-m", "pip", "install"]:
            arguments = tokens[3:]
        else:
            arguments = tokens
        if not arguments:
            raise ValueError("pip install syntax contains no arguments")
        executable = self._project_python_executable()
        _report_progress(progress, "inspect_python_environment", 0.22)
        before = self._python_environment_snapshot(executable)
        requirements = _pip_requirement_targets(arguments)
        install = self._resolve_python_install(arguments, project_targets=(item["name"] for item in requirements))
        from infernux_editor import resolved_arguments

        command = [executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", *resolved_arguments(install)]
        try:
            _report_progress(progress, "install_python_dependencies", 0.46)
            result = (
                self._run_python_change(command, {canonicalize_name(item["metadata"]["name"]) for item in install} & before.keys()) if install else
                subprocess.CompletedProcess(command, 0, "Requirements already satisfied.")
            )
            _report_progress(progress, "verify_python_environment", 0.86)
            after = self._python_environment_snapshot(executable)
            requested = tuple(item["requirement"] for item in requirements)
            if not _requirements_satisfied(requested, after):
                raise RuntimeError("pip completed but requested Python requirements remain unresolved")
            changes = _python_environment_changes(before, after)
            self._activate_installed_python_paths(
                before, after, executable=executable,
                reinstalled=(canonicalize_name(item["metadata"]["name"]) for item in install),
            )
            self.registry.record_python_install(
                syntax=raw,
                command=command,
                output=result.stdout,
                requirements=arguments,
                dependency_requirements=requirements,
                changes=changes,
                owner="@project",
                python_environment=after,
            )
        except _DependencyInUse as used:
            self._stage_python_install({
                "request": {"kind": "pip", "syntax": raw, "arguments": arguments},
                "before": before, "install": install, "loaded": used.names,
            })
            _report_progress(progress, "complete", 1.0)
            return {"ok": True, "restart_required": True}
        except BaseException as install_error:
            try:
                self._restore_python_environment(before, executable=executable)
            except Exception as rollback_error:
                raise RuntimeError(
                    "pip install failed and Python environment rollback was "
                    f"incomplete: {rollback_error}"
                ) from install_error
            raise
        _report_progress(progress, "complete", 1.0)
        return {
            "ok": True,
            "command": command,
            "output": result.stdout[-4000:],
        }

    def _resolve_python_install(
        self, arguments: Iterable[str], *, replacing: Iterable[str] = (), project_targets: Iterable[str] = (),
    ) -> list[dict]:
        replacing = self._installing | {name.casefold() for name in replacing}
        project_targets = set(project_targets)
        constraints = list(importlib.metadata.distribution("infernux").requires or ())
        for dependency in self.registry.load()["python_dependencies"]:
            for owner in dependency["owners"]:
                reference = str(owner["reference"]).casefold()
                if reference in replacing or (reference.startswith("@") and dependency["name"] in project_targets):
                    continue
                constraints.extend(owner["requirements"])
        with self._package_cache().workspace("python-plan") as workspace:
            report = Path(workspace) / "report.json"
            constraint = Path(workspace) / "constraints.txt"
            normalized = []
            for value in constraints:
                requirement = Requirement(value)
                requirement.extras.clear()
                normalized.append(str(requirement))
            constraint.write_text("\n".join(dict.fromkeys(normalized)) + "\n", encoding="utf-8")
            self._run_process([
                self._project_python_executable(), "-m", "pip", "install",
                "--dry-run", "--report", str(report), "--constraint", str(constraint), *arguments,
            ], cwd=self.project_root)
            return [{
                "metadata": {key: item["metadata"][key] for key in ("name", "version")},
                "download_info": {key: value for key, value in item["download_info"].items()
                                  if key in {"url", "vcs_info", "dir_info", "subdirectory"}},
            } for item in json.loads(report.read_text(encoding="utf-8"))["install"]]

    def _stage_python_install(self, operation: dict) -> None:
        from infernux_editor import save_pending

        save_pending(self.project_root, operation)
        self.pending_install = {**operation, "prepared": False}
        from infernux.engine.interaction import EditorInteractionCore

        if self.engine is not None and EditorInteractionCore.instance() is not None:
            from infernux.engine.runtime_event_queue import enqueue

            def prompt() -> None:
                from infernux.engine.ui.plugin_install_confirmation import PluginInstallConfirmationCoordinator

                if self.pending_install is not None:
                    PluginInstallConfirmationCoordinator.instance().request_restart(self)

            enqueue(prompt)

    @contextmanager
    def _python_change_scope(self, names: Iterable[str]):
        from importlib._bootstrap import _ModuleLockManager

        executable = self._project_python_executable()
        if not (same_path(executable, sys.executable) or same_path(os.path.dirname(executable), sys.prefix)):
            yield ()
            return
        distributions = {name: importlib.metadata.distribution(name) for name in sorted(set(names))}
        paths: dict[str, set[str]] = {}
        modules: set[str] = set()
        for name, distribution in distributions.items():
            files = distribution.files or ()
            paths[name] = {path_key(distribution.locate_file(file)) for file in files}
            for file in files:
                parts = str(file).replace("\\", "/").split("/")
                filename = parts[-1]
                for suffix in [".py", ".pyc", *importlib.machinery.EXTENSION_SUFFIXES]:
                    if filename.endswith(suffix):
                        parts[-1] = filename[:-len(suffix)]
                        if parts[-1] == "__init__":
                            parts.pop()
                        if parts and all(part.isidentifier() for part in parts):
                            modules.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
                        break
        # Serialize with CPython's actual loaders, including imports in flight.
        with ExitStack() as locks:
            for name in sorted(modules):
                locks.enter_context(_ModuleLockManager(name))
            loaded_paths = set()
            for module in tuple(sys.modules.values()):
                if isinstance(module, ModuleType):
                    filename = object.__getattribute__(module, "__dict__").get("__file__")
                    if filename:
                        loaded_paths.add(path_key(filename))
            yield tuple(name for name, files in paths.items() if files & loaded_paths)

    def _run_python_change(self, command: list[str], names: Iterable[str]):
        with self._python_change_scope(names) as loaded:
            if loaded:
                raise _DependencyInUse(loaded)
            return self._run_process(command, cwd=self.project_root)

    def _python_dependencies_in_use(self, names: Iterable[str]) -> tuple[str, ...]:
        with self._python_change_scope(names) as loaded:
            return loaded

    def cancel_pending_install(self) -> None:
        from infernux_editor import pending_path

        pending_path(self.project_root).unlink()
        self.pending_install = None

    def _defer_package_python(
        self, preview: InxPackagePreview, current: Mapping[str, object] | None,
        *, selected: Iterable[str] | None, source: Mapping[str, object] | None,
        update: bool, native_modules=(), install_dependencies=True,
    ) -> bool:
        python_lines: list[str] = []
        visiting: set[str] = set()
        incoming: set[str] = set()

        def collect(package: InxPackagePreview) -> None:
            reference = str(package.metadata["reference"])
            if reference in visiting:
                raise RuntimeError(f"Circular plugin dependency: {reference}")
            visiting.add(reference)
            incoming.add(reference)
            plan = self._plan_requirements(package)
            python_lines.extend(plan.python_lines)
            for dependency in plan.plugins:
                installed = self.registry.installed_record(dependency.reference)
                if dependency.archive is not None:
                    if installed is None or not _same_install(installed, dependency.preview):
                        with self._package_cache().workspace("nested-plan") as workspace:
                            path = Path(workspace) / "dependency.inxpkg"
                            path.write_bytes(dependency.archive)
                            collect(InxPackage.inspect(str(path)))
                elif installed is None:
                    record = self.registry.find(dependency.reference)
                    if record is None:
                        raise KeyError(f"Plugin reference was not found: {dependency.reference}")
                    acquired = self.download_source(record["source"])
                    child = InxPackage.inspect(str(acquired["path"]))
                    _require_package_identity(
                        child.metadata, expected_reference=dependency.reference,
                        expected_version=str(record.get("version", "")),
                    )
                    collect(child)
            visiting.remove(reference)

        if install_dependencies:
            collect(preview)
        else:
            incoming.add(str(preview.metadata["reference"]))
        keep = {item["name"] for item in _pip_requirement_targets(self._plan_requirements(preview).python_lines)}
        restore, uninstall = self._python_dependency_release(str(preview.metadata["reference"]), keep_names=keep) if current and install_dependencies else ([], [])
        python_lines.extend(restore)
        if not uninstall and not any(line.strip() and not line.lstrip().startswith("#") for line in python_lines) and not native_modules:
            return False
        before = self._python_environment_snapshot() if python_lines or uninstall else {}
        install: list[dict] = []
        requested = tuple(item["requirement"] for item in _pip_requirement_targets(python_lines))
        if python_lines and (not requested or not _requirements_satisfied(requested, before)):
            with self._pip_requirement_file(python_lines) as path:
                install = self._resolve_python_install(["-r", path], replacing=incoming)
        if not install and not uninstall and not native_modules:
            return False
        changed = ({canonicalize_name(item["metadata"]["name"]) for item in install} & before.keys()) | set(uninstall)
        loaded = (*self._python_dependencies_in_use(changed), *(module.__name__ for module in native_modules))
        if not loaded:
            return False
        reference = str(preview.metadata["reference"])
        path, _ = self._cache_package(preview.package_path, reference, str(preview.metadata["version"]))
        self._stage_python_install({
            "request": {"kind": "package", "path": path, "options": {
                "selected": list(selected) if selected is not None else None,
                "source": dict(source or (current.get("source", {}) if current else {})),
                "update": update,
                "install_dependencies": install_dependencies,
                "expected_reference": reference, "expected_version": str(preview.metadata["version"]),
            }},
            "before": before, "install": install, "uninstall": uninstall, "loaded": loaded,
            "native_modules": [module.__name__ for module in native_modules],
        })
        return True

    def _retire_pending_native(self, reference, record, modules):
        if self.themes is not None:
            self.themes.remove_package(reference)
        self.preloads.unload_package(reference)
        self._retire_package_runtime_scripts(record)
        coordinator = self.preloads._coordinator()
        coordinator.retire_native_sources(tuple(module.__file__ for module in modules), force=True)
        self._rebuild_states()

    def _complete_pending_install(self) -> None:
        from infernux_editor import read_pending

        operation = read_pending(self.project_root)
        if not self.installation_only or operation is None or not operation["prepared"]:
            raise RuntimeError("Dependency publication requires a prepared installation.")
        self._prepared_python_baseline = operation["before"]
        request = operation["request"]
        if request["kind"] == "pip":
            after = self._python_environment_snapshot()
            requirements = _pip_requirement_targets(request["arguments"])
            if not _requirements_satisfied(tuple(item["requirement"] for item in requirements), after):
                raise RuntimeError("Prepared Python requirements remain unresolved")
            self.registry.record_python_install(
                syntax=request["syntax"], command=operation["command"],
                output=operation.get("output", ""), requirements=request["arguments"],
                dependency_requirements=requirements,
                changes=_python_environment_changes(operation["before"], after),
                owner="@project", python_environment=after,
            )
        elif request["kind"] == "package":
            self.install_package(request["path"], **request["options"])
        elif request["kind"] == "uninstall":
            self.uninstall(request["reference"])
        elif request["kind"] == "startup":
            after = self._python_environment_snapshot()
            if not _requirements_satisfied(request["requirements"], after, check_sources=True):
                raise RuntimeError("Prepared startup requirements remain unresolved")
            self.registry.record_python_reconciliation(
                requirements=request["requirements"],
                changes=_python_environment_changes(operation["before"], after),
                python_environment=after, owners=request["owners"],
            )
        else:
            raise ValueError(f"Unknown pending installation: {request['kind']}")

    def finalize_background_install(self, reference: str) -> PluginState:
        """Publish worker-written plugin assets and preload them on the editor thread."""

        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Plugin installation must be finalized on the editor thread")
        normalized = validate_reference(reference)
        self._refresh_editor_assets()
        self.preloads.catch_up()
        if self.themes is not None:
            # A background install can also commit theme-bearing dependencies.
            self.themes.refresh_all()
        self._deferred_catalog_changes.clear()
        self._rebuild_states()
        if self.states[normalized.casefold()].loaded:
            self._publish_package_runtime_scripts(normalized)
        return self.states[normalized.casefold()]

    def _startup_python_requirements(self) -> dict[str, tuple[str, ...]]:
        requirements = {
            str(record["reference"]): tuple(str(item["requirement"]) for item in record.get("python_requirements", ()))
            for record in self.registry.installed() if record.get("enabled", True)
        }
        project = tuple(dict.fromkeys(
            str(requirement)
            for dependency in self.registry.load()["python_dependencies"]
            for owner in dependency["owners"] if str(owner["reference"]).startswith("@")
            for requirement in owner["requirements"]
        ))
        from infernux.engine.project_requirements import _parse_requirements, requirements_path

        path = requirements_path(self.project_root)
        authored = tuple(spec for spec, _ in _parse_requirements(path)) if os.path.isfile(path) else ()
        authored_names = {item["name"] for item in _pip_requirement_targets(authored)}
        requirements["@project"] = authored + tuple(
            spec for spec in project if canonicalize_name(Requirement(spec).name) not in authored_names
        )
        return {reference: values for reference, values in requirements.items() if values}

    def _plan_startup_python(self) -> dict | None:
        owners = self._startup_python_requirements()
        requirements = list(dict.fromkeys(spec for values in owners.values() for spec in values))
        if not requirements:
            return None
        targets = _pip_requirement_targets(requirements)
        for dependency in self.registry.load()["python_dependencies"]:
            name, version = dependency["name"], dependency["installed_version"]
            constraints = [item["requirement"] for item in targets if item["name"] == name]
            if (version and constraints and not any(Requirement(spec).url for spec in constraints)
                    and _requirements_satisfied(constraints, {name: version})):
                requirements.append(f"{name}=={version}")
        before = self._python_environment_snapshot(names={item["name"] for item in targets})
        if _requirements_satisfied(requirements, before, check_sources=True):
            return None
        with self._pip_requirement_file(requirements) as path:
            install = self._resolve_python_install(["-r", path], replacing=owners)
        return {
            "request": {"kind": "startup", "requirements": requirements,
                        "owners": {key: _pip_requirement_targets(values) for key, values in owners.items()}},
            "before": before, "install": install,
        }

    def _reconcile_python_requirements_for_startup(self) -> tuple[str, ...]:
        """Launch preparation owns installation; the live host only checks its result."""
        requirements = [spec for values in self._startup_python_requirements().values() for spec in values]
        names = {item["name"] for item in _pip_requirement_targets(requirements)}
        before = self._python_environment_snapshot(names=names) if requirements else {}
        missing = [spec for spec in requirements if not _requirements_satisfied((spec,), before, check_sources=True)]
        self.python_requirement_error = (
            "Open this project from Hub or 'python -m infernux_editor <project>' to prepare: " + ", ".join(missing)
            if missing else ""
        )
        if missing:
            raise RuntimeError(self.python_requirement_error)
        return ()

    def _install_pip_lines(
        self, lines: Iterable[str]
    ) -> _PipInstallEffect:
        values = tuple(str(line) for line in lines)
        executable = self._project_python_executable()
        before = self._python_environment_snapshot(executable)
        requirements = _pip_requirement_targets(values)
        requested = tuple(item["requirement"] for item in requirements)
        if self.installation_only:
            if not _requirements_satisfied(requested, before):
                raise RuntimeError("Prepared plugin Python requirements remain unresolved")
            return _PipInstallEffect(
                self._prepared_python_baseline, before, requirements, (),
                "Dependencies prepared before editor startup.",
            )
        if requested and _requirements_satisfied(requested, before):
            return _PipInstallEffect(
                before,
                dict(before),
                requirements,
                (),
                "Requirements already satisfied by the project Python environment.",
            )
        try:
            with self._pip_requirement_file(values) as filtered:
                install = self._resolve_python_install(["-r", filtered])
            from infernux_editor import resolved_arguments

            command = (executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", *resolved_arguments(install))
            changed = {canonicalize_name(item["metadata"]["name"]) for item in install} & before.keys()
            result = self._run_python_change(list(command), changed)
            after = self._python_environment_snapshot(executable)
            if not _requirements_satisfied(requested, after):
                raise RuntimeError("pip completed but requested Python requirements remain unresolved")
            self._activate_installed_python_paths(
                before, after, executable=executable,
                reinstalled=(canonicalize_name(item["metadata"]["name"]) for item in install),
            )
            return _PipInstallEffect(
                before,
                after,
                requirements,
                command,
                result.stdout,
            )
        except _DependencyInUse:
            raise
        except BaseException as install_error:
            try:
                self._restore_python_environment(before, executable=executable)
            except Exception as rollback_error:
                raise RuntimeError(
                    "Plugin requirement installation failed and Python environment "
                    f"rollback was incomplete: {rollback_error}"
                ) from install_error
            raise

    def _activate_installed_python_paths(
        self,
        before: Mapping[str, str],
        after: Mapping[str, str],
        *,
        executable: str,
        reinstalled: Iterable[str] = (),
    ) -> None:
        """Publish newly installed site hooks before importing plugin lifecycles.

        pip runs in a child interpreter. Its successful exit does not process
        new .pth files in this Editor (notably pywin32's import paths and DLL
        bootstrap). Use CPython's site processing for the changed distributions,
        not hard-coded dependency paths or a second pass over unrelated hooks.
        An installation into a different interpreter must not affect this one.
        """
        if not (same_path(executable, sys.executable) or same_path(os.path.dirname(executable), sys.prefix)):
            return
        changed = sorted(set(reinstalled) | {
            name for name, version in after.items() if before.get(name) != version
        })
        if not changed:
            return

        def publish() -> None:
            import importlib
            import importlib.metadata
            import site

            importlib.invalidate_caches()
            hooks: set[str] = set()
            for name in changed:
                distribution = importlib.metadata.distribution(name)
                root = resolved_path(distribution.locate_file(""))
                for entry in distribution.files or ():
                    path = resolved_path(distribution.locate_file(entry))
                    if path.endswith(".pth") and same_path(os.path.dirname(path), root):
                        hooks.add(path)
            for path in sorted(hooks, key=path_key):
                # addpackage is the CPython 3.13 site primitive used by
                # addsitedir; unlike addsitedir it processes only this hook.
                site.addpackage(os.path.dirname(path), os.path.basename(path), None)
            importlib.invalidate_caches()

        if self.engine is not None and threading.current_thread() is not threading.main_thread():
            from infernux.host.commands import MainThreadCommandQueue

            MainThreadCommandQueue.instance().run_sync("plugin.python-site-publish", publish)
        else:
            publish()

    def _python_environment_snapshot(
        self, executable: str | None = None, *, names: set[str] | None = None,
    ) -> dict[str, str]:
        python = executable or self._project_python_executable()
        # When the project environment is the interpreter we are already
        # running in, enumerate installed distributions in-process instead of
        # spawning `python -m pip list` (which costs seconds on every editor
        # startup, under the "Preloading project plugins…" splash step).
        same_interpreter = same_path(python, sys.executable) or same_path(os.path.dirname(python), sys.prefix)
        if same_interpreter:
            import importlib.metadata

            distributions = importlib.metadata.distributions
            candidates = distributions() if names is None else (
                distribution for name in sorted(names) for distribution in distributions(name=name)
            )
            snapshot: dict[str, str] = {}
            for distribution in candidates:
                try:
                    metadata = distribution.metadata
                    name = canonicalize_name(str(metadata["Name"] or ""))
                    version = str(metadata["Version"] or "")
                except (OSError, ValueError) as exc:
                    Debug.log_suppressed("PluginManager.distribution_metadata", exc)
                    continue
                if name and version and name not in snapshot:
                    snapshot[name] = version
            return snapshot
        result = self._run_process(
            [python, "-m", "pip", "list", "--format=json"],
            cwd=self.project_root,
        )
        try:
            values = json.loads(result.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise RuntimeError("pip list returned invalid JSON") from exc
        if not isinstance(values, list):
            raise RuntimeError("pip list returned a non-list document")
        return {
            canonicalize_name(str(item.get("name", ""))): str(
                item.get("version", "")
            )
            for item in values
            if isinstance(item, Mapping)
            and str(item.get("name", "")).strip()
            and str(item.get("version", "")).strip()
        }

    def _rollback_pip_effect(self, effect: _PipInstallEffect | None) -> None:
        if effect is None or effect.rolled_back:
            return
        effect.rolled_back = True
        self._restore_python_environment(effect.before)

    def _restore_python_environment(
        self,
        baseline: Mapping[str, str],
        *,
        executable: str | None = None,
    ) -> None:
        python = executable or self._project_python_executable()
        current = self._python_environment_snapshot(python)
        added = sorted(set(current) - set(baseline))
        if added:
            self._run_process(
                [python, "-m", "pip", "uninstall", "-y", *added],
                cwd=self.project_root,
            )
        restore = [
            f"{name}=={version}"
            for name, version in sorted(baseline.items())
            if current.get(name) != version
        ]
        if restore:
            self._run_process(
                [python, "-m", "pip", "install", *restore],
                cwd=self.project_root,
            )

    def _python_dependency_release(
        self, reference: str, *, keep_names: set[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        plan = self.registry.python_release_plan(reference)
        actionable = [
            item
            for item in plan
            if (item.get("remaining_owners") or bool(item.get("managed", False)))
            and str(item.get("name", "")) not in (keep_names or set())
        ]
        if not actionable:
            return [], []
        remaining_requirements: list[str] = []
        uninstall: list[str] = []
        restore: list[str] = []
        for item in actionable:
            owners = item.get("remaining_owners", [])
            if owners:
                for owner in owners:
                    if isinstance(owner, Mapping):
                        remaining_requirements.extend(
                            str(value)
                            for value in owner.get("requirements", [])
                            if str(value).strip()
                        )
                continue
            if not bool(item.get("managed", False)):
                continue
            name = canonicalize_name(str(item.get("name", "")))
            previous = str(item.get("baseline_version", "")).strip()
            if previous:
                restore.append(f"{name}=={previous}")
            elif name:
                uninstall.append(name)
        return [*remaining_requirements, *restore], sorted(set(uninstall))

    def _release_python_dependencies(
        self, reference: str, *, keep_names: set[str] | None = None,
    ) -> dict[str, str] | None:
        requirements, uninstall = self._python_dependency_release(reference, keep_names=keep_names)
        if not requirements and not uninstall:
            return None
        if self.installation_only:
            return self._prepared_python_baseline
        from infernux_editor import resolved_arguments

        executable = self._project_python_executable()
        baseline = self._python_environment_snapshot(executable)
        install = self._resolve_python_install(requirements, replacing=(reference,)) if requirements and not _requirements_satisfied(requirements, baseline) else []
        uninstall = [name for name in uninstall if name in baseline]
        changed = ({canonicalize_name(item["metadata"]["name"]) for item in install} & baseline.keys()) | set(uninstall)
        with self._python_change_scope(changed) as loaded:
            if loaded:
                raise _DependencyInUse(loaded)
            try:
                if install:
                    self._run_process([
                        executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", *resolved_arguments(install),
                    ], cwd=self.project_root)
                if uninstall:
                    self._run_process([executable, "-m", "pip", "uninstall", "-y", *uninstall], cwd=self.project_root)
            except BaseException:
                self._restore_python_environment(baseline, executable=executable)
                raise
        return baseline

    def _defer_uninstall_python(self, reference: str, *, native_modules=()) -> bool:
        requirements, uninstall = self._python_dependency_release(reference)
        if not requirements and not uninstall and not native_modules:
            return False
        before = self._python_environment_snapshot() if requirements or uninstall else {}
        install = self._resolve_python_install(requirements, replacing=(reference,)) if requirements and not _requirements_satisfied(requirements, before) else []
        uninstall = [name for name in uninstall if name in before]
        changed = ({canonicalize_name(item["metadata"]["name"]) for item in install} & before.keys()) | set(uninstall)
        loaded = (*self._python_dependencies_in_use(changed), *(module.__name__ for module in native_modules))
        if not loaded:
            return False
        self._stage_python_install({
            "request": {"kind": "uninstall", "reference": reference},
            "before": before, "install": install, "uninstall": uninstall, "loaded": loaded,
            "native_modules": [module.__name__ for module in native_modules],
        })
        return True

    @contextmanager
    def _pip_requirement_file(self, requirements: Iterable[str]):
        with self._package_cache().workspace("requirements") as workspace:
            path = Path(workspace) / "requirements.txt"
            path.write_text(
                "".join(str(value).rstrip("\r\n") + "\n" for value in requirements),
                encoding="utf-8",
            )
            yield str(path)

    def _project_python_executable(self) -> str:
        runtime_root = os.path.join(
            self.project_root,
            ".runtime",
            PYTHON_RUNTIME_DIRECTORY,
        )
        if os.name == "nt":
            candidates = (
                os.path.join(runtime_root, "python.exe"),
                os.path.join(self.project_root, ".venv", "Scripts", "python.exe"),
            )
        else:
            candidates = (
                os.path.join(runtime_root, "bin", "python"),
                os.path.join(runtime_root, "bin", "python3"),
                os.path.join(self.project_root, ".venv", "bin", "python"),
                os.path.join(self.project_root, ".venv", "bin", "python3"),
            )
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        return sys.executable
