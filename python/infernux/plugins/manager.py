"""Transactional InxPackage installation and project lifecycle authority."""

from __future__ import annotations

import json
import os
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable, Mapping, TYPE_CHECKING

from packaging.specifiers import SpecifierSet
from packaging.version import Version

from infernux.core.file_read_cache import FileReadCache
from infernux.debug import Debug
from infernux.engine.path_utils import (
    is_path_within,
    lexical_path_key,
    path_key,
    portable_path,
    relative_path,
    resolved_path,
    same_path,
)
from infernux.engine.player_package_native import read_entry
from infernux.version import ENGINE_COMPATIBILITY_VERSION

from .content import (
    PAGE_EXTENSIONS,
    discover_plugin_pages,
    localized_intro as select_plugin_intro,
    read_plugin_pages,
    resolve_plugin_page_asset,
    split_markdown_images,
)
from .cache import SharedPackageCache
from .file_transaction import (
    InstallTransaction as _InstallTransaction,
    prune_package_directories,
    script_bytecode_paths as _script_bytecode_paths,
)
from .package import (
    InxPackage,
    InxPackagePreview,
    PACKAGE_MANIFEST,
    current_meta_bytes,
    portable_meta_bytes,
    package_control_root,
    package_destination,
    validate_reference,
)
from .preload import PreloadManager
from .project_index import _asset_database
from .registry import PluginRegistry
from .themes import scan_installed_themes

from ._manager_planning import _InstallPlanningMixin
from ._manager_python import _PythonDependencyMixin
from ._manager_sources import _PackageSourceMixin
from ._manager_support import (  # noqa: F401 - module surface kept for importers
    _InstallProgress,
    _GIT_PROGRESS_PERCENT,
    _SOURCE_DESCRIPTOR_FIELDS,
    _require_package_identity,
    _report_progress,
    _scaled_progress,
    PackageConflictError,
    _DependencyInUse,
    PluginState,
    _PlannedFile,
    _PluginRequirement,
    _PackageRequirements,
    _PipInstallEffect,
    _python_environment_changes,
    _pip_requirement_targets,
    _requirements_satisfied,
    _package_file_identities,
    _same_install,
    _meta_guid,
)

if TYPE_CHECKING:
    from .preload import PreloadState


class PluginManager(_PackageSourceMixin, _InstallPlanningMixin, _PythonDependencyMixin):
    """One project-scoped authority for InxPackage plugins and dependencies."""

    _instance: "PluginManager | None" = None

    def __init__(
        self, project_root: str, *, engine: Any = None, runtime: bool = False,
        installation_only: bool = False,
    ) -> None:
        self.project_root = resolved_path(project_root)
        if not self.project_root:
            raise ValueError("PluginManager requires a project root")
        self.engine = engine
        self.runtime = bool(runtime)
        self.installation_only = installation_only
        self._prepared_python_baseline: dict[str, str] | None = None
        self.pending_install = None
        if not self.runtime:
            from infernux_editor import read_pending

            self.pending_install = read_pending(self.project_root)
        self.official_catalog_error = ""
        self.python_requirement_error = ""
        self.registry = PluginRegistry(self.project_root)
        self.preloads = PreloadManager(
            self.project_root,
            engine=engine,
            runtime=runtime,
            registry=self.registry,
        )
        self.states: dict[str, PluginState] = {}
        self._resource_manager = None
        self._asset_error_presenter = None
        self._installing: set[str] = set()
        self._dependency_plans: dict[str, tuple[str, ...]] = {}
        self._deferred_catalog_changes: set[str] = set()
        self._page_workspaces = ExitStack()
        self._cached_page_roots = FileReadCache()
        self._shared_package_cache: SharedPackageCache | None = None
        self._content_reads = FileReadCache()
        self._content_asset_reads = FileReadCache()
        self._archive_reads = FileReadCache()
        self.themes = None
        if not runtime and not installation_only:
            from infernux.engine.editor_themes import EditorThemes
            self.themes = EditorThemes(self.project_root, self.registry, guid_paths=self._guid_index)
        self.preloads.on_failure = self._rebuild_states

    def _package_cache(self) -> SharedPackageCache:
        if self._shared_package_cache is None:
            self._shared_package_cache = SharedPackageCache(
                staging_root=os.path.join(
                    self.project_root, "Cache", "Plugins", ".staging"
                )
            )
        return self._shared_package_cache

    @classmethod
    def instance(cls) -> "PluginManager | None":
        return cls._instance

    @classmethod
    def startup(
        cls, project_root: str, *, engine: Any = None, runtime: bool = False
    ) -> "PluginManager":
        current = cls._instance
        normalized = resolved_path(project_root)
        if (
            current is not None
            and current.project_root == normalized
            and current.runtime == bool(runtime)
        ):
            current.engine = engine
            current.preloads.engine = engine
            if not runtime:
                current._reconcile_python_requirements_for_startup()
            current.reload_all()
            return current
        if current is not None:
            current.shutdown()
        manager = cls(normalized, engine=engine, runtime=runtime)
        cls._instance = manager
        if not runtime:
            from .official import (
                OfficialCatalogError,
                install_bundled_packages,
                sync_official_registry,
            )

            try:
                sync_official_registry(normalized)
            except OfficialCatalogError as exc:
                manager.official_catalog_error = str(exc)
                Debug.log_warning(
                    "Official plugin catalog is unavailable; continuing with "
                    f"installed, local, Git, and pip sources: {exc}"
                )
            # An existing built-in package may be reloaded by
            # install_bundled_packages(). Its Python dependencies therefore
            # have to exist before that call; restoring them afterwards leaves
            # the current Editor process with a failed preload even if pip later
            # succeeds.
            manager._reconcile_python_requirements_for_startup()
            install_bundled_packages(normalized, manager=manager)
        # Bundled packages load their own lifecycle exactly once while being
        # synchronized.  Catch up the remaining project/plugin declarations
        # without unloading those live instances and importing them again.
        manager.preloads.catch_up()
        if manager.themes is not None:
            manager.themes.refresh_all()
        manager._rebuild_states()
        if runtime:
            missing = [state.error for state in manager.states.values()
                       if state.enabled and "Missing package asset" in state.error]
            if missing:
                manager.shutdown()
                raise RuntimeError("Project package checkout is incomplete: " + "; ".join(missing))
        if not runtime:
            manager._attach_resource_events()
        return manager

    def shutdown(self) -> None:
        if self.themes is not None:
            self.themes.close()
        self._content_reads.clear()
        self._archive_reads.clear()
        self._page_workspaces.close()
        self._cached_page_roots.clear()
        if self._resource_manager is not None:
            self._resource_manager.unregister_script_catalog_callback(
                self._on_script_catalog_changed
            )
        self._resource_manager = None
        if self._asset_error_presenter is not None:
            self._asset_error_presenter.remove_listener(self._on_asset_errors_changed)
            self._asset_error_presenter = None
        failures = self.preloads.close()
        if failures:
            raise RuntimeError(
                "Plugin lifecycle shutdown failed; process restart required: "
                + "; ".join(state.error for state in failures)
            )
        self.states.clear()
        if PluginManager._instance is self:
            PluginManager._instance = None

    def reload_all(self) -> tuple[PluginState, ...]:
        self.preloads.reload_all()
        if self.themes is not None:
            self.themes.refresh_all()
        ranks = self.preloads._package_ranks()
        for record in sorted(self.registry.installed(), key=lambda item: ranks.get(str(item["reference"]).casefold(), -1)):
            self._publish_current_package_runtime(str(record["reference"]))
        return self._rebuild_states()

    def _rebuild_states(self) -> tuple[PluginState, ...]:
        snapshots = self.preloads.snapshots()
        installed = self.registry.installed()
        guid_index = self._guid_index() if installed else {}
        asset_failures = self._current_asset_failures() if installed else {}
        self.states.clear()
        for record in installed:
            state = self._state_for_record(record, snapshots, guid_index, asset_failures)
            self.states[state.reference.casefold()] = state
        published = (tuple(state.snapshot() for state in self.states.values()),
                     tuple((item["reference"], item.get("version", "")) for item in installed))
        if published != getattr(self, "_published_plugin_state", None):
            self._published_plugin_state = published
            from infernux.host.queries import emit_signal
            emit_signal("plugins.changed")
        if not self.runtime:
            scan_installed_themes(str(self.project_root), self.registry)
        return tuple(self.states.values())

    def reload(self, reference: str) -> PluginState:
        reference = validate_reference(reference)
        if self.registry.installed_record(reference) is None:
            raise KeyError(f"Plugin is not installed: {reference}")
        if self.installation_only:
            return PluginState(reference, package_control_root(self.project_root, reference))
        self.preloads.reload_package(reference)
        if self.themes is not None:
            self.themes.refresh_package(reference)
        self._publish_current_package_runtime(reference)
        self._rebuild_states()
        return self.states[reference.casefold()]

    def _publish_current_package_runtime(self, reference):
        """A reload request evaluates current code, independently of old errors."""
        record = self.registry.installed_record(reference)
        if record is None or not bool(record.get("enabled", True)):
            return
        if self.preloads.package_readiness_errors(reference):
            return
        lifecycle_paths = {path_key(item.path)
                           for item in self.preloads._candidate_declarations(self.preloads._catalog_declarations())
                           if self.preloads._path_belongs_to_package(item.path, reference)}
        if any(self.preloads.failures.get(path) for path in lifecycle_paths):
            return
        source = path_key(os.path.join(package_control_root(self.project_root, reference), PACKAGE_MANIFEST))
        self.preloads.failures.pop(source, None)
        try:
            self._publish_package_runtime_scripts(reference)
        except Exception as exc:
            # The coordinator normally supplies exact source diagnostics. A
            # failure before it owns a source still belongs to this package.
            if not self.preloads.package_errors(reference):
                self.preloads.failures[source] = f"{type(exc).__name__}: {exc}"
                Debug.log_error(f"Package runtime is unavailable [{reference}]: {exc}")

    def catch_up_preloads(self) -> tuple[PreloadState, ...]:
        """Load lifecycles that entered the GUID catalog after startup preload.

        Called once the startup AssetDatabase refresh has committed, so
        scripts created without a ``.meta`` sidecar still preload on their
        first editor session instead of waiting for the next restart.
        """
        previous_failures = dict(self.preloads.failures)
        loaded = self.preloads.catch_up()
        if loaded or self.preloads.failures != previous_failures:
            self._rebuild_states()
        return loaded

    def _content_root(self, reference: str) -> str:
        if self.registry.is_installed(reference):
            return package_control_root(self.project_root, reference)
        archive = self.cached_reference_path(reference)
        if not archive:
            return package_control_root(self.project_root, reference)
        def prepare(observed):
            observed.watch(archive)
            if not os.path.isfile(archive):
                raise FileNotFoundError(archive)
            # Preview documents only: never install or execute a downloaded plugin.
            preview = InxPackage.inspect(archive)
            root = self._page_workspaces.enter_context(self._package_cache().workspace("pages"))
            files = {str(item["logical_path"]): item for item in preview.file_records}

            def materialize(logical: str) -> None:
                destination = Path(root, *logical.split("/"))
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(read_entry(archive, str(files[logical]["archive_path"])))

            for logical in files:
                if logical.startswith("plugin_pages/"):
                    materialize(logical)
            for page in read_plugin_pages(root, list(preview.metadata["pages"])):
                for block in split_markdown_images(page["content"]):
                    if block["kind"] != "image":
                        continue
                    image = resolve_plugin_page_asset(
                        root, page["path"], block["source"], require_file=False
                    )
                    if image:
                        logical = Path(image).relative_to(root).as_posix()
                        if logical in files and not os.path.isfile(image):
                            materialize(logical)
            return root

        return self._cached_page_roots.get(archive, prepare, current=True)

    def content_pages(
        self,
        record: Mapping[str, object],
        *,
        locale: str | None = None,
    ) -> tuple[dict[str, str], ...]:
        reference = str(record.get("reference", ""))
        if locale is None:
            try:
                from infernux.engine.i18n import get_locale

                selected_locale = get_locale()
            except ImportError:
                selected_locale = "en"
        else:
            selected_locale = locale
        installed = self.registry.is_installed(reference)
        archive = "" if installed else self.cached_reference_path(reference)
        declared_pages = record.get("pages", [])

        def prepare(observed):
            # Observe the lexical project location as well as any extracted
            # preview. Replacing a package directory or retargeting a junction
            # must not keep an old, already-resolved content root alive.
            observed.watch(os.path.join(self.project_root, "Packages", *reference.split("/")))
            if archive:
                observed.watch(archive)
            control_root = self._content_root(reference)
            observed.watch_tree(os.path.join(control_root, "plugin_pages"), suffixes=PAGE_EXTENSIONS)
            descriptors = record.get("pages", [])
            if not descriptors:
                descriptors = list(discover_plugin_pages(control_root))
            return read_plugin_pages(
                control_root,
                descriptors,
                locale=selected_locale,
            )

        try:
            pages = self._content_reads.get(
                (reference, installed, archive, selected_locale,
                 json.dumps(declared_pages, sort_keys=True)), prepare,
            )
        except (OSError, ValueError):
            pages = ()
        if pages:
            return tuple(dict(page) for page in pages)
        intro = select_plugin_intro(record, selected_locale)
        if not intro:
            return ()
        return (
            {
                "id": "intro",
                "title": "Description",
                "path": "",
                "format": "text",
                "content": intro,
            },
        )

    def content_asset_path(
        self,
        record: Mapping[str, object],
        page: Mapping[str, object],
        source: str,
    ) -> str:
        reference = str(record.get("reference", ""))
        installed = self.registry.is_installed(reference)
        archive = "" if installed else self.cached_reference_path(reference)
        page_path = str(page.get("path", ""))

        def prepare(observed):
            observed.watch(os.path.join(self.project_root, "Packages", *reference.split("/")))
            if archive:
                observed.watch(archive)
            try:
                control_root = self._content_root(reference)
                path = resolve_plugin_page_asset(control_root, page_path, source, observations=observed)
                if path:
                    return path
            except ValueError:
                pass
            if not installed:
                return ""
            content_root = os.path.join(self.project_root, "Assets", "Plugins")
            try:
                return resolve_plugin_page_asset(content_root, page_path, source, observations=observed)
            except ValueError:
                return ""

        return self._content_asset_reads.get((reference, installed, archive, page_path, source), prepare)

    @staticmethod
    def require_edit_mode() -> None:
        from infernux.engine.play_mode import PlayModeManager

        play = PlayModeManager.instance()
        if play is not None and (not play.is_edit_mode or play.is_entering):
            raise RuntimeError("Stop Play before installing, updating or removing plugins.")

    def install_package(
        self,
        package_path: str,
        *,
        selected: Iterable[str] | None = None,
        install_dependencies: bool = True,
        source: Mapping[str, object] | None = None,
        progress: _InstallProgress | None = None,
        update: bool = False,
        expected_reference: str = "",
        expected_version: str = "",
    ) -> PluginState:
        self.require_edit_mode()
        if self.pending_install is not None and not self.installation_only:
            raise RuntimeError("Complete or cancel the pending dependency installation first.")
        _report_progress(progress, "inspect_package", 0.36)
        package_path = resolved_path(package_path)
        preview = InxPackage.inspect(package_path)
        # A registry request owns the identity. Reject mismatches before cache,
        # project files, dependency installation or preload publication.
        reference = _require_package_identity(
            preview.metadata, expected_reference=expected_reference, expected_version=expected_version,
        )
        compatibility = str(preview.metadata.get("engine", "")).strip()
        if compatibility and Version(ENGINE_COMPATIBILITY_VERSION) not in SpecifierSet(compatibility):
            raise RuntimeError(
                f"InxPackage requires Infernux {compatibility}, current engine is {ENGINE_COMPATIBILITY_VERSION}"
            )
        key = reference.casefold()
        if key in self._installing:
            raise RuntimeError(f"Circular plugin dependency: {reference}")
        current = self.registry.installed_record(reference)
        if update:
            if current is None:
                raise KeyError(f"Plugin is not installed: {reference}")
            if threading.current_thread() is not threading.main_thread():
                raise RuntimeError("Plugin update publication must run on the editor thread")
        if current is not None and not update:
            if _same_install(current, preview):
                return self.reload(reference)
            control = current.get("control", {})
            control_path = self._guid_index().get(str(control.get("guid", "")).casefold())
            if control_path:
                with open(control_path, "r", encoding="utf-8") as stream:
                    original = json.load(stream)
                if (
                    str(current.get("version", "")) == str(preview.metadata.get("version", ""))
                    and _package_file_identities(original.get("files", ()))
                    == _package_file_identities(preview.file_records)
                ):
                    return self._extend_package_install(current, preview, selected, progress)
            raise RuntimeError(
                f"Plugin is already installed with different content: {reference}; "
                "select an explicit package update"
            )
        removed: list[str] = []
        if update:
            if selected is not None:
                raise ValueError("An update preserves the existing package selection")
            planned, control, removed = self._plan_update(current, preview)
        native_modules = ()
        if update and not self.installation_only:
            from infernux.engine.reload.modules import loaded_native_modules
            native_modules = loaded_native_modules(
                [item.destination for item in planned if item.owned] + removed)
        requirements = self._plan_requirements(preview)
        dependencies = list(requirements.references)
        enabled = bool(current.get("enabled", True)) if update else True
        # Skipping dependency installation does not erase declared edges. The
        # required plugins must already be present in that mode.
        self._validate_dependency_plan(
            reference, dependencies, enabled=enabled,
            require_installed=not install_dependencies,
        )
        if (install_dependencies or native_modules) and not self.installation_only and not self._installing:
            if self._defer_package_python(
                preview, current, selected=selected, source=source, update=update,
                native_modules=native_modules, install_dependencies=install_dependencies,
            ):
                if native_modules:
                    self._retire_pending_native(reference, current, native_modules)
                    return self.states[reference.casefold()]
                return PluginState(reference, package_control_root(self.project_root, reference), restart_required=True)
        installed_before = {
            str(item.get("reference", "")).casefold()
            for item in self.registry.installed()
        }
        pip_effect: _PipInstallEffect | None = None
        python_baseline: dict[str, str] | None = None
        stopped = False
        committed = False
        publication_prepared = False

        def prepare_publication() -> None:
            nonlocal stopped, python_baseline, publication_prepared
            if publication_prepared:
                return
            # Dependencies have now been prepared. Validate their actual state
            # before retiring the old version or changing its Python environment.
            self._validate_dependency_plan(
                reference, dependencies, enabled=enabled, require_installed=True,
            )
            if not self.installation_only and threading.current_thread() is threading.main_thread() and any(
                dependency.casefold() not in self.states for dependency in dependencies
            ):
                # A fresh manager can see installed files before its startup
                # pass. Initialize them in graph order without restarting live
                # dependencies, including when installation was skipped.
                self.preloads.catch_up()
                self._rebuild_states()
            if update and not self.installation_only:
                if self.themes is not None:
                    self.themes.remove_package(reference)
                failures = self.preloads.unload_package(reference)
                if failures:
                    raise RuntimeError("Plugin lifecycle could not be stopped; restart required: "
                                       + "; ".join(state.error for state in failures))
                stopped = True
                self._retire_package_runtime_scripts(current)
                if install_dependencies and current.get("python_requirements"):
                    python_baseline = self._python_environment_snapshot(
                        self._project_python_executable(),
                    )
            publication_prepared = True

        self._installing.add(key)
        self._dependency_plans[key] = tuple(dependencies)
        try:
            cache_path, cache_relative = self._cache_package(
                package_path,
                reference,
                str(preview.metadata.get("version", "")),
            )
            resolved_source = dict(source or (current.get("source", {}) if update else {}))
            resolved_source.setdefault("type", "local")
            resolved_source.setdefault("location", package_path)
            resolved_source["cache_location"] = cache_relative
            resolved_source["cache_scope"] = "hub"
            if install_dependencies:
                _report_progress(progress, "resolve_dependencies", 0.48)
                requirement_dependencies, pip_effect = self._install_requirements(
                    preview,
                    progress=_scaled_progress(progress, 0.57, 0.66),
                    plan=requirements,
                    before_python_install=prepare_publication,
                )
                if pip_effect:
                    other_requirements = [
                        str(requirement)
                        for dependency in self.registry.load()["python_dependencies"]
                        for owner in dependency["owners"]
                        if str(owner["reference"]).casefold() != key
                        for requirement in owner["requirements"]
                    ]
                    if not _requirements_satisfied(other_requirements, pip_effect.after):
                        raise PackageConflictError(
                            "Plugin Python requirements conflict with another installed package"
                        )
                dependencies = list(requirement_dependencies)
                if update:
                    self._release_python_dependencies(
                        reference,
                        keep_names={item["name"] for item in pip_effect.requirements}
                        if pip_effect else set(),
                    )
            prepare_publication()
            _report_progress(progress, "plan_assets", 0.68)
            if not update:
                planned, control = self._plan_install(preview, selected)
            transaction = _InstallTransaction(self.project_root)
            registry_before = self.registry.load()
            registry_changed = False
            try:
                _report_progress(progress, "write_assets", 0.76)
                for path in removed:
                    for bytecode in _script_bytecode_paths(path):
                        transaction.remove(bytecode)
                    transaction.remove(path)
                    transaction.remove(path + ".meta")
                for item in planned:
                    if not item.owned:
                        continue
                    if update:
                        for bytecode in _script_bytecode_paths(item.destination):
                            transaction.remove(bytecode)
                    transaction.write(item.destination, item.payload)
                    transaction.write(item.destination + ".meta", portable_meta_bytes(item.meta_payload, item.destination_relative))
                control_payload = (
                    json.dumps(preview.metadata, ensure_ascii=False, indent=2) + "\n"
                ).encode("utf-8")
                if bool(control["owned"]):
                    transaction.write(str(control["absolute_path"]), control_payload)
                    transaction.write(
                        str(control["absolute_path"]) + ".meta",
                        portable_meta_bytes(current_meta_bytes(str(control["guid"])), str(control["path_hint"])),
                    )
                file_records = [
                    {
                        "logical_path": item.logical_path,
                        "path_hint": item.destination_relative,
                        "guid": item.guid,
                        "role": item.role,
                        "owned": item.owned,
                    }
                    for item in planned
                ]
                control_record = {
                    "logical_path": PACKAGE_MANIFEST,
                    "path_hint": str(control["path_hint"]),
                    "guid": str(control["guid"]),
                    "role": "control",
                    "owned": bool(control["owned"]),
                }
                _report_progress(progress, "update_registry", 0.84)
                registry_changed = True
                self.registry.record_install(
                    preview.metadata,
                    files=file_records,
                    control=control_record,
                    package_path=cache_path,
                    source=resolved_source,
                    dependencies=dependencies,
                    enabled=enabled,
                    transaction_id=transaction.id,
                    python_requirements=(
                        pip_effect.requirements if pip_effect else
                        current.get("python_requirements", ())
                        if update and not install_dependencies else ()
                    ),
                    python_changes=(pip_effect.changes if pip_effect else ()),
                    python_environment=(pip_effect.after if pip_effect else None),
                    python_install=(
                        {
                            "syntax": "requirements.txt",
                            "command": list(pip_effect.command),
                            "output": pip_effect.output[-4000:],
                        }
                        if pip_effect else None
                    ),
                )
                transaction.commit()
                committed = True
            except BaseException:
                transaction.rollback()
                if registry_changed:
                    self.registry.restore(registry_before)
                raise
            self._prune_package_directories(removed)
            if not self.installation_only:
                self._acknowledge_installed_scripts(planned)
            if not self.installation_only and threading.current_thread() is threading.main_thread():
                _report_progress(progress, "refresh_assets", 0.90)
                self._refresh_editor_assets()
                _report_progress(progress, "preload_plugin", 0.95)
                state = self.reload(reference)
            else:
                state = PluginState(
                    reference=reference,
                    root=package_control_root(self.project_root, reference),
                )
            _report_progress(progress, "complete", 1.0)
            return state
        except BaseException as install_error:
            if committed or self.installation_only:
                raise
            self._rollback_pip_effect(pip_effect)
            if python_baseline is not None:
                self._restore_python_environment(
                    python_baseline, executable=self._project_python_executable(),
                )
            rollback_errors = self._rollback_new_plugin_dependencies(
                installed_before,
                excluding=reference,
            )
            if rollback_errors:
                raise RuntimeError(
                    f"Plugin install failed and dependency rollback was incomplete for "
                    f"{reference}: {'; '.join(rollback_errors)}"
                ) from install_error
            # A failed installation never reactivates the retired implementation.
            if isinstance(install_error, _DependencyInUse) and len(self._installing) == 1:
                if self._defer_package_python(
                    preview, current, selected=selected, source=source, update=update,
                    ):
                    return PluginState(reference, package_control_root(self.project_root, reference), restart_required=True)
            raise
        finally:
            self._installing.discard(key)
            self._dependency_plans.pop(key, None)

    def _extend_package_install(
        self,
        current: Mapping[str, object],
        preview: InxPackagePreview,
        selected: Iterable[str] | None,
        progress: _InstallProgress | None,
    ) -> PluginState:
        """Add previously unchecked members of the same package, not an upgrade."""
        reference = str(current["reference"])
        installed = {str(item["logical_path"]) for item in current["files"]}
        selected_paths = None if selected is None else {
            portable_path(str(path)).strip("/") for path in selected
        }
        additions = tuple(
            str(item["logical_path"])
            for item in preview.file_records
            if str(item["logical_path"]) not in installed
            and (
                selected_paths is None
                or str(item["logical_path"]) in selected_paths
                or package_destination(reference, str(item["logical_path"])) in selected_paths
            )
        )
        if not additions:
            return self.reload(reference)

        self._installing.add(reference.casefold())
        try:
            planned, _control = self._plan_install(preview, additions)
            transaction = _InstallTransaction(self.project_root)
            registry_before = self.registry.load()
            registry_changed = False
            try:
                _report_progress(progress, "write_assets", 0.76)
                for item in planned:
                    if item.owned:
                        transaction.write(item.destination, item.payload)
                        transaction.write(item.destination + ".meta", portable_meta_bytes(item.meta_payload, item.destination_relative))
                document = self.registry.load()
                record = next(
                    item for item in document["installed"]
                    if str(item["reference"]).casefold() == reference.casefold()
                )
                record["files"].extend({
                    "logical_path": item.logical_path,
                    "path_hint": item.destination_relative,
                    "guid": item.guid,
                    "role": item.role,
                    "owned": item.owned,
                } for item in planned)
                record["transaction_id"] = transaction.id
                _report_progress(progress, "update_registry", 0.84)
                registry_changed = True
                self.registry.save(document)
                transaction.commit()
            except BaseException:
                transaction.rollback()
                if registry_changed:
                    self.registry.restore(registry_before)
                raise
            if not self.installation_only:
                self._acknowledge_installed_scripts(planned)
            if not self.installation_only and threading.current_thread() is threading.main_thread():
                self._refresh_editor_assets()
                state = self.reload(reference)
            else:
                state = PluginState(reference=reference, root=package_control_root(self.project_root, reference))
            _report_progress(progress, "complete", 1.0)
            return state
        finally:
            self._installing.discard(reference.casefold())

    @staticmethod
    def _acknowledge_installed_scripts(planned: Iterable[_PlannedFile]) -> None:
        """The install publication owns these writes, not their delayed echoes."""
        from infernux.core.assets import AssetManager

        for item in planned:
            # Bare content scripts in Assets/Plugins still use the normal asset
            # watcher. Only package Editor/Runtime scripts are published here
            # (or by finalize_background_install on the editor thread).
            if (
                item.owned
                and item.role in {"editor", "runtime"}
                and item.destination.casefold().endswith(".py")
            ):
                for event in ("created", "modified", "deleted"):
                    AssetManager._suppress_watcher_echo(event, item.destination)

    def _rollback_new_plugin_dependencies(
        self,
        installed_before: set[str],
        *,
        excluding: str,
    ) -> tuple[str, ...]:
        """Remove plugin dependencies introduced by one rejected install."""

        excluded = str(excluding).casefold()
        pending = {
            str(item.get("reference", "")).casefold(): str(
                item.get("reference", "")
            )
            for item in self.registry.installed()
            if str(item.get("reference", "")).casefold() not in installed_before
            and str(item.get("reference", "")).casefold() != excluded
        }
        failures: list[str] = []
        while pending:
            records = {
                str(item.get("reference", "")).casefold(): item
                for item in self.registry.installed()
                if str(item.get("reference", "")).casefold() in pending
            }
            removable = [
                key
                for key in pending
                if not any(
                    pending_key != key
                    and pending[key].casefold()
                    in {
                        str(value).casefold()
                        for value in records.get(pending_key, {}).get(
                            "dependencies", []
                        )
                    }
                    for pending_key in pending
                )
            ]
            if not removable:
                failures.append(
                    "dependency cycle prevented rollback: "
                    + ", ".join(sorted(pending.values()))
                )
                break
            for dependency_key in sorted(removable, reverse=True):
                dependency = pending.pop(dependency_key)
                try:
                    self.uninstall(dependency)
                except Exception as exc:
                    failures.append(
                        f"{dependency}: {type(exc).__name__}: {exc}"
                    )
        return tuple(failures)

    def install_reference(
        self,
        reference: str,
        *,
        install_dependencies: bool = True,
        progress: _InstallProgress | None = None,
    ) -> PluginState:
        self.require_edit_mode()
        current = self.registry.installed_record(reference)
        record = self.registry.find(reference)
        if current is not None:
            compatible = Version(ENGINE_COMPATIBILITY_VERSION) in SpecifierSet(str(current.get("engine", "")))
            if record is None or (compatible and Version(str(record["version"])) <= Version(str(current["version"]))):
                if not compatible:
                    raise RuntimeError(f"No compatible release is available for {reference} on Infernux {ENGINE_COMPATIBILITY_VERSION}")
                return self.reload(reference)
        if record is None:
            raise KeyError(
                f"Plugin reference was not found in the official registry: {reference}"
            )
        source = record.get("source")
        if not isinstance(source, Mapping):
            raise ValueError(f"Plugin registry source is invalid: {reference}")
        descriptor = dict(source)
        pinned_version = str(record.get("version", "")).strip()
        requirement = str(record.get("engine", ""))
        if Version(ENGINE_COMPATIBILITY_VERSION) not in SpecifierSet(requirement):
            raise RuntimeError(f"No compatible release is available for {reference} on Infernux {ENGINE_COMPATIBILITY_VERSION}")
        updating = current is not None
        if (
            str(descriptor.get("type", "")).strip().casefold() == "local"
            and descriptor.get("builtin") is True
        ):
            return self.install_source(
                descriptor,
                update=updating,
                install_dependencies=install_dependencies,
                progress=progress,
                expected_reference=reference,
                expected_version=pinned_version,
            )
        cache_path = self.cached_reference_path(reference)
        if cache_path:
            return self.install_package(
                cache_path,
                update=updating,
                source=descriptor,
                install_dependencies=install_dependencies,
                progress=progress,
                expected_reference=reference,
                expected_version=pinned_version,
            )
        return self.install_source(
            descriptor,
            update=updating,
            install_dependencies=install_dependencies,
            progress=progress,
            expected_reference=reference,
            expected_version=pinned_version,
        )

    def set_enabled(self, reference: str, enabled: bool) -> PluginState:
        self.require_edit_mode()
        reference = validate_reference(reference)
        record = self.registry.installed_record(reference)
        if record is None:
            raise KeyError(f"Plugin is not installed: {reference}")
        requested = bool(enabled)
        if bool(record.get("enabled", True)) == requested:
            return self.states.get(reference.casefold()) or self.reload(reference)
        installed = self.registry.installed()
        reference_key = reference.casefold()
        if not requested:
            blockers = [
                str(item.get("reference", ""))
                for item in installed
                if bool(item.get("enabled", True))
                and any(
                    str(dependency).casefold() == reference_key
                    for dependency in item.get("dependencies", [])
                )
            ]
            if blockers:
                raise RuntimeError(
                    f"Plugin {reference} is required by enabled plugins: "
                    + ", ".join(sorted(blockers))
                )
            if self.themes is not None:
                self.themes.remove_package(reference)
            failures = self.preloads.unload_package(reference)
            if failures:
                raise RuntimeError(
                    "Plugin lifecycle could not be stopped; restart required: "
                    + "; ".join(state.error for state in failures)
                )
            self.registry.set_enabled(reference, False)
            self._retire_package_runtime_scripts(record)
            self._rebuild_states()
            return self.states[reference_key]
        self._validate_dependency_plan(
            reference, record.get("dependencies", ()), enabled=True, require_installed=True,
        )
        self.registry.set_enabled(reference, True)
        return self.reload(reference)

    def uninstall(self, reference: str) -> dict[str, object]:
        self.require_edit_mode()
        if self.pending_install is not None and not self.installation_only:
            raise RuntimeError("Complete or cancel the pending dependency installation first.")
        reference = validate_reference(reference)
        record = self.registry.installed_record(reference)
        if record is None:
            raise KeyError(f"Plugin is not installed: {reference}")
        reference_key = reference.casefold()
        blockers = [
            str(item.get("reference", ""))
            for item in self.registry.installed()
            if any(
                str(dependency).casefold() == reference_key
                for dependency in item.get("dependencies", [])
            )
        ]
        if blockers:
            raise RuntimeError(
                f"Plugin {reference} is required by: {', '.join(sorted(blockers))}"
            )
        if not self.installation_only:
            from infernux.engine.reload.modules import loaded_native_modules
            index = self._guid_index()
            native_modules = loaded_native_modules(
                index.get(str(item["guid"]).casefold(), os.path.join(self.project_root, str(item["path_hint"])))
                for item in record["files"] if item.get("owned", True)
                and not self.registry.users_for_guid(str(item["guid"]), excluding=reference))
            if self._defer_uninstall_python(reference, native_modules=native_modules):
                if native_modules:
                    self._retire_pending_native(reference, record, native_modules)
                return {"reference": reference, "restart_required": True}
        if self.themes is not None:
            self.themes.remove_package(reference)
        failures = self.preloads.unload_package(reference) if not self.installation_only else ()
        if failures:
            raise RuntimeError(
                "Plugin lifecycle could not be stopped; uninstall aborted and restart required: "
                + "; ".join(state.error for state in failures)
            )
        python_baseline: dict[str, str] | None = None
        try:
            python_baseline = self._release_python_dependencies(reference)
        except BaseException as error:
            self.preloads.reload_package(reference)
            self._rebuild_states()
            if isinstance(error, _DependencyInUse) and self._defer_uninstall_python(reference):
                return {"reference": reference, "restart_required": True}
            raise
        removed: list[str] = []
        preserved: list[str] = []
        guid_index = self._guid_index()
        transaction = _InstallTransaction(self.project_root)
        registry_before = self.registry.load()
        registry_changed = False
        removed_caches: list[str] = []
        try:
            for item in [*record.get("files", []), record.get("control")]:
                if not isinstance(item, Mapping) or not bool(item.get("owned", True)):
                    continue
                guid = str(item.get("guid", "")).casefold()
                if self.registry.users_for_guid(guid, excluding=reference):
                    preserved.append(guid_index.get(guid, str(item.get("path_hint", ""))))
                    continue
                path = guid_index.get(guid)
                if not path:
                    continue
                for cache in _script_bytecode_paths(path):
                    transaction.remove(cache)
                    removed_caches.append(cache)
                transaction.remove(path)
                transaction.remove(path + ".meta")
                removed.append(path)
            registry_changed = True
            self.registry.remove_install(reference)
            if not self.installation_only:
                self._retire_package_runtime_scripts(record)
            transaction.commit()
        except BaseException as uninstall_error:
            transaction.rollback()
            if registry_changed:
                self.registry.restore(registry_before)
            python_rollback_error = None
            if python_baseline is not None and not self.installation_only:
                try:
                    self._restore_python_environment(python_baseline)
                except Exception as python_error:
                    python_rollback_error = python_error
            if not self.installation_only:
                try:
                    self.reload(reference)
                except Exception as reload_error:
                    Debug.log_suppressed("PluginManager.uninstall.rollback_reload", reload_error)
            if python_rollback_error is not None:
                raise RuntimeError(
                    "Plugin uninstall failed and Python environment rollback "
                    f"was incomplete: {python_rollback_error}"
                ) from uninstall_error
            raise
        self._prune_package_directories([*removed, *removed_caches])
        if self.installation_only:
            return {**record, "removed_files": removed, "preserved_shared_files": preserved}
        from infernux.core.assets import AssetManager

        for path in removed:
            if path.endswith(".py") and is_path_within(
                path, os.path.join(self.project_root, "Packages"), allow_root=False
            ):
                # Lifecycle/runtime retirement was committed above. A delayed
                # delete echo must not restart a replacement package at this
                # reference (including a legacy Editor -> editor migration).
                AssetManager._suppress_watcher_echo("deleted", path)
        self.preloads.forget_package(reference)
        self._rebuild_states()
        self._refresh_editor_assets()
        return {**record, "removed_files": removed, "preserved_shared_files": preserved}

    def _state_for_record(
        self,
        record: Mapping[str, object],
        lifecycle: tuple[dict[str, object], ...],
        guid_index: Mapping[str, str],
        asset_failures: Mapping[str, list[dict[str, str]]],
    ) -> PluginState:
        reference = str(record.get("reference", ""))
        package_lifecycle = tuple(
            item
            for item in lifecycle
            if str(item.get("package_reference", "")).casefold()
            == reference.casefold()
        )
        errors = [str(item.get("error", "")) for item in package_lifecycle if item.get("error")]
        errors.extend(self.preloads.package_errors(reference))
        errors.extend(self.preloads.package_readiness_errors(reference))
        pending = self.pending_install or {}
        request = pending.get("request", {})
        pending_reference = str(request.get("reference") or request.get("options", {}).get("expected_reference", ""))
        native_pending = bool(pending.get("native_modules") and pending_reference.casefold() == reference.casefold())
        if native_pending:
            errors.append("Loaded native extension members require an editor restart: "
                          + ", ".join(pending["native_modules"]))
        theme_errors = self.themes.package_errors(reference) if self.themes is not None else ()
        enabled = bool(record.get("enabled", True))
        resources = {}
        asset_errors = []
        native_restart = False
        files = list(record.get("files", []))
        if not self.runtime:
            files.append(record.get("control"))
        for item in files:
            if not isinstance(item, Mapping):
                continue
            guid = str(item.get("guid", "")).casefold()
            path = guid_index.get(guid)
            target = path or os.path.join(self.project_root, str(item.get("path_hint", "")))
            coordinator = self.preloads._reload
            state = coordinator.states.get(resolved_path(target)) if coordinator is not None else None
            native_restart |= state is not None and state.status == "restart_required"
            failures = (*asset_failures.get("guid:" + guid, ()),
                        *asset_failures.get("path:" + lexical_path_key(target), ()))
            for failure in failures:
                error = {"logical_path": str(item.get("logical_path", "")), **failure}
                if error not in asset_errors:
                    asset_errors.append(error)
            if not path:
                errors.append(f"Missing package asset {reference}: {item.get('logical_path', '')} ({guid})")
            elif item.get("role") != "control":
                resources[str(item.get("logical_path", ""))] = path
        return PluginState(
            reference,
            f"Packages/{reference}",
            enabled,
            loaded=enabled and not errors,
            error="; ".join([*errors, *theme_errors,
                             *(f"{item['logical_path']}: {item['error']}" for item in asset_errors)]),
            resources=resources,
            lifecycle=package_lifecycle,
            restart_required=native_pending or native_restart or any(
                bool(item.get("restart_required")) for item in package_lifecycle
            ),
            theme_errors=theme_errors,
            asset_errors=tuple(asset_errors),
        )

    def _current_asset_failures(self):
        """Read source import diagnostics when the host owns an authoring catalog."""
        from infernux.application import Application

        if self.runtime and Application.is_player():
            return {}
        database = _asset_database(self.engine)
        if database is None or not same_path(database.project_root, self.project_root):
            return {}
        entries = list(database.get_import_failures())
        if self._asset_error_presenter is not None:
            entries.extend(entry for entry in self._asset_error_presenter.errors.values()
                           if not entry.get("guid"))
        failures = {}
        for entry in entries:
            failure = {key: str(entry.get(key, "")) for key in ("guid", "path", "error")}
            if not failure["error"]:
                continue
            keys = ("guid:" + failure["guid"].casefold(),
                    "path:" + lexical_path_key(failure["path"].partition("::")[0]))
            for key in keys:
                failures.setdefault(key, []).append(failure)
        return failures

    def _attach_resource_events(self) -> None:
        from infernux.engine.resources_manager import ResourcesManager
        from infernux.engine.ui.asset_load_errors import AssetLoadErrors

        manager = ResourcesManager.instance()
        if manager is not None:
            manager.register_script_catalog_callback(self._on_script_catalog_changed)
            self._resource_manager = manager
        presenter = AssetLoadErrors.instance()
        if (presenter is not None and presenter.database is not None
                and same_path(presenter.database.project_root, self.project_root)):
            presenter.add_listener(self._on_asset_errors_changed)
            self._asset_error_presenter = presenter

    def _on_asset_errors_changed(self) -> None:
        if not self._installing:
            self._rebuild_states()

    def _on_script_catalog_changed(self, file_path: str, event_type: str) -> None:
        if self._installing:
            self._deferred_catalog_changes.add(resolved_path(file_path))
            return
        normalized = portable_path(str(file_path)).casefold()
        if normalized.endswith(".theme.json"):
            if self.themes is not None:
                self.themes.resource_changed(resolved_path(file_path))
                self._rebuild_states()
            return
        if normalized.endswith("/editor/translations.json"):
            reference = self.preloads.package_reference_for_path(file_path)
            if reference:
                self.preloads.reload_package_translations(reference)
        elif not normalized.endswith(".py"):
            return
        # The resource coordinator already constructed and activated this source.
        self._rebuild_states()

    def _publish_package_runtime_scripts(self, reference: str) -> None:
        """Publish installed Runtime components through the resource authority."""

        record = self.registry.installed_record(reference)
        if record is None:
            raise KeyError(f"Plugin is not installed: {reference}")
        if not bool(record.get("enabled", True)):
            return
        from infernux.engine.resources_manager import ResourcesManager

        manager = ResourcesManager.instance()
        if manager is None:
            return
        if not same_path(getattr(manager, "_project_path", ""), self.project_root):
            raise RuntimeError(
                "Active ResourcesManager belongs to a different project during plugin install"
            )

        from infernux.engine.project_context import is_project_component_script
        handler = manager._ensure_event_handler()
        graph = handler.reload.graph
        runtime_paths = {path for path in self._package_runtime_script_paths(record)
                         if is_project_component_script(path, self.project_root)}
        for source in graph.affected_closure(self.preloads._package_source_paths(reference)):
            runtime_paths.add(graph.module_for_path(source.path_key).source_path)
        if runtime_paths:
            handler.reload.ensure_ready(runtime_paths)

    def _retire_package_runtime_scripts(self, record: Mapping[str, object]) -> None:
        """Remove package gameplay types and modules from the active runtime."""

        from infernux.engine.resources_manager import ResourcesManager

        manager = ResourcesManager.instance()
        if manager is None:
            return
        if not same_path(getattr(manager, "_project_path", ""), self.project_root):
            raise RuntimeError(
                "Active ResourcesManager belongs to a different project during plugin retirement"
            )
        paths = self._package_runtime_script_paths(record, retiring=True)
        if paths:
            manager.retire_script_paths(paths)

    def _package_runtime_script_paths(
        self, record: Mapping[str, object], *, retiring: bool = False
    ) -> list[str]:
        """Current Runtime scripts, plus historical module paths for retirement."""

        from infernux.engine.project_context import package_script_reference

        guid_paths = self._guid_index()
        paths: dict[str, str] = {}
        if retiring:
            for item in record.get("files", []):
                if not isinstance(item, Mapping) or item.get("role") != "runtime":
                    continue
                hint = portable_path(str(item.get("path_hint", ""))).strip("/")
                if hint.casefold().endswith(".py"):
                    # Removed or moved files can still have live modules at
                    # their old paths. Never reinterpret the current Editor
                    # destination of that GUID as a gameplay module to retire.
                    path = resolved_path(os.path.join(self.project_root, *hint.split("/")))
                    paths[path_key(path)] = path
        reference = str(record["reference"])
        root = package_control_root(self.project_root, reference)
        for path in guid_paths.values():
            if not path.casefold().endswith(".py") or not is_path_within(path, root, allow_root=False):
                continue
            logical = portable_path(relative_path(path, root))
            if logical.partition("/")[0].casefold() != "runtime":
                continue
            current_reference = package_script_reference(path, self.project_root)
            # A nested package is independent. During uninstall the removed
            # control file may already be gone; the transaction's record still
            # defines which surviving, user-authored scripts must be retired.
            if current_reference and current_reference.casefold() != reference.casefold():
                continue
            paths[path_key(path)] = path
        return [paths[key] for key in sorted(paths)]

    def _refresh_editor_assets(self) -> None:
        if self.installation_only or threading.current_thread() is not threading.main_thread():
            return
        database = _asset_database(self.engine)
        if database is not None and same_path(database.project_root, self.project_root):
            database.refresh()

    def _prune_package_directories(self, removed_paths: Iterable[str]) -> None:
        prune_package_directories(self.project_root, removed_paths)


__all__ = ["PackageConflictError", "PluginManager", "PluginState"]
