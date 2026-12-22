"""GameBuilder staging of project plugins into the Player.

Mixed into :class:`infernux.engine.game_builder.GameBuilder`; methods use its state."""

from __future__ import annotations

import json
import os
import py_compile
import shutil
from pathlib import Path

from infernux._source_kinds import is_host_python_source
from infernux.engine.path_utils import (
    is_path_within,
    portable_path,
    relative_path,
    resolved_path,
)
from infernux.engine.filesystem import (
    write_json_atomic,
)


class BuildPlayerPluginsMixin:
    """Stage and compile project plugin content for the Player."""

    def _stage_player_plugins(self, data_dir: str) -> None:
        """Stage enabled package files by GUID and structural Runtime policy."""

        from infernux.plugins.package import (
            InxPackage, PACKAGE_MANIFEST, package_control_guid, player_file_exported,
        )
        from infernux.plugins.registry import PluginRegistry
        from infernux.engine.project_context import is_editor_asset_path, package_script_reference
        from infernux.version import ENGINE_COMPATIBILITY_VERSION
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        registry = PluginRegistry(self.project_path)
        document = registry.load()
        runtime_records: list[dict[str, object]] = []
        dependency_constraints: set[str] = set()
        staged_plugin_guids: set[str] = set()
        assets_root = resolved_path(os.path.join(self.project_path, "Assets"))
        packages_root = resolved_path(os.path.join(self.project_path, "Packages"))
        indexed = {
            str(entry.get("guid", "")).casefold(): entry
            for entry in self._asset_index_entries()
            if str(entry.get("guid", "")).strip()
        }
        current_runtime_files: dict[str, list[dict[str, object]]] = {}
        current_references: dict[str, str] = {}
        for guid, entry in indexed.items():
            source = self._library_source_entry_path(entry)
            if not is_path_within(source, packages_root, allow_root=False):
                continue
            if is_editor_asset_path(relative_path(source, self.project_path)):
                continue
            reference = package_script_reference(source, self.project_path)
            if not reference:
                continue
            package_root = os.path.join(packages_root, *reference.split("/"))
            logical = portable_path(relative_path(source, package_root))
            if logical.partition("/")[0].casefold() != "runtime":
                continue
            current_references[reference.casefold()] = reference
            current_runtime_files.setdefault(reference.casefold(), []).append(
                {
                    "logical_path": logical,
                    "path_hint": portable_path(relative_path(source, self.project_path)),
                    "guid": guid,
                    "role": "runtime",
                    "owned": False,
                }
            )
        package_records = list(document.get("installed", []))
        installed_references = {
            str(item.get("reference", "")).casefold()
            for item in package_records if isinstance(item, dict)
        }
        for key in sorted(current_references.keys() - installed_references):
            # A local author does not install their own working tree. Generate
            # only the Player descriptor, preserving the live folder/module
            # identity even when the author chose a future distribution name.
            reference = current_references[key]
            package_root = os.path.join(packages_root, *reference.split("/"))
            metadata = InxPackage._source_document(package_root, None)
            package_records.append({
                "reference": reference,
                "name": str(metadata.get("name") or reference.rsplit("/", 1)[-1]),
                "version": str(metadata.get("version") or "0.0.0"),
                "engine": str(metadata.get("engine") or ""),
                "files": [],
                "control": {
                    "logical_path": PACKAGE_MANIFEST,
                    "path_hint": f"Packages/{reference}/{PACKAGE_MANIFEST}",
                    "guid": package_control_guid(reference),
                    "role": "control",
                    "owned": False,
                },
            })
        for raw in package_records:
            if not isinstance(raw, dict) or not bool(raw.get("enabled", True)):
                continue
            record = dict(raw)
            # Installation ownership is not the current package inventory.
            # AssetIndex includes files authored since installation; export
            # them without adopting them into the durable uninstall ledger.
            reference_key = str(record.get("reference", "")).casefold()
            current_files = current_runtime_files.get(reference_key, [])
            current_by_guid = {str(item["guid"]): item for item in current_files}
            files = []
            for item in record.get("files", []):
                if not isinstance(item, dict):
                    continue
                entry = indexed.get(str(item.get("guid", "")).casefold())
                # The fresh index is current membership. Deleted package
                # files remain in the uninstall ledger, not the Player.
                if entry is None:
                    continue
                source = self._library_source_entry_path(entry)
                if is_path_within(source, packages_root, allow_root=False):
                    current = current_by_guid.get(str(item["guid"]).casefold())
                    if current is None:
                        continue
                    # A GUID may have moved across Editor/Runtime or package
                    # boundaries since installation. Honor its current owner
                    # and role without rewriting installation history.
                    item = {**item, **current, "owned": bool(item.get("owned", True))}
                files.append(item)
            recorded_guids = {
                str(item.get("guid", "")).casefold()
                for item in files
                if isinstance(item, dict)
            }
            files.extend(
                item
                for item in sorted(
                    current_files,
                    key=lambda item: str(item["logical_path"]),
                )
                if str(item["guid"]) not in recorded_guids
            )
            runtime_files: list[dict[str, object]] = []
            for raw_file in files:
                if not isinstance(raw_file, dict):
                    continue
                logical = portable_path(str(raw_file.get("logical_path", ""))).strip("/")
                if not logical or not player_file_exported(raw_file, logical):
                    continue
                guid = str(raw_file.get("guid", "")).casefold()
                entry = indexed.get(guid)
                if entry is None:
                    raise RuntimeError(
                        f"Player plugin asset GUID is absent from AssetIndex: "
                        f"{record.get('reference', '')}:{guid}"
                    )
                source = self._library_source_entry_path(entry)
                if not (
                    is_path_within(source, assets_root, allow_root=False)
                    or is_path_within(source, packages_root, allow_root=False)
                ):
                    raise RuntimeError(
                        f"Player plugin GUID resolved outside Assets/Packages: {guid}: {source}"
                    )
                current_relative = portable_path(relative_path(source, self.project_path))
                if is_editor_asset_path(current_relative):
                    continue
                file_record = dict(raw_file)
                file_record["path_hint"] = current_relative
                runtime_files.append(file_record)
                staged_plugin_guids.add(guid)
                # Package payloads are selected by enabled package membership,
                # not by scene dependency traversal.  Bind them into the same
                # cooked GUID closure so RuntimeAssetCatalog can prove their
                # identity and dependencies after Content.inxpkg is sealed.
                cooked_entries = getattr(self, "_cooked_asset_entries", None)
                if cooked_entries is None:
                    cooked_entries = {}
                    self._cooked_asset_entries = cooked_entries
                cooked_entries[guid] = entry
                if is_path_within(source, packages_root, allow_root=False):
                    destination = os.path.join(data_dir, *current_relative.split("/"))
                    os.makedirs(os.path.dirname(destination), exist_ok=True)
                    shutil.copy2(source, destination)
                    meta = source + ".meta"
                    if not os.path.isfile(meta):
                        raise RuntimeError(f"Player plugin asset has no GUID metadata: {source}")
                    shutil.copy2(meta, destination + ".meta")
            if not runtime_files:
                continue
            engine_range = str(record.get("engine", ""))
            try:
                compatible = Version(ENGINE_COMPATIBILITY_VERSION) in SpecifierSet(engine_range)
            except ValueError as error:
                raise RuntimeError(
                    f"Player plugin {record['reference']} has an invalid engine range: {engine_range}"
                ) from error
            if not compatible:
                raise RuntimeError(
                    f"Player plugin {record['reference']} requires Infernux {engine_range}; "
                    f"current engine is {ENGINE_COMPATIBILITY_VERSION}"
                )
            dependency_constraints.update(
                str(item["requirement"]) for item in record.get("python_requirements", ())
            )
            # Local author packages have no install ledger. Their requirements
            # are constraints for runtime imports, not roots for Editor tools.
            from .project_requirements import _parse_requirements

            package_requirements = os.path.join(
                packages_root, *str(record["reference"]).split("/"), "requirements.txt"
            )
            if os.path.isfile(package_requirements):
                from infernux.plugins.manager import PluginManager

                requirements = PluginManager(self.project_path, runtime=True, installation_only=True)
                try:
                    plan = requirements.local_package_requirements(str(record["reference"]))
                    record["dependencies"] = sorted(set(record.get("dependencies", ())) | set(plan.references))
                    if any(line.strip() and not line.lstrip().startswith("#") for line in plan.python_lines):
                        with requirements._pip_requirement_file(plan.python_lines) as python_requirements:
                            dependency_constraints.update(
                                spec for spec, _module in _parse_requirements(python_requirements)
                            )
                finally:
                    requirements.shutdown()
            control = record.get("control")
            if not isinstance(control, dict):
                raise RuntimeError(
                    f"Installed plugin has no ownership control record: "
                    f"{record.get('reference', '')}"
                )
            # Player lifecycle discovery needs identity, ordering and the
            # cooked runtime file ledger only. Installation sources, cache
            # paths, timestamps, package pages and Python transaction history
            # are authoring state and may contain machine/user paths.
            runtime_records.append(
                {
                    "reference": str(record.get("reference", "")),
                    "name": str(record.get("name", "")),
                    "version": str(record.get("version", "")),
                    "engine": str(record.get("engine", "")),
                    "dependencies": list(record.get("dependencies", [])),
                    "enabled": True,
                    "files": runtime_files,
                    "control": {
                        "logical_path": str(control.get("logical_path", "")),
                        "path_hint": str(control.get("path_hint", "")),
                        "guid": str(control.get("guid", "")),
                        "role": "control",
                        "owned": bool(control.get("owned", True)),
                    },
                }
            )

        runtime_by_reference = {str(record["reference"]).casefold(): record for record in runtime_records}
        package_by_reference = {str(record["reference"]).casefold(): record for record in package_records
                                if isinstance(record, dict)}
        for record in runtime_records:
            for dependency in record["dependencies"]:
                key = str(dependency).casefold()
                if key in runtime_by_reference:
                    continue
                target = package_by_reference.get(key)
                reason = ("is not installed" if target is None else "is disabled"
                          if not bool(target.get("enabled", True)) else "has no exported Runtime content")
                raise RuntimeError(f"Player plugin dependency {record['reference']} -> {dependency}: {reason}")
        checked, checking = set(), []

        def check_dependencies(key):
            if key in checking:
                raise RuntimeError("Circular Player plugin dependency: " + " -> ".join(checking + [key]))
            if key in checked:
                return
            checking.append(key)
            for dependency in runtime_by_reference[key]["dependencies"]:
                check_dependencies(str(dependency).casefold())
            checking.pop()
            checked.add(key)

        for key in runtime_by_reference:
            check_dependencies(key)

        runtime_registry = {
            "$schema": document.get("$schema", "infernux.plugin_registry"),
            # Discovery/install sources are Editor concerns. A Player only
            # needs the lifecycle records selected above.
            "packages": [],
            "installed": runtime_records,
            "python_installs": [],
            "python_dependencies": [],
        }
        runtime_references = {str(record["reference"]).casefold() for record in runtime_records}
        for dependency in document.get("python_dependencies", ()):
            if dependency.get("installed_version") and any(
                str(owner["reference"]).casefold() in runtime_references
                for owner in dependency.get("owners", ())
            ):
                dependency_constraints.add(f"{dependency['name']}=={dependency['installed_version']}")
        self._player_dependency_constraints = tuple(sorted(dependency_constraints))
        write_json_atomic(
            os.path.join(data_dir, "ProjectSettings", "InxPlugins.json"),
            runtime_registry,
        )
        self._staged_player_plugin_guids = staged_plugin_guids

    def _compile_player_plugin_scripts(self, final_dir: str) -> None:
        """Compile exported package scripts without exposing source."""

        if not hasattr(self, "_player_python_source_paths"):
            self._player_python_source_paths = set()
            self._player_python_source_texts = {}
        data_root = os.path.join(final_dir, "Data")
        root = os.path.join(data_root, "Packages")
        if not os.path.isdir(root):
            return
        registry_path = os.path.join(data_root, "ProjectSettings", "InxPlugins.json")
        try:
            with open(registry_path, "r", encoding="utf-8") as stream:
                registry = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Player plugin registry is unreadable before script compilation: {registry_path}"
            ) from exc
        file_records = {
            portable_path(str(item.get("path_hint", ""))).casefold(): item
            for package in registry.get("installed", [])
            if isinstance(package, dict)
            for item in package.get("files", [])
            if isinstance(item, dict)
        }
        registry_changed = False
        guid_map = dict(getattr(self, "_runtime_script_guid_map", {}))
        cooked_sources_by_guid = {
            str(guid).casefold(): self._library_source_entry_path(entry)
            for guid, entry in getattr(self, "_cooked_asset_entries", {}).items()
        }
        for directory, _folders, filenames in os.walk(root):
            for filename in filenames:
                if not is_host_python_source(filename):
                    continue
                source = os.path.join(directory, filename)
                relative_source = portable_path(relative_path(source, data_root))
                record = file_records.get(relative_source.casefold())
                if record is None:
                    raise RuntimeError(
                        "Player plugin script has no frozen package file record: "
                        f"{relative_source}"
                    )
                try:
                    source_guid = str(record.get("guid", "")).casefold()
                    if not source_guid:
                        raise RuntimeError(
                            "Player plugin script has no frozen GUID identity: "
                            f"{relative_source}"
                        )
                    authored_source = cooked_sources_by_guid.get(source_guid, "")
                    if not authored_source:
                        raise RuntimeError(
                            "Player plugin script has no source in the frozen "
                            f"cook closure: {relative_source}"
                        )
                    self._player_python_source_paths.add(
                        resolved_path(authored_source)
                    )
                    from infernux.plugins.preload import _read_declarations

                    declarations = _read_declarations(source, data_root)
                    runtime_path = relative_source + "c"
                    record["compiled_path_hint"] = runtime_path
                    record["preload_declarations"] = [
                        {
                            "name": declaration.name,
                            "bases": list(declaration.bases),
                        }
                        for declaration in declarations
                    ]
                    registry_changed = True
                    source_text = Path(source).read_text(encoding="utf-8")
                    self._player_python_source_texts[resolved_path(authored_source)] = source_text
                    guid_map[source_guid] = runtime_path
                    cooked_source = self._cook_compute_source(source_text)
                    if cooked_source != source_text:
                        Path(source).write_text(cooked_source, encoding="utf-8", newline="\n")
                    py_compile.compile(
                        source,
                        cfile=source + "c",
                        dfile=relative_path(source, data_root),
                        optimize=2,
                        doraise=True,
                    )
                    os.remove(source)
                except (OSError, SyntaxError, ValueError, py_compile.PyCompileError) as exc:
                    raise RuntimeError(
                        f"Player plugin script compilation failed: {source}: {exc}"
                    ) from exc
        if registry_changed:
            write_json_atomic(registry_path, registry)
        self._runtime_script_guid_map = guid_map
        self._finalize_runtime_script_catalog(data_root)
