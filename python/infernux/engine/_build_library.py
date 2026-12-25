"""GameBuilder cooked asset, library artifact and particle artifact staging.

Mixed into :class:`infernux.engine.game_builder.GameBuilder`; methods use its state."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
from pathlib import Path

import infernux.resources as _resources
from infernux._source_kinds import is_gpu_source, is_host_python_source, source_extension
from infernux.engine.path_utils import (
    is_lexical_path_within,
    is_path_within,
    lexical_path_key,
    portable_path,
    relative_path,
    resolved_path,
)
from infernux.engine.filesystem import (
    write_json_atomic,
)
from infernux.engine.runtime_artifact_catalog import (
    RUNTIME_AUTHORING_DOCUMENT_SUFFIXES,
    RUNTIME_BINARY_DOCUMENT_SUFFIXES,
    RUNTIME_JSON_DOCUMENT_SUFFIXES,
    RuntimeArtifactError,
    _asset_refs,
    logical_asset_type,
    logical_type_for_path,
    payload_kind_for,
    runtime_artifact_id,
    source_fingerprint,
    validate_artifact,
)


class BuildLibraryContentMixin:
    """Copy cooked assets and stage library runtime artifacts and documents."""

    def _copy_cooked_assets(
        self,
        data_dir: str,
        *,
        package_builtin_resources: bool = False,
    ) -> None:
        """Stage every current project asset selected from the AssetIndex."""

        try:
            entries = self._asset_index_entries()
            if not entries and self._full_build_validated:
                raise RuntimeError(
                    "Player asset cook selected no runtime assets; refresh Assets "
                    "and add at least one valid build scene"
                )
            selected = self._collect_library_asset_entries(
                entries, extra_roots=tuple(sorted(getattr(self, "_staged_player_plugin_guids", ())))
            )
        except RuntimeArtifactError as exc:
            raise RuntimeError(f"Player asset cook failed: {exc}") from exc

        self._cooked_asset_entries = dict(selected)

        assets_root = resolved_path(os.path.join(self.project_path, "Assets"))
        packages_root = resolved_path(os.path.join(self.project_path, "Packages"))
        builtin_resources_roots = self._builtin_resource_roots()
        copied: set[str] = set()

        def copy_source(source_path: str, *, entry: dict, reason: str) -> None:
            source = resolved_path(source_path)
            if not is_lexical_path_within(source, assets_root, allow_root=False):
                raise RuntimeError(
                    f"Player asset cook source is outside Assets ({reason}): {source}"
                )
            if not os.path.isfile(source):
                raise RuntimeError(
                    f"Player asset cook source is missing ({reason}): {source}"
                )
            if source.casefold().endswith(".meta"):
                return
            relative = relative_path(source, self.project_path, resolve=False)
            key = relative.casefold()
            if key in copied:
                return
            destination = os.path.join(data_dir, *relative.split("/"))
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copy2(source, destination)
            # Validate the captured revision, including a save between the
            # source check and the copy. Later phases consume only this copy.
            source_fingerprint(data_dir, {**entry, "normalized_path": relative})
            copied.add(key)

        for guid in sorted(selected):
            entry = selected[guid]
            source = self._library_source_entry_path(entry)
            package_source = is_lexical_path_within(source, packages_root, allow_root=False)
            if package_source and guid.casefold() not in getattr(self, "_staged_player_plugin_guids", ()):
                raise RuntimeError(
                    f"Player dependency is not exported by an enabled Runtime package: {guid}: {source}"
                )
            builtin_relative = (
                self._builtin_resource_relative_path(source, roots=builtin_resources_roots)
                if bool(entry.get("read_only", False))
                else ""
            )
            validation_root = self.project_path
            if not is_lexical_path_within(source, validation_root, allow_root=False):
                validation_root = (
                    self._builtin_resource_source_root(source, builtin_relative)
                    if builtin_relative
                    else next(
                        (
                            root
                            for root in builtin_resources_roots
                            if is_lexical_path_within(source, root, allow_root=False)
                        ),
                        validation_root,
                    )
                )
            try:
                source_fingerprint(validation_root, entry)
            except RuntimeArtifactError as exc:
                raise RuntimeError(
                    f"Player asset cook rejected stale AssetIndex entry {guid}: {exc}"
                ) from exc
            if str(entry.get("artifact_path", "") or "").strip():
                # The current Library artifact replaces its authoring source;
                # _stage_library_runtime_artifacts validates and stages it.
                continue
            if "import_document" in entry.get("metadata", {}).get("metadata", {}):
                # Owned model clips have no source file of their own. Their
                # importer document is staged by _stage_library_runtime_documents.
                continue
            if logical_asset_type(entry) in {"texture", "mesh", "rendertexture"}:
                # Known source types require their imported runtime artifact.
                # Do not silently publish a raw image/model when import failed.
                source_kind = "model" if logical_asset_type(entry) == "mesh" else "texture"
                raise RuntimeError(
                    f"Player asset cook refused raw {source_kind} source without a compiled artifact: "
                    f"guid={guid}, source={source}"
                )
            if is_lexical_path_within(source, assets_root, allow_root=False):
                copy_source(source, entry=entry, reason=f"AssetIndex GUID {guid}")
                continue
            if package_source:
                # Enabled Runtime membership staged this exact source before
                # dependency selection; it is consumed from Data/ below.
                source_fingerprint(data_dir, {
                    **entry, "normalized_path": relative_path(source, self.project_path, resolve=False),
                })
                continue
            if bool(entry.get("read_only", False)) and builtin_relative:
                if package_builtin_resources:
                    destination_relative = (
                        f"infernux/resources/{builtin_relative}"
                    )
                    destination_key = destination_relative.casefold()
                    if destination_key not in copied:
                        self._copy_builtin_content_resource(data_dir, source, destination_relative)
                        copied.add(destination_key)
                continue
            raise RuntimeError(
                "Player asset cook selected an unsupported source outside "
                f"Assets: guid={guid}, source={source}"
            )

        if not copied and self._full_build_validated:
            raise RuntimeError(
                "Player asset cook selected no runtime assets; refresh Assets "
                "and add at least one valid build scene"
            )

    @classmethod
    def _is_player_editor_path(cls, relative: str) -> bool:
        """Return whether a staged path belongs exclusively to the Editor."""

        normalized = str(relative).replace("\\", "/").lstrip("/").casefold()
        from infernux.engine.project_context import is_editor_asset_path

        return (
            normalized.startswith("projectsettings/.infernux-engine-lock.")
            or is_editor_asset_path(normalized)
            or normalized in {path.casefold() for path in cls._PLAYER_EXCLUDED_CONTENT_RELATIVE_PATHS}
        )

    def _prune_player_editor_data(self, data_dir: str) -> None:
        """Remove known Editor services before any Player content is cooked."""

        for relative in sorted(self._PLAYER_EXCLUDED_CONTENT_RELATIVE_PATHS):
            candidate = os.path.join(data_dir, *relative.split("/"))
            if not os.path.isfile(candidate):
                continue
            try:
                os.remove(candidate)
            except FileNotFoundError:
                continue
        self._remove_empty_directory_tree(os.path.join(data_dir, "Logs"))

    def _library_source_entry_path(self, entry: dict) -> str:
        raw = str(entry.get("normalized_path", "")).replace("\\", "/")
        candidate = raw if os.path.isabs(raw) else os.path.join(self.project_path, raw)
        return resolved_path(candidate)

    def _builtin_resource_roots(self) -> tuple[str, ...]:
        """Return every source root that may own indexed engine resources.

        Graphical Editor startup mirrors resources into ``Library/Resources``
        before importing them. A caller-controlled Headless host can index the
        package resource tree directly instead. Both identities describe the
        same immutable Runtime.inxrt payload and must produce the same cooked
        GUID catalog.
        """

        candidates = (
            os.path.join(self.project_path, "Library", "Resources"),
            getattr(_resources, "resources_path", ""),
            _resources.get_package_resources_path(),
        )
        roots: list[str] = []
        seen: set[str] = set()
        for candidate in candidates:
            if not candidate:
                continue
            root = resolved_path(candidate)
            identity = lexical_path_key(root)
            if identity in seen:
                continue
            seen.add(identity)
            roots.append(root)
        return tuple(roots)

    def _builtin_resource_relative_path(
        self, source_path: str, *, roots: tuple[str, ...]
    ) -> str:
        """Classify an already resolved AssetIndex source against canonical roots."""
        source = source_path
        for root in roots:
            if is_lexical_path_within(source, root, allow_root=False):
                return relative_path(source, root, resolve=False)
        # A source checkout may run the Editor while an installed wheel in the
        # project's virtual environment performs the build. Both trees own
        # the same immutable built-ins, but their absolute roots differ. The
        # canonical package layout remains a stable runtime identity.
        portable = portable_path(source)
        marker = "/infernux/resources/"
        marker_index = portable.casefold().rfind(marker)
        if marker_index >= 0:
            relative = portable[marker_index + len(marker) :].lstrip("/")
            if relative and not relative.startswith("../"):
                return relative
        return ""

    def _builtin_resource_source_root(self, source_path: str, relative: str) -> str:
        """Return the resource root represented by one canonical source path."""

        root = source_path
        for _part in Path(relative).parts:
            root = os.path.dirname(root)
        return root

    @staticmethod
    def _copy_builtin_content_resource(data_dir: str, source: str, relative: str) -> None:
        destination = os.path.join(data_dir, *relative.split("/"))
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copy2(source, destination)

    def _collect_library_asset_entries(
        self, entries: list[dict], *, extra_roots: tuple[str, ...] = ()
    ) -> dict[str, dict]:
        """Select current runtime products beneath ``Assets``, excluding Editor.

        Player builds deliberately use a conservative content policy while
        the engine is still evolving: authoring sources are converted to
        Library products and explicit Editor folders are excluded, but no
        scene-reachability analysis is allowed to
        remove a project asset.  Runtime script choices, RenderStack pipeline
        providers and effect groups are dynamic and cannot be proven from a
        static scene closure without changing Editor behavior.

        Direct AssetIndex dependencies are still followed so a selected
        project product can retain read-only engine artifacts it explicitly
        references.  Engine shaders are also symbolic runtime entry points:
        RenderGraph and FullscreenRenderer address hidden stages by registered
        shader ID, so no serialized project GUID can express those edges. Preserve
        every read-only built-in shader identity in the Player catalog while
        keeping its bytes exclusively in Runtime.inxrt.  This is validation
        and identity propagation, not content pruning.
        """

        from infernux.engine.project_context import is_editor_asset_path

        by_guid = {str(item["guid"]): item for item in entries}
        assets_root = resolved_path(os.path.join(self.project_path, "Assets"))
        packages_root = resolved_path(os.path.join(self.project_path, "Packages"))
        # Resolve aliases once before comparing the published source identities.
        source_paths = {
            str(entry["guid"]): self._library_source_entry_path(entry)
            for entry in entries
        }
        builtin_roots = self._builtin_resource_roots()
        editor_guids = {
            guid for guid, source in source_paths.items()
            if is_lexical_path_within(source, self.project_path, allow_root=False)
            and is_editor_asset_path(relative_path(source, self.project_path, resolve=False))
        }
        indexed_source_paths = {
            lexical_path_key(source) for source in source_paths.values()
        }
        for scene_guid in self._build_scene_guids():
            scene_path = self._resolve_build_scene_guid(scene_guid)
            if is_editor_asset_path(relative_path(scene_path, self.project_path, resolve=False)):
                raise RuntimeError(f"BuildSettings scene is editor-only: {scene_guid}")
            if lexical_path_key(scene_path) not in indexed_source_paths:
                raise RuntimeError(
                    "BuildSettings scene is absent from the current AssetIndex: "
                    f"{scene_guid}"
                )
        roots = {
            guid for guid, source in source_paths.items()
            if guid not in editor_guids
            and is_lexical_path_within(source, assets_root, allow_root=False)
        }
        # The splash cooker reads the original via the full AssetIndex. Explicit
        # splash-only sources need no second runtime copy. Dependencies and
        # plugin roots below can still select a source used elsewhere.
        roots.difference_update(
            item["asset_guid"] for item in getattr(self, "splash_items", ()) if item.get("splash_only")
        )
        builtin_runtime_resources = {_resources._MONO_FONT_RESOURCE.casefold(), _resources._SH_BLUE_NOISE_RESOURCE}
        for guid, entry in by_guid.items():
            if entry.get("read_only"):
                relative = self._builtin_resource_relative_path(source_paths[guid], roots=builtin_roots).casefold()
                if (relative in builtin_runtime_resources
                        or (relative.startswith("shaders/") and logical_asset_type(entry) == "shader")):
                    roots.add(guid)

        # The package export policy has already selected these GUIDs. Their
        # imported products and dependencies use the same closure as Assets.
        roots.update(extra_roots)
        selected: dict[str, dict] = {}
        pending = sorted(roots)
        while pending:
            guid = pending.pop(0)
            if guid in selected:
                continue
            if guid not in by_guid:
                raise RuntimeError(
                    "AssetIndex dependency is absent from the current catalog: "
                    f"{guid}"
                )
            if guid in editor_guids:
                raise RuntimeError(
                    "Player asset dependency references editor-only content: "
                    f"{source_paths[guid]}"
                )
            entry = by_guid[guid]
            # A dependency or a plug-in root must not smuggle a cooked artifact
            # from an unrelated project folder into the runtime catalog.
            source = source_paths[guid]
            if (not is_lexical_path_within(source, assets_root, allow_root=False)
                    and not is_lexical_path_within(source, packages_root, allow_root=False)
                    and not (entry.get("read_only") and self._builtin_resource_relative_path(
                        source, roots=builtin_roots))):
                raise RuntimeError(f"Player dependency is outside runtime asset roots: {guid} ({source})")
            selected[guid] = entry
            for dependency in sorted(entry.get("dependencies", [])):
                if dependency not in selected:
                    pending.append(str(dependency))
        return selected

    def _ensure_selected_particle_artifacts(self, selected: dict[str, dict]) -> None:
        """Compile any selected ParticleGraph whose Library product is missing."""
        from infernux.engine.project_context import using_project_root
        from infernux.particle.artifact import ParticleArtifactRegistry

        with using_project_root(self.project_path):
            for guid, entry in selected.items():
                if logical_asset_type(entry) != "particlegraph":
                    continue
                source_path = self._library_source_entry_path(entry)
                try:
                    ParticleArtifactRegistry.ensure_source_compiled(
                        source_path, guid=str(guid)
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Library particle artifact compile failed: {source_path}: {exc}"
                    ) from exc

    def _particle_library_artifacts(self) -> dict[str, dict]:
        index_path = os.path.join(
            self.project_path, "Library", "Artifacts", "Particle", self._PARTICLE_RUNTIME_INDEX_FILENAME
        )
        if not os.path.isfile(index_path):
            return {}
        try:
            with open(index_path, "r", encoding="utf-8") as stream:
                document = json.load(stream)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Particle RuntimeIndex is unreadable: {index_path}") from exc
        if (
            type(document) is not dict
            or set(document) != {"$schema", "entries"}
            or document.get("$schema") != "infernux.particle_runtime_index"
            or type(document.get("entries")) is not list
        ):
            raise RuntimeError("Particle RuntimeIndex does not use the current schema")
        result: dict[str, dict] = {}
        for item in document["entries"]:
            if (
                type(item) is not dict
                or set(item) != {"guid", "path_hint", "stable_id"}
                or any(type(item.get(key)) is not str for key in item)
            ):
                raise RuntimeError("Particle RuntimeIndex contains an invalid entry")
            guid = item["guid"].strip()
            if not guid:
                continue
            if guid in result:
                raise RuntimeError(
                    f"Particle RuntimeIndex contains duplicate GUID: {guid}"
                )
            result[guid] = item
        return result

    def _stage_library_runtime_artifacts(self, data_dir: str) -> None:
        """Stage current compiled artifacts and remember source replacements."""
        from infernux.particle.artifact import ParticleArtifactRegistry

        selected = self._cooked_asset_entries
        by_guid = {str(entry["guid"]): entry for entry in self._asset_index_entries()}
        self._ensure_selected_particle_artifacts(selected)
        particle_index = self._particle_library_artifacts()
        builtin_roots = self._builtin_resource_roots()
        copied: set[str] = set()
        for guid in sorted(selected):
            entry = selected[guid]
            source_path = self._library_source_entry_path(entry)
            asset_type = logical_asset_type(entry)
            artifact_paths: list[str] = []
            relative_artifact = str(entry.get("artifact_path", "")).replace("\\", "/")
            if relative_artifact:
                artifact_paths.append(relative_artifact)
            elif asset_type == "particlegraph":
                particle = particle_index.get(guid)
                if particle is None:
                    raise RuntimeError(
                        "Particle RuntimeIndex has no entry for imported asset GUID: "
                        f"{guid}"
                    )
                artifact_paths.append(self._particle_artifact_relative(guid))
            if not artifact_paths:
                if asset_type in {"texture", "mesh", "particlegraph", "rendertexture"}:
                    raise RuntimeError(
                        "Library asset has no compiled artifact path: "
                        f"guid={guid}, source={source_path}"
                    )
                continue

            builtin_relative = (
                self._builtin_resource_relative_path(source_path, roots=builtin_roots)
                if entry.get("read_only", False)
                else ""
            )
            source_root = None
            source_entry = entry
            if builtin_relative:
                source_root = self._builtin_resource_source_root(source_path, builtin_relative)
                source_entry = {**entry, "normalized_path": source_path}
            source_relative = (
                f"Library/Resources/{builtin_relative}"
                if builtin_relative
                else relative_path(source_path, self.project_path, resolve=False)
            )
            binding = None
            for relative_artifact in artifact_paths:
                artifact_path = resolved_path(os.path.join(self.project_path, relative_artifact))
                try:
                    binding = validate_artifact(
                        self.project_path, source_entry, artifact_path, source_root=source_root
                    )
                except RuntimeArtifactError as exc:
                    raise RuntimeError(f"Library artifact selection failed: {exc}") from exc
                artifact_name = relative_artifact.replace("\\", "/")
                destination = os.path.join(data_dir, "Library", "Artifacts", *artifact_name.split("/")[2:])
                os.makedirs(os.path.dirname(destination), exist_ok=True)
                if artifact_name not in copied:
                    if self._runtime_platform == "web" and asset_type == "particlegraph":
                        ParticleArtifactRegistry.stage_web_artifact(artifact_path, destination)
                    else:
                        shutil.copy2(artifact_path, destination)
                    copied.add(artifact_name)
                self._runtime_artifact_source_paths.add(source_relative.casefold())
                binding["source_path"] = source_relative
                binding["runtime_path"] = f"Library/Artifacts/{artifact_name.split('/', 2)[-1]}" if artifact_name.startswith("Library/Artifacts/") else artifact_name
                binding["dependencies"] = []
                for dependency_guid in sorted(entry.get("dependencies", [])):
                    dependency = by_guid.get(str(dependency_guid))
                    if dependency is None:
                        raise RuntimeError(f"Library artifact dependency GUID is missing: {dependency_guid}")
                    dependency_path = str(dependency.get("artifact_path", "")).replace("\\", "/")
                    if dependency_path:
                        binding["dependencies"].append(
                            runtime_artifact_id("Content.inxpkg", dependency_path)
                        )
                self._runtime_artifact_bindings[f"Library/Artifacts/{artifact_name.split('/', 2)[-1]}"] = binding

            if asset_type == "mesh":
                skin_relative = f"Library/Artifacts/SkinnedMesh/{guid}.inxskin"
                skin_path = resolved_path(os.path.join(self.project_path, skin_relative))
                if os.path.isfile(skin_path):
                    skin_binding = validate_artifact(
                        self.project_path, source_entry, skin_path, source_root=source_root
                    )
                    destination = os.path.join(data_dir, "Library", "Artifacts", "SkinnedMesh", f"{guid}.inxskin")
                    os.makedirs(os.path.dirname(destination), exist_ok=True)
                    shutil.copy2(skin_path, destination)
                    skin_binding["source_path"] = source_relative
                    skin_binding["runtime_path"] = skin_relative
                    skin_binding["dependencies"] = list(binding.get("dependencies", [])) if binding else []
                    self._runtime_artifact_bindings[skin_relative] = skin_binding

    def _stage_library_runtime_documents(self, data_dir: str) -> None:
        """Cook remaining runtime-ready project payloads into Library.

        Known documents use their cooked codecs; audio and unknown files stay
        byte-for-byte unchanged. Every product is GUID-addressed. This is separate
        from importer-produced texture, mesh and particle artifacts.
        """

        assets_root = resolved_path(os.path.join(self.project_path, "Assets"))
        packages_root = resolved_path(os.path.join(self.project_path, "Packages"))
        staged_plugin_guids = {
            str(guid).casefold()
            for guid in getattr(self, "_staged_player_plugin_guids", set())
        }
        compiled_guids = {
            str(binding.get("source_guid", ""))
            for binding in self._runtime_artifact_bindings.values()
            if isinstance(binding, dict) and binding.get("source_guid")
        }

        # Only emit new payloads for a Player that advertises the decoder.
        packed_timelines = False
        if getattr(self, "_runtime_platform", "") in ("windows", "linux"):
            manifest = Path(self.player_runtime_root, "Player.inxmanifest")
            if manifest.is_file():
                packed_timelines = json.loads(manifest.read_text(encoding="utf-8")).get("packed_timeline_version") == 1

        def prefab_path_for_guid(prefab_guid):
            entry = self._cooked_asset_entries.get(prefab_guid)
            if entry is None:
                raise RuntimeError(f"Prefab source is outside the build catalog: {prefab_guid}")
            return os.path.join(data_dir, *relative_path(
                self._library_source_entry_path(entry), self.project_path, resolve=False
            ).split("/"))

        for guid, entry in sorted(
            getattr(self, "_cooked_asset_entries", {}).items()
        ):
            guid = str(guid)
            if guid in compiled_guids:
                continue
            if any(part in guid for part in ("/", "\\")) or guid in {".", ".."}:
                raise RuntimeError(f"Player asset GUID is not path-safe: {guid!r}")

            source_path = self._library_source_entry_path(entry)
            is_project_asset = is_lexical_path_within(
                source_path, assets_root, allow_root=False
            )
            is_package_asset = (
                guid.casefold() in staged_plugin_guids
                and is_lexical_path_within(source_path, packages_root, allow_root=False)
            )
            if not is_project_asset and not is_package_asset:
                continue
            metadata = entry.get("metadata", {}).get("metadata", {})
            imported_document = metadata.get("import_document", {}).get("value")
            suffix = (metadata["file_extension"]["value"] if imported_document is not None
                      else source_extension(source_path)).casefold()
            if suffix == ".py":
                # User scripts are compiled after data staging.
                continue

            source_relative = relative_path(
                source_path, self.project_path, resolve=False
            )
            staged_source = os.path.join(data_dir, *source_relative.split("/"))
            logical_type = logical_type_for_path("imported" + suffix if imported_document is not None else source_relative)
            payload_kind = payload_kind_for(logical_type)
            if logical_type == "data_asset":
                artifact_directory = "Data"
            elif payload_kind == "serialized_runtime_document":
                artifact_directory = "Document"
            elif logical_type == "audio":
                artifact_directory = "Audio"
            elif payload_kind == "direct_runtime_asset":
                artifact_directory = "Blob"
            else:
                continue

            # GPU source modules retain their relative namespace inside the
            # cooked tree so imports and shader.ref paths work after relocation.
            # RuntimeAssetRecords still owns their GUID identity. Editor and
            # Player use the same reader and resident Slang compiler.
            artifact_suffix = ".inxasset" if logical_type == "data_asset" else suffix
            if packed_timelines and suffix == ".animtimeline":
                artifact_suffix = ".inxtl"
            elif suffix in RUNTIME_BINARY_DOCUMENT_SUFFIXES:
                artifact_suffix = ".inxdoc"
            artifact_name = source_relative if is_gpu_source(source_relative) else f"{guid}{artifact_suffix}"
            runtime_path = f"Library/Artifacts/{artifact_directory}/{artifact_name}"
            destination = os.path.join(data_dir, *runtime_path.split("/"))
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            mesh_dependencies = []
            if artifact_suffix == ".inxtl":
                from infernux.core.animation_timeline import encode_timeline

                # Transform tracks have no path references. Validate and cook
                # directly without writing and reading an intermediate JSON file.
                source = imported_document if imported_document is not None else Path(staged_source).read_bytes()
                Path(destination).write_bytes(encode_timeline(json.loads(source)))
            elif imported_document is not None and suffix != ".scene":
                # Importer-owned documents are already immutable source products,
                # not files under the Project tree. Cook the same loader format.
                if suffix not in RUNTIME_JSON_DOCUMENT_SUFFIXES:
                    raise RuntimeError(f"Unsupported imported document format: {suffix}")
                write_json_atomic(destination, json.loads(imported_document))
            elif logical_type == "audio":
                # Preserve the original codec and bytes. RuntimeAssetRecords
                # carries load_type/force_mono; the decoder applies them on load.
                shutil.copy2(staged_source, destination)
            elif logical_type == "data_asset":
                from infernux.core.data_asset import encode_data_asset_artifact

                with open(staged_source, "r", encoding="utf-8") as source_stream:
                    data_asset_document = json.load(source_stream)
                Path(destination).write_bytes(
                    encode_data_asset_artifact(data_asset_document)
                )
            elif suffix in (".scene", ".prefab"):
                from infernux.engine.prefab_manager import _read_resolved_prefab_document
                from infernux.engine.prefab_overrides import resolve_scene_prefab_documents

                def load_prefab_source(prefab_guid):
                    return _read_resolved_prefab_document(
                        prefab_path_for_guid(prefab_guid), path_for_guid=prefab_path_for_guid,
                    )["root_object"]

                if suffix == ".scene":
                    from infernux.engine.scene_authoring import (
                        decode_scene_document,
                        encode_runtime_scene_artifact,
                    )
                    if imported_document is not None:
                        authored = json.loads(imported_document)
                    else:
                        with open(staged_source, "r", encoding="utf-8") as source_stream:
                            authored = json.load(source_stream)
                    scene_document = decode_scene_document(authored)
                    cooked = encode_runtime_scene_artifact(
                        resolve_scene_prefab_documents(
                            scene_document, load_prefab_source,
                            allocate_authoring_identities=False,
                        )
                    )
                else:
                    cooked = _read_resolved_prefab_document(staged_source, path_for_guid=prefab_path_for_guid)
                    # A Player consumes the resolved tree, not editor inheritance
                    # snapshots or an independent Variant runtime.
                    cooked.pop("variant", None)
                # Flattened prefab instances may introduce geometry not owned
                # by the scene's original import manifest. Cook the resolved
                # tree with the native importer and ship every binary stream.
                from infernux.lib import _cook_scene_mesh_artifacts

                cooked, mesh_products = _cook_scene_mesh_artifacts(cooked)
                for relative, payload in mesh_products.items():
                    mesh_path = Path(data_dir, relative)
                    if not mesh_path.exists():
                        mesh_path.parent.mkdir(parents=True, exist_ok=True)
                        mesh_path.write_bytes(payload)
                    mesh_dependencies.append(runtime_artifact_id(self._CONTENT_ARCHIVE_FILENAME, relative))
                entry = copy.deepcopy(self._cooked_asset_entries[guid])
                manifest = {Path(relative).stem: Path(relative).stem for relative in mesh_products}
                entry.setdefault("metadata", {}).setdefault("metadata", {})["inline_mesh_artifacts"] = {
                    "type": "string", "value": json.dumps(manifest, sort_keys=True),
                }
                self._cooked_asset_entries[guid] = entry
                # Resolved scenes and prefab overrides can add references after import.
                references = {ref for ref, _ in _asset_refs(cooked) if ref in self._cooked_asset_entries}
                if references:
                    dependencies = references.union(entry.get("dependencies", ()))
                    self._cooked_asset_entries[guid] = dict(entry, dependencies=sorted(dependencies))
                write_json_atomic(destination, cooked)
                self._rewrite_player_document_paths(destination, suffix)
            else:
                shutil.copy2(staged_source, destination)
                # Unknown payloads (including user JSON) belong to their own
                # loaders. Never rewrite strings or interpret their layout.
                if suffix in RUNTIME_AUTHORING_DOCUMENT_SUFFIXES:
                    self._rewrite_player_document_paths(destination, suffix)

            if artifact_suffix == ".inxdoc":
                from infernux.core.asset_document import encode_asset_document

                with open(destination, "r", encoding="utf-8") as document_stream:
                    document = json.load(document_stream)
                if suffix == ".mat" and isinstance(document, dict):
                    document.pop("_shader_property_order", None)
                Path(destination).write_bytes(encode_asset_document(document))

            if suffix == ".scene":
                from infernux.lib import _Infernux as native

                # Prefab resolution and portable-path rewriting are complete.
                # Preserve the scene JSON contract while removing authoring
                # whitespace; the index is bound to these final shipped bytes.
                payload, reference_index = native._cook_scene_document_artifact(Path(destination).read_bytes())
                Path(destination).write_bytes(payload)
                entry = self._cooked_asset_entries[guid]
                entry.setdefault("metadata", {}).setdefault("metadata", {})["scene_resource_references"] = {
                    "type": "string", "value": reference_index,
                }

            source_state = entry.get("source", {})
            document_fingerprint = {
                "size": int(source_state.get("size", 0)),
                "modified_ns": int(source_state.get("modified_ns", 0)),
                "content_hash": str(entry.get("content_hash", "")),
            }
            binding = {
                "source_guid": guid,
                "source_path": source_relative,
                "source_fingerprint": document_fingerprint,
                "artifact_path": runtime_path,
                "artifact_source_hash": str(entry.get("content_hash", "")),
                "dependencies": mesh_dependencies,
            }
            self._runtime_artifact_bindings[runtime_path] = binding
            self._runtime_artifact_source_paths.add(source_relative.casefold())

    def _write_particle_runtime_index(self, data_dir: str) -> None:
        """Publish GUID lookup records for every cooked ParticleGraph."""
        references = self._collect_reachable_particle_artifacts()
        if not references:
            return

        destination_root = os.path.join(
            data_dir, "Library", "Artifacts", "Particle"
        )

        # With the current AssetIndex, _stage_library_runtime_artifacts is the
        # only authority allowed to select and validate a Particle artifact.
        # This method only preserves the runtime lookup index; it must never
        # copy a stale file around that validation path.
        for item in references:
            relative = self._particle_artifact_relative(item["guid"])
            destination = os.path.join(destination_root, os.path.basename(relative))
            if not os.path.isfile(destination):
                raise RuntimeError(
                    "Reachable ParticleGraph was not staged from its current "
                    f"Library artifact: {destination}"
                )
        if references:
            os.makedirs(destination_root, exist_ok=True)
            index_path = os.path.join(
                destination_root, self._PARTICLE_RUNTIME_INDEX_FILENAME
            )
            payload = {
                "$schema": "infernux.particle_runtime_index",
                "entries": references,
            }
            write_json_atomic(index_path, payload)

    def _collect_reachable_particle_artifacts(self) -> list[dict[str, str]]:
        references: set[tuple[str, str]] = set()
        for scene_guid in self._build_scene_guids():
            scene_path = self._resolve_build_scene_guid(scene_guid)
            try:
                with open(scene_path, "r", encoding="utf-8") as stream:
                    scene = json.load(stream)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Build scene is not valid current JSON: {scene_path}"
                ) from exc
            self._collect_particle_asset_references(scene, references)

        # Reuse the same AssetIndex closure as content/artifact staging so a
        # ParticleGraph declared only through an Additional Cook Root also
        # receives a runtime lookup entry.
        live_index_path = os.path.join(
            self.project_path, "Library", "AssetIndex.json"
        )
        if (
            self._asset_index_entries_snapshot is None
            and not os.path.isfile(live_index_path)
        ):
            if references:
                raise RuntimeError(
                    "Player build requires the current Library/AssetIndex.json "
                    "before selecting runtime artifacts"
                )
            return []
        try:
            selected_entries = getattr(self, "_cooked_asset_entries", None)
            if selected_entries is None:
                indexed_entries = self._asset_index_entries()
                selected_entries = self._collect_library_asset_entries(indexed_entries)
        except RuntimeArtifactError as exc:
            raise RuntimeError(f"Particle runtime cook failed: {exc}") from exc
        for entry in selected_entries.values():
            if logical_asset_type(entry) != "particlegraph":
                continue
            source_path = self._library_source_entry_path(entry)
            references.add(
                (
                    str(entry.get("guid", "")),
                    relative_path(source_path, self.project_path).replace("\\", "/"),
                )
            )

        entries: list[dict[str, str]] = []
        guid_index = self._build_asset_guid_index() if references else {}
        for guid in sorted({reference_guid for reference_guid, _ in references}):
            source_path = guid_index.get(guid)
            if source_path is None:
                raise RuntimeError(
                    "Build scene references a ParticleGraph GUID that is absent from "
                    f"the current Library/AssetIndex.json: {guid!r}"
                )
            path_hint = relative_path(source_path, self.project_path).replace("\\", "/")
            entries.append(
                {
                    "guid": guid,
                    "path_hint": path_hint,
                    "stable_id": self._particle_source_stable_id(source_path),
                }
            )
        return entries

    def _particle_artifact_relative(self, guid: str) -> str:
        from infernux.particle.artifact import particle_artifact_filename

        identity = str(guid or "").strip()
        if not identity:
            raise RuntimeError("Particle artifact lookup requires a non-empty GUID")
        return f"Library/Artifacts/Particle/{particle_artifact_filename(identity)}"

    @classmethod
    def _collect_particle_asset_references(
        cls,
        value,
        references: set[tuple[str, str]],
    ) -> None:
        if type(value) is dict:
            if (
                value.get("$type") == "asset_ref"
                and value.get("asset_type") == "ParticleGraph"
            ):
                guid = value.get("guid", "")
                path_hint = value.get("path_hint", "")
                if type(guid) is str and guid.strip():
                    references.add((guid.strip(), path_hint if type(path_hint) is str else ""))
            for nested in value.values():
                cls._collect_particle_asset_references(nested, references)
        elif type(value) is list:
            for nested in value:
                cls._collect_particle_asset_references(nested, references)

    def _build_asset_guid_index(self) -> dict[str, str]:
        try:
            entries = self._asset_index_entries()
        except RuntimeArtifactError as exc:
            raise RuntimeError(f"Player GUID lookup failed: {exc}") from exc
        return {
            str(entry["guid"]): self._library_source_entry_path(entry)
            for entry in entries
        }

    def _asset_source_for_guid(self, guid: str, owner: str) -> str:
        source = self._build_asset_guid_index().get(str(guid).strip(), "")
        if not source:
            raise ValueError(f"{owner} GUID is absent from the current AssetIndex: {guid}")
        assets_root = os.path.join(self.project_path, "Assets")
        if not is_path_within(source, assets_root, allow_root=False):
            raise ValueError(f"{owner} must reference an asset under Assets: {guid}")
        if not os.path.isfile(source):
            raise FileNotFoundError(f"{owner} source is missing for GUID {guid}: {source}")
        return source

    @staticmethod
    def _particle_source_stable_id(source_path: str) -> str:
        lower = source_path.lower()
        if not lower.endswith(".particlegraph"):
            raise RuntimeError(
                "Player builds only accept saved ParticleGraph sources; "
                f"ParticleScript is Preview/Future: {source_path}"
            )
        try:
            with open(source_path, "r", encoding="utf-8") as stream:
                stable_id = json.load(stream).get("stable_id", "")
        except (OSError, AttributeError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"ParticleGraph source is not valid current JSON: {source_path}"
            ) from exc

        if type(stable_id) is not str or not stable_id.strip():
            raise RuntimeError(
                f"Particle source must declare a non-empty stable_id: {source_path}"
            )
        return stable_id

    @classmethod
    def _is_particle_authoring_payload(cls, relative: str) -> bool:
        lower = relative.casefold()
        if lower.endswith(cls._PLAYER_EXCLUDED_PARTICLE_AUTHORING_SUFFIXES):
            return True
        filename = lower.rsplit("/", 1)[-1]
        return bool(
            re.fullmatch(
                r".+\.particle\.[a-z0-9_-]+(?:\.opt-\d+)?\.pyc(?:\.meta)?",
                filename,
            )
        )

    def _copy_particle_data_interface_artifacts(self, data_dir: str) -> None:
        """Copy the imported payloads referenced by sampled particle interfaces."""
        particle_root = os.path.join(data_dir, "Library", "Artifacts", "Particle")
        if not os.path.isdir(particle_root):
            return

        dependencies: set[tuple[str, str]] = set()
        for root, _dirs, filenames in os.walk(particle_root):
            for filename in filenames:
                if not filename.endswith(".inxparticle"):
                    continue
                artifact_path = os.path.join(root, filename)
                try:
                    with open(artifact_path, "r", encoding="utf-8") as artifact_file:
                        artifact = json.load(artifact_file)
                    for emitter in artifact["kernel_ir"]["emitters"]:
                        interfaces = {
                            item["stable_id"]: item
                            for item in emitter["data_interfaces"]
                            if type(item) is dict and type(item.get("stable_id")) is str
                        }
                        sampled = set()
                        for stage_name in ("init", "update", "rendering"):
                            for instruction in emitter[stage_name]["instructions"]:
                                if instruction.get("opcode") not in {
                                    "sample_vector_field",
                                    "collide_sdf_position",
                                    "collide_sdf_velocity",
                                }:
                                    continue
                                immediates = dict(instruction.get("immediates", ()))
                                sampled.add(immediates.get("interface"))
                        for stable_id in sampled:
                            interface = interfaces.get(stable_id)
                            if interface is None:
                                raise RuntimeError(
                                    f"Particle artifact {filename!r} references missing Data Interface {stable_id!r}"
                                )
                            if interface.get("kind") == "vector_field":
                                reference = interface.get("texture")
                                kind, extension = "Texture", ".inxtex"
                            elif interface.get("kind") == "sdf_volume":
                                reference = interface.get("texture")
                                kind, extension = "Texture", ".inxtex"
                            else:
                                continue
                            guid = reference.get("guid") if type(reference) is dict else ""
                            if type(guid) is not str or not guid:
                                raise RuntimeError(
                                    f"Particle Data Interface {stable_id!r} must reference an imported asset GUID before building"
                                )
                            dependencies.add((kind, guid + extension))
                except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise RuntimeError(
                        f"Particle artifact is not a valid current build input: {artifact_path}"
                    ) from exc

        for kind, filename in sorted(dependencies):
            source = os.path.join(
                self.project_path, "Library", "Artifacts", kind, filename
            )
            if not os.path.isfile(source):
                raise RuntimeError(
                    f"Particle build dependency is missing: Library/Artifacts/{kind}/{filename}"
                )
            destination = os.path.join(
                data_dir, "Library", "Artifacts", kind, filename
            )
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copy2(source, destination)
            guid = filename.rsplit(".", 1)[0]
            try:
                indexed = {
                    str(item["guid"]): item
                    for item in self._asset_index_entries()
                }.get(guid)
                if indexed is None:
                    raise RuntimeError(
                        f"Particle Data Interface artifact has no AssetIndex source: {kind}/{filename}"
                    )
                binding = validate_artifact(self.project_path, indexed, source)
            except RuntimeArtifactError as exc:
                raise RuntimeError(
                    f"Particle Data Interface artifact is stale: {kind}/{filename}: {exc}"
                ) from exc
            binding["runtime_path"] = f"Library/Artifacts/{kind}/{filename}"
            binding["dependencies"] = []
            self._runtime_artifact_bindings[binding["runtime_path"]] = binding
            self._runtime_artifact_source_paths.add(
                str(binding["source_path"]).replace("\\", "/").casefold()
            )

    def _write_runtime_asset_records(
        self,
        final_dir: str,
        *,
        package_builtin_resources: bool = False,
    ) -> None:
        """Persist cooked GUID identity without shipping editor sidecars."""

        data_dir = os.path.join(final_dir, "Data")
        assets_root = resolved_path(os.path.join(self.project_path, "Assets"))
        packages_root = resolved_path(os.path.join(self.project_path, "Packages"))
        builtin_roots = self._builtin_resource_roots()
        staged_plugin_guids = {
            str(guid).casefold()
            for guid in getattr(self, "_staged_player_plugin_guids", set())
        }
        project_prefix = portable_path(resolved_path(self.project_path)).rstrip("/") + "/"

        def portable_metadata(value):
            if isinstance(value, dict):
                return {key: portable_metadata(item) for key, item in value.items()}
            if isinstance(value, list):
                return [portable_metadata(item) for item in value]
            if isinstance(value, str):
                normalized = portable_path(value)
                if normalized.casefold().startswith(project_prefix.casefold()):
                    return normalized[len(project_prefix):]
            return value

        cooked_entries = getattr(self, "_cooked_asset_entries", {})
        compiled_bindings_by_guid: dict[str, list[tuple[str, dict[str, object]]]] = {}
        for runtime_path, binding in getattr(
            self, "_runtime_artifact_bindings", {}
        ).items():
            if not isinstance(binding, dict):
                continue
            source_guid = str(binding.get("source_guid", ""))
            if not source_guid:
                continue
            compiled_bindings_by_guid.setdefault(source_guid, []).append(
                (str(runtime_path).replace("\\", "/"), binding)
            )

        staged: list[dict[str, object]] = []
        primary_artifact_by_guid: dict[str, str] = {}
        for guid, entry in sorted(cooked_entries.items()):
            source_path = self._library_source_entry_path(entry)
            is_project_asset = is_lexical_path_within(
                source_path, assets_root, allow_root=False
            )
            is_package_asset = (
                str(guid).casefold() in staged_plugin_guids
                and is_lexical_path_within(source_path, packages_root, allow_root=False)
            )
            builtin_relative = (
                self._builtin_resource_relative_path(source_path, roots=builtin_roots)
                if bool(entry.get("read_only", False))
                else ""
            )
            is_builtin_resource = bool(builtin_relative)
            if not is_project_asset and not is_package_asset and not is_builtin_resource:
                continue
            runtime_path = (
                relative_path(source_path, self.project_path, resolve=False)
                if is_project_asset or is_package_asset
                else f"Library/Resources/{builtin_relative}"
            )
            if is_host_python_source(runtime_path):
                runtime_path += "c"
            compiled_bindings = sorted(
                compiled_bindings_by_guid.get(str(guid), []),
                key=lambda item: item[0],
            )
            payloads = [
                {
                    "package": self._CONTENT_ARCHIVE_FILENAME,
                    "runtime_path": path,
                }
                for path, _binding in compiled_bindings
            ]
            if not payloads and is_builtin_resource:
                payloads = [
                    {
                        "package": (
                            self._CONTENT_ARCHIVE_FILENAME
                            if package_builtin_resources
                            else self._RUNTIME_ARCHIVE_FILENAME
                        ),
                        "runtime_path": f"infernux/resources/{builtin_relative}",
                    }
                ]
            elif not payloads:
                payloads = [
                    {
                        "package": self._CONTENT_ARCHIVE_FILENAME,
                        "runtime_path": runtime_path,
                    }
                ]
            artifact_ids = [
                runtime_artifact_id(payload["package"], payload["runtime_path"])
                for payload in payloads
            ]
            pass_through_reason = (
                ""
                if compiled_bindings
                else self._runtime_artifact_reason(runtime_path)
            )
            primary_artifact_by_guid[str(guid)] = artifact_ids[0]

            metadata = portable_metadata(entry.get("metadata", {}))
            metadata_entries = metadata.get("metadata") if isinstance(metadata, dict) else None
            if not isinstance(metadata_entries, dict) or not metadata_entries:
                raise RuntimeError(
                    "Player asset metadata was not compiled into the current AssetIndex: "
                    f"guid={guid}, path={runtime_path}. Refusing to discard the .meta sidecar."
                )
            # Owned resources already have individual cooked identities and
            # payloads. The editor's source tables contain nested author paths
            # and must not duplicate that authoring metadata in the Player.
            for authoring_table in ("model_textures", "model_animations", "model_animation_identities", "import_document"):
                metadata_entries.pop(authoring_table, None)
            file_path = metadata_entries.get("file_path")
            if isinstance(file_path, dict):
                file_path["value"] = runtime_path
            source_state = entry.get("source", {})
            source_fingerprint = {
                "size": int(source_state.get("size", 0)),
                "modified_ns": int(source_state.get("modified_ns", 0)),
                "content_hash": str(entry.get("content_hash", "")),
            }
            staged.append(
                {
                    "guid": str(guid),
                    "runtime_path": runtime_path,
                    "resource_type": int(entry.get("resource_type", 0)),
                    "artifact_path": str(entry.get("artifact_path", "")).replace("\\", "/"),
                    "dependency_guids": sorted(
                        str(item) for item in entry.get("dependencies", [])
                    ),
                    "runtime_artifact_ids": artifact_ids,
                    "primary_runtime_artifact_id": artifact_ids[0],
                    "runtime_artifact_reason": pass_through_reason,
                    "runtime_artifacts": [
                        dict(payload, runtime_artifact_id=artifact_id)
                        for payload, artifact_id in zip(payloads, artifact_ids)
                    ],
                    "source_fingerprint": source_fingerprint,
                    "metadata": metadata,
                    "_payloads": payloads,
                    "_compiled_bindings": compiled_bindings,
                }
            )

        records: list[dict[str, object]] = []
        identity_bindings: dict[str, dict[str, object]] = {}
        for staged_record in staged:
            dependency_guids = staged_record.pop("dependency_guids")
            payloads = staged_record.pop("_payloads")
            compiled_bindings = staged_record.pop("_compiled_bindings")
            dependency_ids = sorted(
                {
                    primary_artifact_by_guid[dependency_guid]
                    for dependency_guid in dependency_guids
                    if dependency_guid in primary_artifact_by_guid
                }
                | {dependency for _, binding in compiled_bindings
                   for dependency in binding.get("dependencies", ())}
            )
            missing_dependencies = sorted(
                dependency_guid
                for dependency_guid in dependency_guids
                if dependency_guid not in primary_artifact_by_guid
            )
            if missing_dependencies:
                raise RuntimeError(
                    "Player runtime asset dependency is outside the cooked closure: "
                    f"guid={staged_record['guid']}, missing={missing_dependencies}"
                )
            staged_record["dependencies"] = dependency_ids
            records.append(staged_record)

            base_binding = {
                "source_guid": staged_record["guid"],
                "source_path": staged_record["runtime_path"],
                "source_fingerprint": staged_record["source_fingerprint"],
                "dependencies": dependency_ids,
            }
            reason = str(staged_record.get("runtime_artifact_reason", ""))
            if reason:
                base_binding["runtime_artifact_reason"] = reason
            compiled_by_path = dict(compiled_bindings)
            for payload in payloads:
                payload_path = str(payload["runtime_path"])
                binding = dict(compiled_by_path.get(payload_path, base_binding))
                binding["source_guid"] = staged_record["guid"]
                binding["source_path"] = staged_record["runtime_path"]
                binding["source_fingerprint"] = staged_record["source_fingerprint"]
                binding["dependencies"] = dependency_ids
                identity_bindings[payload_path] = binding

        self._runtime_asset_identity_bindings = identity_bindings

        library_dir = os.path.join(data_dir, "Library")
        os.makedirs(library_dir, exist_ok=True)
        destination = os.path.join(library_dir, self._RUNTIME_ASSET_RECORDS_FILENAME)
        write_json_atomic(
            destination,
            {
                "$schema": "infernux.runtime_asset_records",
                "entries": records,
            },
        )
