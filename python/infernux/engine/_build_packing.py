"""GameBuilder content archive packing, payload manifest and output cleanup.

Mixed into :class:`infernux.engine.game_builder.GameBuilder`; methods use its state."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from infernux.core.asset_types import MESH_EXTENSIONS
from infernux.engine._build_runtime_layout import (
    _NATIVE_PLAYER_ARCHIVE_SUFFIXES,
)
from infernux.engine.player_package_native import (
    ASSET_CATALOG_ENTRY_PATH,
    BUILD_MANIFEST_ENTRY_PATH,
    read_entry,
    read_manifest,
    write_pack_isolated,
)
from infernux.engine.path_utils import (
    is_path_within,
    path_key,
    path_fingerprint,
    relative_path,
)
from infernux.engine.filesystem import (
    remove_directory_tree,
    replace_path,
    write_json_atomic,
)
from infernux.engine.runtime_artifact_catalog import (
    RUNTIME_JSON_DOCUMENT_SUFFIXES,
    build_catalog,
    logical_type_for_path,
    payload_kind_for,
    RUNTIME_DOCUMENT_PAYLOAD_KINDS,
    runtime_artifact_reason_for,
)
from infernux.engine.player_service_graph import (
    PLAYER_MANIFEST_SCHEMA,
    RuntimeFeatureSet,
    RuntimeFlavor,
    player_runtime_contract_sections,
)
from ._build_support import _BuildCancelled, _yield_editor_thread


class BuildContentPackingMixin:
    """Pack Player content, write manifests and clean the staged output."""

    @staticmethod
    def _runtime_artifact_reason(runtime_path: str) -> str:
        """Reject an asset that failed to produce a Library artifact."""

        logical_type = logical_type_for_path(runtime_path)
        payload_kind = payload_kind_for(logical_type)
        reason = runtime_artifact_reason_for(logical_type)
        if payload_kind in RUNTIME_DOCUMENT_PAYLOAD_KINDS:
            raise RuntimeError(
                "Player source payload has no current Library artifact and direct "
                f"runtime shipping is forbidden: {runtime_path}"
                + (f" (expected reason: {reason})" if reason else "")
            )
        return ""

    @staticmethod
    def _remove_empty_directory_tree(path: str) -> None:
        """Remove only empty directories, re-checking the filesystem state."""

        if not os.path.isdir(path):
            return
        for root, _dirs, _files in os.walk(path, topdown=False):
            try:
                with os.scandir(root) as entries:
                    if next(entries, None) is not None:
                        continue
                os.rmdir(root)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                # A non-empty or concurrently used directory is retained.
                continue

    @classmethod
    def _is_retained_player_content_entry(cls, name: str) -> bool:
        """Return whether a Data-root entry must survive content packing."""

        folded = name.casefold()
        if folded in {
            cls._CONTENT_ARCHIVE_FILENAME.casefold(),
            cls._RUNTIME_ARCHIVE_FILENAME.casefold(),
            cls._PLAYER_MANIFEST_FILENAME.casefold(),
            cls._PLAYER_PACKAGE_INDEX_FILENAME.casefold(),
            cls.OUTPUT_MARKER_FILENAME.casefold(),
            "bootstrap.inxrt",
            "buildmanifest.json",
            "logs",
            "modules",
        }:
            return True
        return os.path.splitext(folded)[1] in _NATIVE_PLAYER_ARCHIVE_SUFFIXES

    @staticmethod
    def _remove_directory_tree(path: str) -> None:
        """Delete a staged directory on the build worker using literal paths."""
        remove_directory_tree(path)

    @staticmethod
    def _park_player_paths(paths: list[str], park_root: str) -> list[tuple[str, str]]:
        """Move retained leftovers out of trees that are about to be deleted."""

        os.makedirs(park_root, exist_ok=True)
        parked: list[tuple[str, str]] = []
        for index, path in enumerate(paths):
            if not os.path.lexists(path):
                continue
            destination = os.path.join(park_root, f"{index:04d}")
            replace_path(path, destination)
            parked.append((path, destination))
        return parked

    @staticmethod
    def _restore_parked_player_paths(parked: list[tuple[str, str]]) -> None:
        for original, parked_path in parked:
            if not os.path.lexists(parked_path):
                continue
            parent = os.path.dirname(original)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.path.lexists(original):
                continue
            replace_path(parked_path, original)

    def _strip_authoring_from_module_root(self, modules_root: str) -> None:
        """Keep native module archives and drop any staged authoring leftovers."""

        for root, _dirs, filenames in os.walk(modules_root):
            for filename in filenames:
                if (
                    os.path.splitext(filename)[1].casefold()
                    in _NATIVE_PLAYER_ARCHIVE_SUFFIXES
                ):
                    continue
                path = os.path.join(root, filename)
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
        self._remove_empty_directory_tree(modules_root)

    def _finalize_packed_content_sources(
        self,
        data_root: str,
        retained_paths: list[str],
        *,
        on_progress: Optional[Callable[[str, float], None]],
        cancel_event: Optional[threading.Event],
    ) -> None:
        """Remove staged authoring trees after Content.inxpkg has been written."""

        leftover_dirs: list[str] = []
        leftover_files: list[str] = []
        modules_root = ""
        with os.scandir(data_root) as entries:
            for entry in entries:
                if self._is_retained_player_content_entry(entry.name):
                    if (
                        entry.name.casefold() == "modules"
                        and entry.is_dir(follow_symlinks=False)
                    ):
                        modules_root = entry.path
                    continue
                if entry.is_dir(follow_symlinks=False) and not entry.is_symlink():
                    leftover_dirs.append(entry.path)
                else:
                    leftover_files.append(entry.path)

        leftover_dirs.sort()
        leftover_files.sort()
        park_targets = [
            path
            for path in retained_paths
            if any(
                is_path_within(path, directory, allow_root=False)
                for directory in leftover_dirs
            )
        ]
        steps = len(leftover_dirs) + (1 if leftover_files else 0)
        completed = 0
        park_root = ""
        parked: list[tuple[str, str]] = []
        try:
            if park_targets:
                park_root = os.path.join(
                    os.path.dirname(data_root),
                    f".infernux-packkeep-{os.getpid()}-{time.time_ns()}",
                )
                parked = self._park_player_paths(park_targets, park_root)
            for directory in leftover_dirs:
                completed += 1
                self._report_content_pack_progress(
                    on_progress,
                    cancel_event,
                    f"Finalizing packed project content ({os.path.basename(directory)})",
                    0.9834 + (completed / max(1, steps)) * 0.0005,
                )
                self._remove_directory_tree(directory)
            if leftover_files:
                completed += 1
                self._report_content_pack_progress(
                    on_progress,
                    cancel_event,
                    "Finalizing packed project content",
                    0.9834 + (completed / max(1, steps)) * 0.0005,
                )
                for path in leftover_files:
                    try:
                        os.remove(path)
                    except FileNotFoundError:
                        pass
            self._restore_parked_player_paths(parked)
            parked = []
        finally:
            self._restore_parked_player_paths(parked)
            if park_root:
                shutil.rmtree(park_root, ignore_errors=True)
        if modules_root:
            self._strip_authoring_from_module_root(modules_root)

    def _report_content_pack_progress(
        self,
        on_progress: Optional[Callable[[str, float], None]],
        cancel_event: Optional[threading.Event],
        message: str,
        fraction: float,
    ) -> None:
        _yield_editor_thread()
        if cancel_event is not None and cancel_event.is_set():
            raise _BuildCancelled()
        if on_progress:
            on_progress(message, fraction)

    def _write_finalize_pack(
        self,
        files: list[tuple[str, str]],
        destination: str,
        *,
        message: str,
        fraction: float,
        on_progress: Optional[Callable[[str, float], None]],
        cancel_event: Optional[threading.Event],
    ) -> dict[str, object]:
        """Write one Finalize container without monopolizing Editor Python."""

        return write_pack_isolated(
            files,
            destination,
            profile=self._player_inxpack_profile(),
            cancel_event=cancel_event,
            on_wait=lambda: self._report_content_pack_progress(
                on_progress,
                cancel_event,
                message,
                fraction,
            ),
        )

    def _pack_content_archive(
        self,
        final_dir: str,
        *,
        package_builtin_resources: bool = False,
        on_progress: Optional[Callable[[str, float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Write project data as the native Content.inxpkg container."""
        from infernux.engine.player_package_audit import (
            AUTHOR_SOURCE_SUFFIXES, _is_builtin_runtime_shader_path, _is_project_runtime_shader_path,
        )

        data_root = os.path.join(final_dir, f"{self.project_name}_Data")
        if not os.path.isdir(data_root):
            raise RuntimeError("Player Data directory is missing after layout organization")

        archive_path = os.path.join(data_root, self._CONTENT_ARCHIVE_FILENAME)
        files: list[tuple[str, str]] = []
        retained_paths: list[str] = []
        forbidden_plaintext: list[str] = []
        forbidden_direct_payloads: list[str] = []
        forbidden_model_sources: list[str] = []
        catalog_payloads: dict[str, str] = {}
        processed = 0
        last_report = 0.0
        # This cache belongs to exactly one Content.inxpkg generation.  Clear
        # it before walking the staging tree so a failed/retried build cannot
        # reuse payloads from an older package.
        self._packed_content_catalog_payloads = {}

        for root, dirs, filenames in os.walk(data_root):
            for directory in dirs:
                if directory == "Logs":
                    retained_paths.append(os.path.join(root, directory))
            dirs[:] = [directory for directory in dirs if directory != "Logs"]
            for filename in filenames:
                path = os.path.join(root, filename)
                relative = relative_path(path, data_root)
                portable_relative = relative.replace(os.sep, "/")
                if portable_relative in self._PLAYER_CONTENT_CONTROL_RELATIVE_PATHS:
                    continue
                source_paths = getattr(self, "_runtime_artifact_source_paths", set())
                if portable_relative.casefold() in source_paths:
                    continue
                if (
                    os.path.splitext(portable_relative)[1].casefold()
                    in _NATIVE_PLAYER_ARCHIVE_SUFFIXES
                ):
                    retained_paths.append(path)
                    continue
                if self._is_player_editor_path(portable_relative):
                    continue
                if self._is_particle_authoring_payload(relative):
                    continue
                suffix = os.path.splitext(filename)[1].lower()
                if suffix in MESH_EXTENSIONS:
                    forbidden_model_sources.append(relative)
                if suffix == ".meta":
                    continue
                packed_runtime_shader = _is_project_runtime_shader_path(portable_relative)
                packed_builtin_shader = package_builtin_resources and _is_builtin_runtime_shader_path(portable_relative)
                if suffix in AUTHOR_SOURCE_SUFFIXES and not (packed_runtime_shader or packed_builtin_shader):
                    forbidden_plaintext.append(relative)
                logical_type = logical_type_for_path(portable_relative)
                if payload_kind_for(logical_type) in RUNTIME_DOCUMENT_PAYLOAD_KINDS:
                    forbidden_direct_payloads.append(relative)
                self._rewrite_player_document_paths(path, suffix)
                if suffix == ".inxparticle":
                    from infernux.particle.player_archive import cook_particle_archive

                    staged = Path(path)
                    staged.write_bytes(cook_particle_archive(staged.read_bytes()))
                if self._runtime_catalog_payload_required(portable_relative):
                    catalog_payloads[portable_relative] = path
                files.append((relative, path))
                processed += 1
                _yield_editor_thread()
                now = time.perf_counter()
                if processed == 1 or now - last_report >= 0.05:
                    last_report = now
                    self._report_content_pack_progress(
                        on_progress,
                        cancel_event,
                        f"Packing project content ({processed} files)",
                        min(0.9828, 0.981 + processed * 1e-6),
                    )

        if forbidden_plaintext:
            raise RuntimeError(
                "Player content contains authoring/source files that must be "
                "compiled into Library artifacts first: "
                + ", ".join(sorted(forbidden_plaintext)[:12])
            )
        if forbidden_model_sources:
            raise RuntimeError(
                "Player content contains raw model sources; cook them into "
                "Library mesh artifacts before packing: "
                + ", ".join(sorted(forbidden_model_sources)[:12])
            )
        if forbidden_direct_payloads:
            raise RuntimeError(
                "Player content contains direct or serialized runtime payloads; "
                "cook them into Library artifacts before packing: "
                + ", ".join(sorted(forbidden_direct_payloads)[:12])
            )
        if not files:
            raise RuntimeError("Player Content.inxpkg would be empty")

        self._report_content_pack_progress(
            on_progress,
            cancel_event,
            "Compressing project content",
            0.9829,
        )
        self._write_finalize_pack(
            files,
            archive_path,
            message="Compressing project content",
            fraction=0.9829,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        self._packed_content_catalog_payloads = {
            entry_path: Path(source).read_bytes()
            for entry_path, source in catalog_payloads.items()
        }
        self._report_content_pack_progress(
            on_progress,
            cancel_event,
            "Finalizing packed project content",
            0.9834,
        )
        self._finalize_packed_content_sources(
            data_root,
            retained_paths,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    def _rewrite_player_document_paths(self, path: str, suffix: str) -> None:
        """Make project-owned absolute references portable in the build copy."""

        if suffix not in self._PLAYER_PORTABLE_DOCUMENT_SUFFIXES:
            return
        try:
            with open(path, "r", encoding="utf-8") as source:
                document = json.load(source)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return

        changed = False

        # Prefab history is editor-only, not a runtime dependency or payload.
        # Traverse actual ObjectGraphs, never similarly named author data fields.
        if suffix in {".scene", ".prefab"} and isinstance(document, dict):
            nodes = list(document.get("objects", [])) if suffix == ".scene" else [document.get("root_object")]
            while nodes:
                node = nodes.pop()
                if not isinstance(node, dict):
                    continue
                if "prefab_source" in node:
                    del node["prefab_source"]
                    changed = True
                nodes.extend(node.get("children", []))

        def portable_asset_hint(value: str) -> str:
            normalized = value.replace("\\", "/")
            lowered = normalized.casefold()
            if lowered.startswith("assets/"):
                return "Assets/" + normalized[len("assets/") :]
            marker = "/assets/"
            marker_index = lowered.find(marker)
            if marker_index >= 0:
                return "Assets/" + normalized[marker_index + len(marker) :]
            if not (
                os.path.isabs(value)
                or re.match(r"^[A-Za-z]:[\\/]", value)
            ):
                return normalized
            return ""

        def rewrite_reference_hint(value):
            nonlocal changed
            hint = value.get("path_hint")
            if isinstance(hint, str):
                portable = portable_asset_hint(hint)
                if portable != hint:
                    value["path_hint"] = portable
                    changed = True

        def rewrite(value):
            if isinstance(value, dict):
                result = {key: rewrite(item) for key, item in value.items()}
                if value.get("$type") == "asset_ref":
                    rewrite_reference_hint(result)
                return result
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            # User string fields are payload, not engine resource references.
            # Managed references have already been authored as GUIDs. Rewriting
            # arbitrary strings changes gameplay between Editor and Player.
            return value

        rewritten = rewrite(document)
        _yield_editor_thread()
        if not changed:
            return
        write_json_atomic(path, rewritten, indent=None)

    def _write_payload_manifest(
        self,
        final_dir: str,
        *,
        platform_host: Optional[dict[str, object]] = None,
        include_runtime_archive: bool = True,
    ) -> None:
        """Write the deterministic runtime catalog and bootstrap manifest.

        The package TOCs are the source of truth after authoring files have
        been packed.  The catalog therefore never depends on an editor path
        or on filesystem traversal order.  This is deliberately not a Player
        finished package scan: it only records the package table of contents
        already produced by the packer.
        """

        data_root = os.path.join(final_dir, f"{self.project_name}_Data")
        stale_marker = os.path.join(final_dir, "_infernux_runtime_pack.json")
        try:
            os.remove(stale_marker)
        except FileNotFoundError:
            pass

        package_paths = []
        if include_runtime_archive:
            package_paths.append(
                os.path.join(data_root, self._RUNTIME_ARCHIVE_FILENAME)
            )
        package_paths.append(os.path.join(data_root, self._CONTENT_ARCHIVE_FILENAME))
        parallel_path = os.path.join(
            data_root, "Modules", self._PARALLEL_ARCHIVE_FILENAME
        )
        if os.path.isfile(parallel_path):
            package_paths.append(parallel_path)

        packages: list[dict[str, object]] = []
        catalog_packages: list[dict[str, object]] = []
        package_entries: list[dict[str, object]] = []
        for package_path in package_paths:
            if not os.path.isfile(package_path):
                raise RuntimeError(
                    f"Runtime asset catalog required native package is missing: "
                    f"{package_path}"
                )
            try:
                package_manifest = read_manifest(package_path)
                package_relative = relative_path(package_path, final_dir)
                package_record = {
                    "path": package_relative,
                    "archive_sha256": package_manifest["archive_sha256"],
                    "archive_bytes": package_manifest["archive_bytes"],
                    "file_count": package_manifest["file_count"],
                    "raw_bytes": package_manifest["raw_bytes"],
                    "stored_bytes": package_manifest["stored_bytes"],
                    "codec": package_manifest["codec"],
                }
                catalog_packages.append(
                    {
                        key: value
                        for key, value in package_record.items()
                        if key != "archive_sha256"
                    }
                )
                for entry in package_manifest.get("files", []):
                    entry_path = str(entry["path"]).replace("\\", "/")
                    logical_type = logical_type_for_path(entry_path)
                    payload_kind_for(logical_type)
                    package_entry = {
                        "package": package_relative,
                        "runtime_path": entry_path,
                        "bytes": entry["raw_bytes"],
                    }
                    if self._runtime_catalog_payload_required(entry_path):
                        # Payload is optional catalog input used only for
                        # dependency discovery. Cooked document artifacts are
                        # JSON too; binary artifacts, bytecode, shaders and
                        # NumPy payloads remain unopened.
                        cached_payload = None
                        if os.path.basename(package_path) == self._CONTENT_ARCHIVE_FILENAME:
                            cached_payload = getattr(
                                self, "_packed_content_catalog_payloads", {}
                            ).get(entry_path)
                        if cached_payload is not None:
                            package_entry["payload"] = cached_payload
                        else:
                            package_entry["payload"] = read_entry(
                                package_path,
                                entry_path,
                            )
                    binding = getattr(
                        self, "_runtime_asset_identity_bindings", {}
                    ).get(entry_path)
                    if binding is None:
                        binding = getattr(
                            self, "_runtime_artifact_bindings", {}
                        ).get(entry_path)
                    if binding is not None:
                        package_entry["asset_binding"] = binding
                    package_entries.append(package_entry)
            except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Runtime asset catalog cannot validate {package_path}: {exc}"
                ) from exc
            packages.append(package_record)

        if platform_host is None:
            executable_name = (
                f"{self.project_name}.exe"
                if sys.platform == "win32"
                else self.project_name
            )
            executable = os.path.join(final_dir, executable_name)
            if not os.path.isfile(executable):
                raise RuntimeError(f"Player executable is missing: {executable}")
            player_host = {
                "executable": relative_path(executable, final_dir),
                "identity": "nuitka-player-host",
            }
            product_layout = "single_executable_native_packages"
            entry_point = os.path.basename(executable)
        else:
            player_host = json.loads(
                json.dumps(platform_host, ensure_ascii=False, sort_keys=True)
            )
            identity = str(player_host.get("identity", "")).strip()
            entry_point = str(player_host.get("entry_point", "")).strip()
            if not identity or not entry_point:
                raise ValueError(
                    "Platform Player host requires non-empty identity and entry_point"
                )
            product_layout = "platform_native_packages"
        proven_residual_assets = self._residual_direct_runtime_assets(package_entries)
        if proven_residual_assets:
            raise RuntimeError(
                "Player Content contains direct or serialized runtime payloads; "
                "all such assets must be converted to Library artifacts: "
                + ", ".join(proven_residual_assets)
            )
        catalog = build_catalog(
            package_entries,
            player_host=player_host,
            package_records=catalog_packages,
        )
        catalog_archive_path = os.path.join(
            data_root, self._ASSET_CATALOG_ARCHIVE_FILENAME
        )
        build_manifest_path = os.path.join(data_root, "BuildManifest.json")
        if not os.path.isfile(build_manifest_path):
            raise RuntimeError("Player build manifest is missing before catalog packing")
        catalog_source = os.path.join(
            data_root,
            f".RuntimeAssetCatalog.{os.getpid()}.{time.time_ns()}.json",
        )
        try:
            write_json_atomic(catalog_source, catalog)
            self._write_finalize_pack(
                (
                    (ASSET_CATALOG_ENTRY_PATH, catalog_source),
                    (BUILD_MANIFEST_ENTRY_PATH, build_manifest_path),
                ),
                catalog_archive_path,
                message="Packing Player asset catalog",
                fraction=0.9845,
                on_progress=None,
                cancel_event=None,
            )
        finally:
            try:
                os.remove(catalog_source)
            except FileNotFoundError:
                pass

        # The build presentation contract is a Player input, not a public
        # distribution file.  AssetCatalog.inxcat is now its sole shipped
        # owner on every target; platform hosts materialize it only inside
        # their private runtime cache when a filesystem path is required.
        try:
            os.remove(build_manifest_path)
        except FileNotFoundError:
            pass

        # The native boot stub intentionally avoids importing the full Python
        # stdlib before Runtime.inxrt is mounted. Keep a tiny ASCII identity
        # index beside the packages so an already verified cache can be opened
        # without hashing every large archive twice on every launch.
        catalog_manifest = read_manifest(catalog_archive_path)
        package_by_name = {
            os.path.basename(str(record["path"])).casefold(): record
            for record in packages
        }
        package_by_name[self._ASSET_CATALOG_ARCHIVE_FILENAME.casefold()] = {
            "archive_sha256": catalog_manifest["archive_sha256"],
            "archive_bytes": catalog_manifest["archive_bytes"],
        }
        package_index_lines = ["INFERNUX_PLAYER_PACKAGE_INDEX"]
        for kind, filename in (
            ("runtime", self._RUNTIME_ARCHIVE_FILENAME),
            ("content", self._CONTENT_ARCHIVE_FILENAME),
            ("catalog", self._ASSET_CATALOG_ARCHIVE_FILENAME),
            ("parallel", self._PARALLEL_ARCHIVE_FILENAME),
        ):
            record = package_by_name.get(filename.casefold())
            if record is None:
                continue
            package_index_lines.append(
                "\t".join(
                    (
                        kind,
                        str(record["archive_sha256"]),
                        str(int(record["archive_bytes"])),
                    )
                )
            )
        package_index_path = os.path.join(
            data_root, self._PLAYER_PACKAGE_INDEX_FILENAME
        )
        package_index_temporary = (
            package_index_path + f".{os.getpid()}.{time.time_ns()}.tmp"
        )
        try:
            with open(
                package_index_temporary, "x", encoding="ascii", newline="\n"
            ) as package_index_stream:
                package_index_stream.write("\n".join(package_index_lines) + "\n")
                package_index_stream.flush()
                os.fsync(package_index_stream.fileno())
            replace_path(package_index_temporary, package_index_path)
        finally:
            try:
                os.remove(package_index_temporary)
            except FileNotFoundError:
                pass

        flavor = (
            RuntimeFlavor.PLAYER_DEBUG
            if self.debug_mode
            else RuntimeFlavor.PLAYER_RELEASE
        )
        features = RuntimeFeatureSet(
            jit=self.include_jit_runtime,
            parallel=self.include_jit_runtime,
            optional_subsystems=("splash",) if self.splash_items else (),
        )
        runtime_contract = player_runtime_contract_sections(flavor, features)
        player_manifest = {
            "$schema": PLAYER_MANIFEST_SCHEMA,
            "product": {
                "layout": product_layout,
                **runtime_contract["product"],
                "entry_points": [entry_point],
                "single_entry_point": True,
            },
            "features": runtime_contract["features"],
            "services": runtime_contract["services"],
            "runtime_policy": runtime_contract["runtime_policy"],
        }
        write_json_atomic(
            os.path.join(data_root, self._PLAYER_MANIFEST_FILENAME),
            player_manifest,
        )
        self._packed_content_catalog_payloads = {}

    @staticmethod
    def _runtime_catalog_payload_required(entry_path: str) -> bool:
        """Return whether dependency discovery needs this entry's document bytes."""

        normalized = str(entry_path).replace("\\", "/")
        if normalized.casefold().endswith(".inxdoc"):
            return True
        if normalized.casefold() == "projectsettings/inxplugins.json":
            # The runtime registry contains package ownership GUIDs, including
            # its deliberately unshipped control manifest.  They are lifecycle
            # records rather than serialized asset references and must not be
            # interpreted as content dependency edges.
            return False
        logical_type = logical_type_for_path(normalized)
        payload_kind = payload_kind_for(logical_type)
        cooked_json_document = (
            normalized.casefold().startswith("library/artifacts/document/")
            and Path(normalized).suffix.casefold() in RUNTIME_JSON_DOCUMENT_SUFFIXES
        )
        return (
            payload_kind == "serialized_runtime_document"
            or cooked_json_document
            or (
                logical_type == "runtime_metadata"
                and normalized.casefold().endswith(".json")
            )
        )

    def _residual_direct_runtime_assets(
        self,
        package_entries: list[dict[str, object]],
    ) -> list[str]:
        """Return every direct or serialized payload left in Content.inxpkg."""

        residual: list[str] = []
        for entry in package_entries:
            package = str(entry.get("package", ""))
            runtime_path = str(entry.get("runtime_path", "")).replace("\\", "/")
            if not package.casefold().endswith(self._CONTENT_ARCHIVE_FILENAME.casefold()):
                continue
            if self._is_explicit_build_only_content_path(runtime_path):
                residual.append(runtime_path)
                continue
            logical_type = logical_type_for_path(runtime_path)
            if payload_kind_for(logical_type) in RUNTIME_DOCUMENT_PAYLOAD_KINDS:
                residual.append(runtime_path)

        return sorted(set(residual))

    def _is_explicit_build_only_content_path(self, runtime_path: str) -> bool:
        path_key = runtime_path.replace("\\", "/").casefold()
        excluded = {
            path.replace("\\", "/").casefold()
            for path in self._PLAYER_EXCLUDED_CONTENT_RELATIVE_PATHS
        }
        return (
            path_key in excluded
            or path_key.startswith("projectsettings/.infernux-engine-lock.")
            or path_key.endswith(".meta")
            or path_key == "logs"
            or path_key.startswith("logs/")
        )

    def _relativize_scenes(self, final_dir: str):
        bs = os.path.join(
            final_dir, "Data", "ProjectSettings", "BuildSettings.json"
        )
        scene_guids = list(self._build_scene_guids())
        # BuildSettings is an authoring document.  The Player needs only the
        # ordered scenes, frame pacing and initial world count. Compiler switches, icon
        # sources and cook roots belong to BuildManifest/catalog generation
        # and must never leak workstation paths into the shipped content.
        write_json_atomic(bs, {
            "scene_guids": scene_guids,
            "player_initial_world_count": self.player_initial_world_count,
            "frame_pacing": self.frame_pacing,
        })

    def _generate_manifest(self, final_dir: str, gpu_physics):
        """Write BuildManifest.json with display mode, splash config, etc."""
        bs = os.path.join(
            final_dir, "Data", "ProjectSettings", "BuildSettings.json"
        )
        scene_guids = []
        if os.path.isfile(bs):
            with open(bs, "r", encoding="utf-8", errors="replace") as f:
                scene_guids = json.load(f).get("scene_guids", [])

        splash_runtime = []
        for item in self.splash_items:
            built = item.get("_built_path")
            if not built:
                continue
            splash_runtime.append({
                "type": item.get("type", "image"),
                "path": built,
                "layout": item["_layout"],
                "duration": item.get("duration", 3.0),
                "fade_in": item.get("fade_in", 0.5),
                "fade_out": item.get("fade_out", 0.5),
            })

        flavor = (
            RuntimeFlavor.PLAYER_DEBUG
            if self.debug_mode
            else RuntimeFlavor.PLAYER_RELEASE
        )
        features = RuntimeFeatureSet(
            jit=self.include_jit_runtime,
            parallel=self.include_jit_runtime,
            optional_subsystems=("splash",) if splash_runtime else (),
        )

        manifest = {
            "game_name": self.project_name,
            "icon_path": self._built_icon_path,
            "debug_build": bool(self.debug_mode),
            "display_mode": self.display_mode,
            "window_width": self.window_width,
            "window_height": self.window_height,
            "window_resizable": self.window_resizable,
            "render_output": self.render_output,
            "scene_guids": scene_guids,
            "gpu_physics": gpu_physics,
            "splash_items": splash_runtime,
            "runtime_contract": player_runtime_contract_sections(flavor, features),
            "build_output": {
                "tool": "Infernux",
                "project_name": self.project_name,
                "project_identity": path_fingerprint(self.project_path),
            },
        }

        if getattr(self, "_render_script_index", None) is not None:
            manifest["render_script_index"] = self._render_script_index
        if getattr(self, "_script_shader_pairs", None):
            manifest["script_shader_pairs"] = list(dict.fromkeys(self._script_shader_pairs))
        manifest_path = os.path.join(final_dir, "Data", "BuildManifest.json")
        write_json_atomic(manifest_path, manifest)

    def _cleanup_dist(self, final_dir: str):
        """Remove editor-only and redundant files from the build output."""
        dirs_to_remove: set[str] = set()
        files_to_remove: set[str] = set()

        def _queue_dir(d: str):
            if os.path.isdir(d):
                dirs_to_remove.add(path_key(d))

        def _queue_file(f: str):
            if os.path.isfile(f):
                files_to_remove.add(path_key(f))

        # Directories that are entirely unnecessary at runtime
        _queue_dir(os.path.join(final_dir, "infernux", "lib", "_player_runtime"))
        for _editor_data_dir in self._PLAYER_EDITOR_DATA_DIRECTORIES:
            _queue_dir(os.path.join(final_dir, _editor_data_dir))
        # Keep engine icons. Built-in renderer materials resolve camera/light
        # gizmo textures during native startup, before Player mode is applied.
        # The complete directory is small and is an engine resource contract,
        # not disposable Editor cache data.
        _queue_dir(
            os.path.join(final_dir, "infernux", "templates", "project")
        )

        # Build-time-only video packages — av (PyAV/ffmpeg) and imageio
        # are used only for splash video encoding at build time.  The
        # player reads pre-extracted .infsplash blobs via struct.
        for _build_pkg in ("av", "av.libs", "imageio"):
            _queue_dir(os.path.join(final_dir, _build_pkg))

        # Remove any leaked ffmpeg DLLs from the dist root that Nuitka's
        # DLL scanner may have copied from the av package.
        _FFMPEG_PREFIXES = (
            "avcodec", "avformat", "avutil", "avfilter", "avdevice",
            "swresample", "swscale",
        )
        for fname in os.listdir(final_dir):
            if fname.lower().endswith(".dll") and any(
                fname.lower().startswith(p) for p in _FFMPEG_PREFIXES
            ):
                _queue_file(os.path.join(final_dir, fname))

        # Individual files not needed at runtime
        _queue_file(os.path.join(final_dir, "infernux", "lib", "_Infernux.pyi"))
        _queue_file(os.path.join(final_dir, "Data", "ProjectSettings", "EditorSettings.json"))
        _queue_file(os.path.join(final_dir, "Data", "ProjectSettings", "GameView.ini"))
        # A packaged Player reads the bundled infernux/resources directory
        # directly. The editor's synchronized Library copy is redundant and
        # can contain another full copy of the engine font and icons.
        _queue_dir(os.path.join(final_dir, "Data", "Library", "Resources"))

        # Remove the platform-tagged .pyd duplicate — Nuitka standardises
        # to the short name (_Infernux.pyd) and --include-package-data
        # copies the original ABI-named extension module as well.
        lib_dir_dup = os.path.join(final_dir, "infernux", "lib")
        if os.path.isdir(lib_dir_dup):
            for fname in os.listdir(lib_dir_dup):
                if fname.endswith(".pyd") and ".cp" in fname:
                    short = fname.split(".")[0] + ".pyd"
                    if os.path.isfile(os.path.join(lib_dir_dup, short)):
                        _queue_file(os.path.join(lib_dir_dup, fname))
                elif (
                    sys.platform.startswith("linux")
                    and fname.startswith("_Infernux.cpython-")
                    and fname.endswith(".so")
                    and os.path.isfile(os.path.join(lib_dir_dup, "_Infernux.so"))
                ):
                    _queue_file(os.path.join(lib_dir_dup, fname))

        # The full bridge stays package-qualified for normal post-extraction
        # imports. Any root copy is redundant; only _InfernuxBootstrap is a
        # pre-extraction extension.
        lib_dir = os.path.join(final_dir, "infernux", "lib")
        package_native_module = os.path.join(lib_dir, "_Infernux.pyd")
        root_native_module = os.path.join(final_dir, "_Infernux.pyd")
        if os.path.isfile(root_native_module) and os.path.isfile(package_native_module):
            _queue_file(root_native_module)
        if os.path.isdir(lib_dir):
            for fname in os.listdir(lib_dir):
                if fname.casefold().startswith("_infernuxbootstrap"):
                    _queue_file(os.path.join(lib_dir, fname))

        # Metadata is authoring/import state. Runtime identity has already
        # moved into AssetIndex-derived records, so no engine metadata is kept.
        for metadata_root in (os.path.join(final_dir, "infernux"),):
            if not os.path.isdir(metadata_root):
                continue
            for root, _, files in os.walk(metadata_root):
                for fname in files:
                    if fname.endswith(".meta"):
                        _queue_file(os.path.join(root, fname))

        # ── Global cleanup: cache directories and packaging metadata ──
        # Raw runtime dependencies are deliberately compiled to adjacent
        # sourceless .pyc files by NuitkaBuilder. Those files are the package
        # implementation and must survive until Runtime.inxrt is assembled.
        for root, dirs, files in os.walk(final_dir, topdown=False):
            for dname in dirs:
                if dname == "__pycache__" or dname.endswith(".dist-info"):
                    _queue_dir(os.path.join(root, dname))
            for fname in files:
                if os.path.splitext(fname)[1].lower() in {".pdb", ".lib", ".exp", ".pyi"}:
                    _queue_file(os.path.join(root, fname))

        # ── Execute removals ─────────────────────────────────────────
        # 1. Remove individual files (fast, no subprocess)
        for f in sorted(files_to_remove):
            os.remove(f)

        # 2. Batch-remove queued directories.
        for d in sorted(dirs_to_remove, reverse=True):
            if os.path.isdir(d):
                shutil.rmtree(d)

        # Empty package directories are never useful in a Player.  This also
        # removes ``Infernux`` after editor-only data has been cleaned and the
        # runtime resources have been packed into Runtime.inxrt.
        self._remove_empty_directory_tree(os.path.join(final_dir, "infernux"))

    @staticmethod
    def _cleanup_temp(boot_script: str):
        """Synchronously remove the temporary boot script directory."""
        boot_dir = os.path.dirname(boot_script)
        if not os.path.isdir(boot_dir):
            return
        shutil.rmtree(boot_dir)
