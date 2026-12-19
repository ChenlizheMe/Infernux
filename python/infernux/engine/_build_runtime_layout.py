"""Build and materialize the platform Player runtime layout."""

from __future__ import annotations

import filecmp
import importlib.machinery
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Callable, Optional

from .filesystem import replace_path, write_json_atomic
from .path_utils import relative_path, same_path
from .player_package_native import (
    ASSET_CATALOG_ENTRY_PATH,
    BUILD_MANIFEST_ENTRY_PATH,
    extract_pack,
    read_entry,
    read_manifest,
)
from .player_service_graph import RuntimeProductManifest
from .python_abi import (
    BOOTSTRAP_NATIVE_MANIFEST_FILENAME,
    BOOTSTRAP_NATIVE_MANIFEST_SCHEMA,
    LINUX_PYTHON_SHARED_PREFIX,
    PYTHON_VERSION,
    WINDOWS_PYTHON_DLL,
    is_windows_libffi_dll,
)


_NATIVE_PLAYER_ARCHIVE_SUFFIXES = frozenset(
    {".inxrt", ".inxpkg", ".inxmod", ".inxcat"}
)


def _load_bootstrap_native_sources(final_dir: str) -> dict[str, str]:
    """Load the exact native CPython closure staged by NuitkaBuilder."""

    manifest_path = Path(final_dir) / BOOTSTRAP_NATIVE_MANIFEST_FILENAME
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Player bootstrap native manifest is missing or invalid; rebuild the runtime pack"
        ) from exc
    if document.get("$schema") != BOOTSTRAP_NATIVE_MANIFEST_SCHEMA:
        raise RuntimeError("Player bootstrap native manifest has an unsupported schema")
    filenames = document.get("files")
    if not isinstance(filenames, list) or not filenames:
        raise RuntimeError("Player bootstrap native manifest contains no files")

    sources: dict[str, str] = {}
    source_keys: set[str] = set()
    for value in filenames:
        if not isinstance(value, str) or not value or Path(value).name != value:
            raise RuntimeError(f"Invalid Player bootstrap native filename: {value!r}")
        key = value.casefold()
        if key in source_keys:
            raise RuntimeError(f"Duplicate Player bootstrap native filename: {value}")
        source = Path(final_dir) / value
        if not source.is_file():
            raise RuntimeError(f"Player bootstrap native file is missing: {value}")
        source_keys.add(key)
        sources[value] = str(source)
    return sources



class BuildRuntimeLayoutMixin:
    """Stage the native runtime and publish the desktop Player layout."""

    def _pack_core_runtime_archive(
        self,
        final_dir: str,
        *,
        on_progress: Optional[Callable[[str, float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Write the always-required runtime payload as Runtime.inxrt."""

        from .player_dependencies import include_numpy_runtime_file

        data_root = os.path.join(final_dir, f"{self.project_name}_Data")
        archive_path = os.path.join(data_root, self._RUNTIME_ARCHIVE_FILENAME)
        roots = [
            os.path.join(final_dir, "numpy"),
            os.path.join(final_dir, "numpy.libs"),
            os.path.join(final_dir, "packaging"),
            os.path.join(final_dir, "infernux"),
        ]
        files: list[tuple[str, str]] = []
        dependency_root = Path(final_dir) / ".player-dependencies"
        dependency_files = getattr(self, "_player_dependency_files", ())
        files.extend((relative, str(dependency_root / relative)) for relative in dependency_files)
        deferred_sources: list[str] = []
        deferred_source_set: set[str] = set()
        bootstrap_root_names = {
            "_infernuxbootstrap.pyd",
            "_infernuxplayer.pyd",
            WINDOWS_PYTHON_DLL.casefold(),
            "_ctypes.pyd",
            "infernuxfoundation.dll",
        }
        if sys.platform == "win32":
            bootstrap_root_names.update(
                filename.casefold()
                for filename in os.listdir(final_dir)
                if is_windows_libffi_dll(filename)
            )
        elif sys.platform.startswith("linux"):
            bootstrap_root_names.update(
                filename.casefold()
                for filename in os.listdir(final_dir)
                if filename.startswith(
                    (
                        "_InfernuxBootstrap",
                        "_InfernuxPlayer",
                        "_ctypes.",
                        LINUX_PYTHON_SHARED_PREFIX,
                        "libffi.so",
                        "libInfernuxFoundation.so",
                    )
                )
            )
        package_lib = os.path.join(final_dir, "infernux", "lib")

        def is_native_shared_file(filename: str) -> bool:
            suffix = os.path.splitext(filename)[1].casefold()
            if suffix in {".dll", ".pyd", ".so", ".dylib"}:
                return True
            return bool(
                sys.platform.startswith("linux")
                and filename.startswith("lib")
                and re.search(r"\.so(?:\.|$)", filename)
            )

        for filename in sorted(os.listdir(final_dir)):
            source_path = os.path.join(final_dir, filename)
            if not os.path.isfile(source_path):
                continue
            if not is_native_shared_file(filename):
                continue
            if source_path in deferred_source_set:
                continue
            if filename.startswith("_InfernuxPlayer") and filename.endswith(
                tuple(importlib.machinery.EXTENSION_SUFFIXES)
            ):
                continue
            if filename.casefold() in bootstrap_root_names:
                continue
            package_copy = os.path.join(package_lib, filename)
            if os.path.isfile(package_copy):
                deferred_sources.append(source_path)
                deferred_source_set.add(source_path)
                continue
            if filename.casefold().startswith("_infernux"):
                deferred_sources.append(source_path)
                deferred_source_set.add(source_path)
                continue
            files.append((f"stdlib/{filename}", source_path))
            deferred_sources.append(source_path)
            deferred_source_set.add(source_path)
        for payload_root in roots:
            if not os.path.isdir(payload_root):
                continue
            is_numpy_package = os.path.basename(payload_root).casefold() == "numpy"
            for root, _, filenames in os.walk(payload_root):
                for filename in filenames:
                    # A Player has one executable only. Never hide another
                    # executable inside Runtime.inxrt.
                    if filename.casefold().endswith(".exe"):
                        continue
                    source_path = os.path.join(root, filename)
                    if is_numpy_package and not include_numpy_runtime_file(Path(source_path).relative_to(payload_root)):
                        continue
                    portable_source = relative_path(source_path, final_dir)
                    if (
                        portable_source.startswith(
                            "infernux/resources/official_packages/"
                        )
                        or filename.casefold().endswith(".inxpkg")
                    ):
                        # Plugin distribution artifacts are Editor inputs. An
                        # installed plugin's runtime files are cooked from the
                        # project Packages tree instead.
                        continue
                    if (
                        portable_source.startswith("infernux/resources/icons/")
                        and filename.casefold() not in self._PLAYER_RUNTIME_ICON_FILES
                    ):
                        continue
                    if (
                        portable_source.startswith("infernux/resources/icons/")
                        and filename.casefold() == "icon.png"
                        and self.icon_guid
                    ):
                        # A configured project icon is staged once in Content.inxpkg
                        # and referenced by BuildManifest. Shipping the generic
                        # runtime icon as well creates a second window-icon owner.
                        continue
                    files.append((portable_source, source_path))
        if not files:
            raise RuntimeError("Runtime.inxrt contains no native runtime payload")
        self._write_finalize_pack(
            files,
            archive_path,
            message="Packing core runtime data",
            fraction=0.9805,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        for source_path in deferred_sources:
            try:
                os.remove(source_path)
            except FileNotFoundError:
                pass
        for payload_root in roots:
            shutil.rmtree(payload_root, ignore_errors=True)
        if dependency_files:
            shutil.rmtree(dependency_root)
        # The source-less Infernux package and native closure now live only
        # inside Runtime.inxrt. Do not leave an empty package directory behind.
        self._remove_empty_directory_tree(os.path.join(final_dir, "infernux"))

    def _pack_player_bootstrap_archive(
        self,
        final_dir: str,
        *,
        on_progress: Optional[Callable[[str, float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Pack the desktop startup closure for build-time transport and audit.

        The visible package root is deliberately reduced to ``<Game>.exe``
        and ``<Game>_Data``. The archive is expanded into ``Data/Runtime``
        before the completed desktop product is published.
        """

        data_root = os.path.join(final_dir, f"{self.project_name}_Data")
        archive_path = os.path.join(data_root, "Bootstrap.inxrt")
        required = _load_bootstrap_native_sources(final_dir)
        extension_suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
        player_modules = sorted(
            path
            for path in Path(final_dir).iterdir()
            if path.is_file()
            and path.name.startswith("_InfernuxPlayer")
            and path.name.endswith(extension_suffixes)
        )
        if len(player_modules) != 1:
            found = ", ".join(path.name for path in player_modules) or "none"
            raise RuntimeError(
                "Bootstrap.inxrt requires exactly one ABI-named _InfernuxPlayer "
                f"extension module; found: {found}"
            )
        player_module = player_modules[0]
        if sys.platform == "win32":
            ffi_libraries = sorted(
                path
                for path in Path(final_dir).iterdir()
                if path.is_file() and is_windows_libffi_dll(path.name)
            )
            if not ffi_libraries:
                raise RuntimeError(
                    "Bootstrap.inxrt requires a Windows libffi DLL"
                )
            required.update({
                "InfernuxPlayer.dll": os.path.join(self.player_runtime_root, "InfernuxPlayer.dll"),
                WINDOWS_PYTHON_DLL: os.path.join(final_dir, WINDOWS_PYTHON_DLL),
                "_ctypes.pyd": os.path.join(final_dir, "_ctypes.pyd"),
                "_InfernuxBootstrap.pyd": os.path.join(
                    final_dir, "_InfernuxBootstrap.pyd"
                ),
                player_module.name: str(player_module),
                "infernux/lib/InfernuxFoundation.dll": os.path.join(
                    final_dir, "infernux", "lib", "InfernuxFoundation.dll"
                ),
            })
            required.update({path.name: str(path) for path in ffi_libraries})
        elif sys.platform.startswith("linux"):
            def require_unique(pattern: str, label: str) -> Path:
                matches = sorted(
                    path for path in Path(final_dir).glob(pattern) if path.is_file()
                )
                if len(matches) != 1:
                    found = ", ".join(path.name for path in matches) or "none"
                    raise RuntimeError(
                        f"Bootstrap.inxrt requires exactly one {label}; found: {found}"
                    )
                return matches[0]

            python_libraries = sorted(
                path
                for path in Path(final_dir).glob(
                    f"{LINUX_PYTHON_SHARED_PREFIX}*"
                )
                if path.is_file()
            )
            if not python_libraries:
                raise RuntimeError(
                    f"Bootstrap.inxrt requires the CPython {PYTHON_VERSION} "
                    "shared library"
                )
            bootstrap_module = require_unique(
                "_InfernuxBootstrap*.so", "_InfernuxBootstrap module"
            )
            foundation = Path(final_dir) / "infernux" / "lib" / "libInfernuxFoundation.so"
            required.update({
                bootstrap_module.name: str(bootstrap_module),
                player_module.name: str(player_module),
                # _InfernuxBootstrap is linked with RUNPATH=$ORIGIN. Keep its
                # bootstrap-only Foundation dependency beside the module;
                # Runtime.inxrt owns the canonical infernux/lib copy.
                "libInfernuxFoundation.so": str(foundation),
            })
            required.update(
                {path.name: str(path) for path in python_libraries}
            )
        else:
            raise RuntimeError(
                f"PlayerHost bootstrap is unsupported on {sys.platform}"
            )
        for name, source in required.items():
            if not os.path.isfile(source):
                raise RuntimeError(
                    f"Bootstrap.inxrt is incomplete: missing {name}"
                )

        sources = [(name, source) for name, source in sorted(required.items())]
        bootstrap_stdlib = Path(final_dir) / "stdlib"
        if not (bootstrap_stdlib / "encodings" / "__init__.pyc").is_file():
            raise RuntimeError(
                "Bootstrap.inxrt is incomplete: missing isolated Python encodings package"
            )
        for source in sorted(path for path in bootstrap_stdlib.rglob("*") if path.is_file()):
            if source.suffix.casefold() != ".pyc":
                raise RuntimeError(
                    "Bootstrap.inxrt stdlib must contain source-less Python bytecode only: "
                    f"{source.relative_to(bootstrap_stdlib).as_posix()}"
                )
            logical = source.relative_to(Path(final_dir)).as_posix()
            sources.append((logical, str(source)))
        bootstrap_native_manifest = os.path.join(
            final_dir, BOOTSTRAP_NATIVE_MANIFEST_FILENAME
        )
        sources.append(
            (BOOTSTRAP_NATIVE_MANIFEST_FILENAME, bootstrap_native_manifest)
        )
        self._write_finalize_pack(
            sources,
            archive_path,
            message="Packing Player bootstrap",
            fraction=0.98035,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        for source in required.values():
            if same_path(os.path.dirname(source), final_dir):
                os.remove(source)
        os.remove(os.path.join(final_dir, BOOTSTRAP_NATIVE_MANIFEST_FILENAME))
        shutil.rmtree(bootstrap_stdlib)
        root_foundation = os.path.join(final_dir, "InfernuxFoundation.dll")
        if os.path.isfile(root_foundation):
            os.remove(root_foundation)
        if sys.platform.startswith("linux"):
            for root_foundation in Path(final_dir).glob("libInfernuxFoundation.so*"):
                if root_foundation.is_file():
                    root_foundation.unlink()

    def _pack_parallel_runtime_archive(self, final_dir: str) -> None:
        """Move the optional native parallel module into the final layout."""

        source = os.path.join(final_dir, self._PARALLEL_ARCHIVE_FILENAME)
        if not os.path.isfile(source):
            if self.include_jit_runtime:
                raise RuntimeError(
                    "Parallel module was requested but Parallel.inxmod was not staged"
                )
            return

        data_root = os.path.join(final_dir, f"{self.project_name}_Data")
        module_root = os.path.join(data_root, "Modules")
        os.makedirs(module_root, exist_ok=True)
        destination = os.path.join(module_root, self._PARALLEL_ARCHIVE_FILENAME)
        if os.path.exists(destination):
            os.remove(destination)
        replace_path(source, destination)

    @staticmethod
    def _publish_extracted_tree(source: str, destination: str) -> None:
        """Move one build-owned extracted tree into its final Player location."""

        source_root = Path(source)
        destination_root = Path(destination)
        destination_root.mkdir(parents=True, exist_ok=True)
        for path in sorted(source_root.rglob("*"), key=lambda item: len(item.parts)):
            relative = path.relative_to(source_root)
            target = destination_root / relative
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise RuntimeError(
                    f"Direct Player layout contains a duplicate path: {relative.as_posix()}"
                )
            replace_path(path, target)

    @staticmethod
    def _collapse_linux_shared_library_aliases(runtime_root: Path) -> int:
        """Restore conventional ELF aliases expanded by the sealed transport."""

        collapsed = 0
        for directory, _, names in os.walk(runtime_root):
            groups: dict[str, list[Path]] = {}
            for name in names:
                marker = name.find(".so")
                if marker < 0:
                    continue
                suffix = name[marker + 3 :]
                if suffix and not re.fullmatch(r"(?:\.\d+)+", suffix):
                    continue
                groups.setdefault(name[: marker + 3], []).append(Path(directory) / name)

            for candidates in groups.values():
                if len(candidates) < 2:
                    continue
                canonical = max(
                    candidates,
                    key=lambda path: (
                        len(path.name.split(".so", 1)[1].split(".")),
                        len(path.name),
                        path.name,
                    ),
                )
                for alias in candidates:
                    if alias == canonical or not filecmp.cmp(alias, canonical, shallow=False):
                        continue
                    alias.unlink()
                    alias.symlink_to(canonical.name)
                    collapsed += 1
        return collapsed

    def _materialize_desktop_player_layout(self, final_dir: str) -> None:
        """Materialize OS-loadable runtime files while keeping game content sealed."""

        data_root = Path(final_dir) / f"{self.project_name}_Data"
        runtime_archive = data_root / self._RUNTIME_ARCHIVE_FILENAME
        bootstrap_archive = data_root / "Bootstrap.inxrt"
        content_archive = data_root / self._CONTENT_ARCHIVE_FILENAME
        for archive in (bootstrap_archive, runtime_archive, content_archive):
            if not archive.is_file():
                raise RuntimeError(f"Desktop Player package is missing: {archive.name}")

        staging = data_root / ".direct-layout"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        try:
            bootstrap_root = staging / "bootstrap"
            runtime_root = staging / "runtime"
            extract_pack(bootstrap_archive, bootstrap_root)
            extract_pack(runtime_archive, runtime_root)
            duplicated_foundation = (
                bootstrap_root / "infernux" / "lib" / "InfernuxFoundation.dll"
            )
            if duplicated_foundation.is_file():
                duplicated_foundation.unlink()
            final_runtime = data_root / "Runtime"
            self._publish_extracted_tree(str(bootstrap_root), str(final_runtime))
            self._publish_extracted_tree(str(runtime_root), str(final_runtime))
            from .player_dependencies import stage_engine_licenses

            stage_engine_licenses(data_root / "licenses" / "infernux")
            if sys.platform.startswith("linux"):
                self._collapse_linux_shared_library_aliases(final_runtime)

            # Keep optional Parallel as a sealed module archive.  The Player
            # runtime can materialize it into its private cache when the
            # feature is actually used; expanding it here duplicates tens of
            # megabytes in every delivery and exposes the module layout.
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        for obsolete in (
            bootstrap_archive,
            runtime_archive,
        ):
            try:
                obsolete.unlink()
            except FileNotFoundError:
                pass

        catalog_archive = data_root / self._ASSET_CATALOG_ARCHIVE_FILENAME
        try:
            catalog = json.loads(
                read_entry(catalog_archive, ASSET_CATALOG_ENTRY_PATH).decode("utf-8")
            )
            build_manifest_payload = read_entry(
                catalog_archive,
                BUILD_MANIFEST_ENTRY_PATH,
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Desktop Player catalog contract is unreadable") from exc
        if not isinstance(catalog.get("packages"), list):
            raise RuntimeError("Runtime asset catalog has no package list")
        catalog["packages"] = [
            package
            for package in catalog["packages"]
            if Path(str(package.get("path", "")).replace("\\", "/")).name
            == self._CONTENT_ARCHIVE_FILENAME
        ]
        if len(catalog["packages"]) != 1:
            raise RuntimeError("Desktop Player runtime catalog must retain Content.inxpkg")

        catalog_source = data_root / (
            f".RuntimeAssetCatalog.{os.getpid()}.{time.time_ns()}.json"
        )
        build_manifest_source = data_root / (
            f".BuildManifest.{os.getpid()}.{time.time_ns()}.json"
        )
        try:
            write_json_atomic(str(catalog_source), catalog)
            build_manifest_source.write_bytes(build_manifest_payload)
            self._write_finalize_pack(
                (
                    (ASSET_CATALOG_ENTRY_PATH, str(catalog_source)),
                    (BUILD_MANIFEST_ENTRY_PATH, str(build_manifest_source)),
                ),
                str(catalog_archive),
                message="Finalizing Player asset catalog",
                fraction=0.995,
                on_progress=None,
                cancel_event=None,
            )
        finally:
            try:
                catalog_source.unlink()
            except FileNotFoundError:
                pass
            try:
                build_manifest_source.unlink()
            except FileNotFoundError:
                pass

        # The build presentation contract contains authored scene aliases.
        # Keep it inside AssetCatalog.inxcat and materialize it only in the
        # per-game private runtime cache.
        try:
            (data_root / "BuildManifest.json").unlink()
        except FileNotFoundError:
            pass

        indexed_archives = [
            ("content", content_archive),
            ("catalog", catalog_archive),
        ]
        parallel_archive = (
            data_root / "Modules" / self._PARALLEL_ARCHIVE_FILENAME
        )
        if parallel_archive.is_file():
            indexed_archives.append(("parallel", parallel_archive))

        index_records = []
        for kind, archive in indexed_archives:
            package_manifest = read_manifest(archive)
            index_records.append(
                "\t".join(
                    (
                        kind,
                        str(package_manifest["archive_sha256"]),
                        str(int(package_manifest["archive_bytes"])),
                    )
                )
            )
        package_index = data_root / self._PLAYER_PACKAGE_INDEX_FILENAME
        index_temporary = package_index.with_name(
            f".{package_index.name}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        try:
            with open(index_temporary, "x", encoding="ascii", newline="\n") as stream:
                stream.write(
                    "\n".join(["INFERNUX_PLAYER_PACKAGE_INDEX", *index_records]) + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())
            replace_path(index_temporary, package_index)
        finally:
            try:
                index_temporary.unlink()
            except FileNotFoundError:
                pass

        # Publish loose documentation and examples only after the native
        # archives have been sealed. This stays inside the output transaction.
        from infernux.engine._build_player_files import desktop_files, stage_desktop_files

        self._desktop_files = desktop_files(Path(self.project_path))
        stage_desktop_files(Path(final_dir), self._desktop_files)

    def _audit_direct_player_layout(self, final_dir: str) -> None:
        """Validate the runnable desktop layout after transport archives are gone."""

        from infernux.engine.player_package_audit import _is_builtin_runtime_shader_path

        root = Path(final_dir)
        data_root = root / f"{self.project_name}_Data"
        runtime_root = data_root / "Runtime"
        executable = root / (
            f"{self.project_name}.exe" if sys.platform == "win32" else self.project_name
        )
        if not executable.is_file() or not runtime_root.is_dir():
            raise RuntimeError("Direct Player layout is missing its executable or Runtime")
        if sys.platform == "win32" and not filecmp.cmp(
            Path(self.player_runtime_root) / "InfernuxPlayer.dll", runtime_root / "InfernuxPlayer.dll", shallow=False
        ):
            raise RuntimeError("The exported InfernuxPlayer.dll differs from the platform plugin")
        root_entries = {path.name for path in root.iterdir()}
        from infernux.engine._build_player_files import audit_desktop_files

        companions = audit_desktop_files(root, self._desktop_files)
        if root_entries != {executable.name, data_root.name, *companions}:
            raise RuntimeError(
                "Direct Player root contains unexpected entries: "
                + ", ".join(sorted(root_entries))
            )
        forbidden = [
            data_root / "Bootstrap.inxrt",
            data_root / self._RUNTIME_ARCHIVE_FILENAME,
            data_root / "Cache",
            data_root / "Assets",
            data_root / "Library",
            data_root / "Packages",
            data_root / "ProjectSettings",
            data_root / "BuildManifest.json",
        ]
        leaked = [path.name for path in forbidden if path.exists()]
        if leaked:
            raise RuntimeError(
                "Desktop Player layout exposes an authoring tree or transient runtime data: "
                + ", ".join(leaked)
            )

        content_archive = data_root / self._CONTENT_ARCHIVE_FILENAME
        package_index = data_root / self._PLAYER_PACKAGE_INDEX_FILENAME
        if not content_archive.is_file() or not package_index.is_file():
            raise RuntimeError("Desktop Player is missing its sealed content package")
        package_index_kinds = {
            line.split("\t", 1)[0]
            for line in package_index.read_text(encoding="ascii").splitlines()[1:]
        }
        expected_package_index_kinds = {"content", "catalog"}
        if (data_root / "Modules" / self._PARALLEL_ARCHIVE_FILENAME).is_file():
            expected_package_index_kinds.add("parallel")
        if package_index_kinds != expected_package_index_kinds:
            raise RuntimeError("Desktop Player package index exposes stale archives")
        content_entries = {
            str(entry["path"])
            for entry in read_manifest(content_archive).get("files", [])
        }
        if not content_entries:
            raise RuntimeError("Desktop Player Content.inxpkg is empty")

        manifest_path = data_root / self._PLAYER_MANIFEST_FILENAME
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        RuntimeProductManifest.from_document(manifest)
        if manifest.get("product", {}).get("layout") != "single_executable_native_packages":
            raise RuntimeError("Desktop Player does not declare the sealed content layout")

        catalog_archive = data_root / self._ASSET_CATALOG_ARCHIVE_FILENAME
        if not catalog_archive.is_file():
            raise RuntimeError("Desktop Player is missing its sealed asset catalog")
        try:
            catalog = json.loads(
                read_entry(catalog_archive, ASSET_CATALOG_ENTRY_PATH).decode("utf-8")
            )
            build_manifest = json.loads(
                read_entry(catalog_archive, BUILD_MANIFEST_ENTRY_PATH).decode("utf-8")
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Desktop Player catalog contract is unreadable") from exc
        if not isinstance(build_manifest, dict) or not build_manifest.get("scene_guids"):
            raise RuntimeError("Desktop Player catalog has no build presentation contract")
        packages = catalog.get("packages")
        if (
            not isinstance(packages, list)
            or len(packages) != 1
            or Path(str(packages[0].get("path", "")).replace("\\", "/")).name
            != self._CONTENT_ARCHIVE_FILENAME
        ):
            raise RuntimeError("Desktop Player catalog must retain only Content.inxpkg")
        for artifact in catalog.get("artifacts", []):
            package = Path(str(artifact.get("package", "")).replace("\\", "/")).name
            runtime_path = str(artifact.get("runtime_path", "")).replace("\\", "/")
            if not runtime_path:
                raise RuntimeError("Direct Player catalog contains an empty runtime path")
            if package == self._CONTENT_ARCHIVE_FILENAME:
                if runtime_path not in content_entries:
                    raise RuntimeError(
                        f"Sealed Player content payload is missing: {runtime_path}"
                    )
                continue
            elif package == self._RUNTIME_ARCHIVE_FILENAME and runtime_path.startswith(
                "infernux/resources/"
            ):
                payload = runtime_root.joinpath(*runtime_path.split("/"))
            else:
                continue
            if not payload.is_file():
                raise RuntimeError(
                    f"Direct Player catalog payload is missing: {runtime_path}"
                )

        source_leaks = [
            path.relative_to(data_root).as_posix()
            for path in data_root.rglob("*")
            if path.is_file() and path.suffix.casefold() in {".py", ".pyi", ".meta"}
            and not (
                path.is_relative_to(runtime_root)
                and _is_builtin_runtime_shader_path(path.relative_to(runtime_root).as_posix())
            )
        ]
        if source_leaks:
            raise RuntimeError(
                "Direct Player contains authoring files: "
                + ", ".join(source_leaks[:12])
            )
        runtime_archives = [
            path.relative_to(runtime_root).as_posix()
            for path in runtime_root.rglob("*")
            if path.is_file()
            and path.suffix.casefold() in _NATIVE_PLAYER_ARCHIVE_SUFFIXES
        ]
        if runtime_archives:
            raise RuntimeError(
                "Direct Player Runtime contains distribution archives: "
                + ", ".join(runtime_archives[:12])
            )
