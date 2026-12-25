import json
import keyword
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from importlib.util import spec_from_file_location
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterator, Mapping, Optional, Protocol
from infernux.debug import Debug
from infernux._source_kinds import is_gpu_source
from infernux.engine.path_utils import (
    is_lexical_path_within,
    is_path_within,
    lexical_path_key,
    portable_path,
    portable_relative_path,
    relative_path,
    resolved_path,
    same_path,
)

if TYPE_CHECKING:
    from infernux.core.file_read_cache import FileReadCache

class _RuntimeAssetResolver(Protocol):
    def __call__(self, guid: str, /) -> Optional[str]: ...

class _RuntimePackageResolver(Protocol):
    def __call__(self, path: str, /, *, allow_directory: bool = False) -> Optional[str]: ...

class _RuntimeAssetQuery(Protocol):
    def __call__(self, pattern: str, /, *, exact: bool = False) -> tuple[str, ...]: ...

class _RuntimeAssetExtensionResolver(Protocol):
    def __call__(self, guid: str, /) -> str: ...


class _RuntimeContentImports:
    """Resolve cooked submodules of packages already loaded by the Player."""

    def __init__(self) -> None:
        self.paths: dict[str, str] = {}

    def find_spec(self, fullname, path=None, target=None):
        source = self.paths.get(fullname)
        if source is None:
            return None
        spec = spec_from_file_location(fullname, source)
        if spec is not None:
            from .script_source import SourceFileLoader
            spec.loader = SourceFileLoader(fullname, source)
        return spec


@dataclass(frozen=True)
class _PackageRegistryIndex:
    references: tuple[tuple[str, ...], ...]
    references_by_parts: Mapping[tuple[str, ...], tuple[str, ...]]
    disabled: frozenset[str]


_EMPTY_PACKAGE_REGISTRY = _PackageRegistryIndex((), MappingProxyType({}), frozenset())


@dataclass
class ProjectContext:
    root: Optional[str] = None
    asset_resolver: Optional[_RuntimeAssetResolver] = None
    package_resolver: Optional[_RuntimePackageResolver] = None
    asset_query: Optional[_RuntimeAssetQuery] = None
    asset_extension_resolver: Optional[_RuntimeAssetExtensionResolver] = None
    content_roots: tuple[str, ...] = ()
    content_import_paths: tuple[str, ...] = ()
    content_imports: Optional[_RuntimeContentImports] = None
    guid_manifest: Optional[dict] = None
    guid_manifest_loaded: bool = False
    render_script_index: Optional[dict] = None
    player_script_roots: tuple[str, ...] = ()
    player_bytecode_roots: tuple[str, ...] = ()
    player_bytecode_paths: dict[str, str] = field(default_factory=dict)
    package_registry_cache: tuple[str, tuple, _PackageRegistryIndex] | None = None
    package_registry_reads: Optional["FileReadCache"] = None
    package_layout_reads: Optional["FileReadCache"] = None


# The default is the application session; build/cook scopes own independent state.
_project_context = ContextVar("infernux_project_context", default=ProjectContext())


def _context() -> ProjectContext:
    return _project_context.get()


def set_project_root(path: Optional[str]) -> None:
    """Set the current project root for path normalization."""
    set_runtime_content_roots(())
    _context().root = resolved_path(path) if path else None
    _context().asset_resolver = None
    _context().package_resolver = None
    _context().asset_query = None
    _context().asset_extension_resolver = None
    _context().guid_manifest = None
    _context().guid_manifest_loaded = False
    _context().render_script_index = None
    _context().player_script_roots = ()
    _context().player_bytecode_roots = ()
    _context().player_bytecode_paths.clear()
    from .script_source import track_preload_sources
    track_preload_sources()


def set_render_script_index(index: Optional[dict]) -> None:
    """Bind the cooked declaration index for this project, including an empty index."""
    if index is not None:
        if not isinstance(index, dict):
            raise ValueError("Player render_script_index must be an object")
        for path, row in index.items():
            if (not isinstance(path, str) or not path.endswith(".pyc") or "\\" in path or ":" in path
                    or any(part in {"", ".", ".."} for part in path.split("/"))):
                raise ValueError(f"Invalid Player render script path: {path!r}")
            if (not isinstance(row, dict) or not isinstance(row.get("effect"), bool)
                    or not isinstance(row.get("classes"), list)
                    or not all(isinstance(entry, (list, tuple)) and len(entry) == 2
                               and isinstance(entry[0], str) and isinstance(entry[1], (list, tuple))
                               and all(isinstance(base, str) for base in entry[1])
                               for entry in row["classes"])):
                raise ValueError(f"Invalid Player render declarations for {path!r}")
    _context().render_script_index = index


def get_render_script_index() -> Optional[dict]:
    return _context().render_script_index


def set_runtime_asset_resolver(
    resolver: Optional[_RuntimeAssetResolver],
) -> None:
    """Install the immutable packaged-asset resolver for the active Player."""
    if resolver is not None and not callable(resolver):
        raise TypeError("runtime asset resolver must be callable")
    _context().asset_resolver = resolver


def set_runtime_package_resolver(
    resolver: Optional[_RuntimePackageResolver],
) -> None:
    """Install the package-scoped physical-path resolver for the active Player."""
    if resolver is not None and not callable(resolver):
        raise TypeError("runtime package resolver must be callable")
    _context().package_resolver = resolver


def set_runtime_asset_query(query: Optional[_RuntimeAssetQuery]) -> None:
    """Install the build-frozen path/glob-to-GUID query for Player scripts."""
    if query is not None and not callable(query):
        raise TypeError("runtime asset query must be callable")
    _context().asset_query = query


def set_runtime_asset_extension_resolver(
    resolver: Optional[_RuntimeAssetExtensionResolver],
) -> None:
    """Install the build-frozen GUID-to-authored-suffix lookup."""
    if resolver is not None and not callable(resolver):
        raise TypeError("runtime asset extension resolver must be callable")
    _context().asset_extension_resolver = resolver


def set_runtime_content_roots(roots: tuple[str, ...], modules: Optional[dict[str, str]] = None) -> None:
    """Expose the asset import paths of published Player content."""
    context = _context()
    if context.content_roots == roots:
        return
    current = [path for path in sys.path if path not in context.content_import_paths]
    import_paths: tuple[str, ...] = ()
    if roots:
        paths = [os.path.join(root, "Assets") for root in (context.root, *roots) if root]
        import_paths = tuple(path for path in paths if path not in current)
        if modules:
            if context.content_imports is None:
                context.content_imports = _RuntimeContentImports()
                sys.meta_path.insert(0, context.content_imports)
            context.content_imports.paths.update(modules)
    elif context.content_imports is not None:
        sys.meta_path.remove(context.content_imports)
        context.content_imports = None
    sys.path = [*current, *import_paths]
    context.content_roots = roots
    context.content_import_paths = import_paths


def _script_project_root(path: str) -> Optional[str]:
    context = _context()
    return next((root for root in context.content_roots if is_path_within(path, root)), context.root)


def _runtime_content_roots() -> tuple[str, ...]:
    return _context().content_roots


def query_runtime_asset_guids(pattern: str, *, exact: bool = False) -> tuple[str, ...]:
    """Query Player asset identities without scanning its filesystem."""
    if _context().asset_query is None:
        raise RuntimeError("Player runtime asset query is not configured")
    return tuple(_context().asset_query(str(pattern), exact=exact))


def runtime_asset_extension(guid: str) -> str:
    """Return one authored suffix from the frozen Player catalog."""
    if _context().asset_extension_resolver is None:
        raise RuntimeError("Player runtime asset extension resolver is not configured")
    return str(_context().asset_extension_resolver(str(guid)) or "").casefold()


def resolve_runtime_asset_guid(guid: str) -> Optional[str]:
    """Resolve one current Player managed GUID to its cooked payload."""
    token = str(guid or "").strip()
    if not token or _context().asset_resolver is None:
        return None
    return _context().asset_resolver(token)


def resolve_asset_path(
    path: str,
    *,
    project_root: Optional[str] = None,
    allow_directory: bool = False,
) -> Optional[str]:
    """Resolve one authored ``Assets/...`` file through managed identity."""
    raw = os.fspath(path)
    if not raw:
        return None
    from infernux.core.assets import AssetManager

    try:
        AssetManager._validate_author_asset_pattern(raw)
        authored_path = portable_relative_path(raw)
    except ValueError:
        return None
    if not authored_path.casefold().startswith("assets/"):
        return None
    from infernux.application import Application

    if (
        Application.is_player()
        or _context().asset_resolver is not None
        or _context().asset_query is not None
    ):
        if allow_directory:
            return None
        guids = query_runtime_asset_guids(authored_path, exact=True)
        if len(guids) > 1:
            raise RuntimeError(f"Player asset path is ambiguous: {raw}")
        return resolve_runtime_asset_guid(guids[0]) if guids else None
    if Application.is_editor():
        if allow_directory:
            return None
        guid = AssetManager._managed_guid(authored_path)
        resolved = AssetManager._get_path_from_guid(guid) if guid else ""
        return resolved if resolved and os.path.isfile(resolved) else None
    root = project_root or _context().root
    if not root:
        return None
    assets_root = resolved_path(os.path.join(root, "Assets"))
    candidate = resolved_path(os.path.join(root, *authored_path.split("/")))
    if not is_path_within(candidate, assets_root, allow_root=False):
        return None
    if os.path.isfile(candidate) or (allow_directory and os.path.isdir(candidate)):
        return candidate
    return None


def resolve_package_path(
    path: str,
    *,
    project_root: Optional[str] = None,
    allow_directory: bool = False,
) -> Optional[str]:
    """Resolve one explicitly package-scoped file or directory."""
    raw = os.fspath(path)
    if not raw:
        return None
    if _context().package_resolver is not None:
        return _context().package_resolver(raw, allow_directory=allow_directory)
    from infernux.application import Application

    if Application.is_player():
        return None
    root = resolved_path(project_root) if project_root else _context().root
    if not root:
        return None
    candidate = resolved_path(raw if os.path.isabs(raw) else os.path.join(root, raw))
    packages_root = resolved_path(os.path.join(root, "Packages"))
    if not is_path_within(candidate, packages_root, allow_root=False):
        return None
    if os.path.isfile(candidate) or (allow_directory and os.path.isdir(candidate)):
        return candidate
    return None


def get_project_root() -> Optional[str]:
    """Get the current project root if set."""
    return _context().root


@contextmanager
def using_project_root(path: Optional[str]) -> Iterator[Optional[str]]:
    """Bind isolated path/catalog state for one compile or cook interval.

    Worker scopes never clear the Editor/Player session's resolvers or caches.
    Nested scopes restore the exact outer context without rereading its catalog.
    """
    context = ProjectContext(root=resolved_path(path) if path else None)
    token = _project_context.set(context)
    try:
        yield context.root
    finally:
        _project_context.reset(token)


def get_assets_root() -> Optional[str]:
    """Return the project's Assets directory when available."""
    if not _context().root:
        return None
    assets_root = os.path.join(_context().root, "Assets")
    # A cooked project can have an entirely virtual Assets directory.
    if _context().render_script_index is not None or os.path.isdir(assets_root):
        return assets_root
    return None


def get_project_script_roots(project_root: Optional[str] = None) -> tuple[str, ...]:
    """Return the authoritative Editor source roots for one project."""

    context = _context()
    current = not project_root or project_root == context.root
    if current and context.player_script_roots:
        return context.player_script_roots
    root = context.root if current else resolved_path(project_root)
    if not root:
        return ()
    roots = (
        resolved_path(os.path.join(root, "Assets")),
        resolved_path(os.path.join(root, "Packages")),
    )
    # Only the mounted Player generation has immutable import roots. Editor
    # folders and live mod roots may be relinked while the project is open.
    if current and root == os.environ.get("_INFERNUX_PLAYER_VFS_PROJECT_ROOT"):
        context.player_script_roots = roots
        # Inherited engine methods share the Player's read-only runtime
        # package. Cache its canonical paths without adding it to the project
        # script search path or changing how project methods are classified.
        runtime = os.environ.get("_INFERNUX_PLAYER_RUNTIME_ROOT")
        context.player_bytecode_roots = roots
        if runtime:
            package = resolved_path(os.path.join(runtime, "infernux"))
            context.player_bytecode_roots += (package,)
            # The Windows host may import via an extended-length path even
            # when its runtime setting uses a normal drive letter.
            imported = os.path.dirname(os.path.dirname(__file__))
            if imported != package and same_path(imported, package):
                context.player_bytecode_roots += (imported,)
    return roots


def _script_path(path: str) -> str:
    """Reuse the resolved identity only for bytecode inside a fixed Player generation."""
    context = _context()
    if not context.player_bytecode_roots or not isinstance(path, str) or not path.endswith(".pyc"):
        return resolved_path(path)
    # The script GUID map uses portable separators. Keep the exact spelling
    # check below so relative paths, .. components and aliases remain uncached.
    if os.altsep:
        path = path.replace(os.altsep, os.sep)
    known = context.player_bytecode_paths.get(path)
    if known is not None:
        return known
    if path.startswith(context.player_script_roots[0] + os.sep):
        from .platform_player_bootstrap import is_canonical_mounted_script

        if is_canonical_mounted_script(path):
            context.player_bytecode_paths[path] = path
            return path
    canonical = resolved_path(path)
    # Relative names, live Mods and paths through external aliases can be
    # retargeted independently of the Player's staged Assets and Packages.
    if canonical == path and any(is_lexical_path_within(path, root) for root in context.player_bytecode_roots):
        context.player_bytecode_paths[path] = canonical
    return canonical


def script_path_key(path: str) -> str:
    return lexical_path_key(_script_path(path))


def _is_engine_package_source(path, package_roots):
    """Use the same resolved Player identity for discovery, declaration and execution."""
    candidate = _script_path(path)
    fixed = _context().player_bytecode_roots
    for root in package_roots:
        # Live package roots and links can change between imports. Only the
        # exact roots established by this Player mount have fixed identities.
        parent = root if root in fixed else resolved_path(root)
        if is_lexical_path_within(candidate, parent, allow_root=False):
            return True
    return False


def is_plugin_page_path(project_relative_path: str) -> bool:
    """Documentation directories anywhere beneath Packages never ship in a Player."""
    parts = portable_path(project_relative_path).casefold().split("/")
    return len(parts) > 2 and parts[0] == "packages" and "plugin_pages" in parts[1:-1]


def is_editor_asset_path(project_relative_path: str) -> bool:
    """Assets/Editor and Packages/**/plugin_pages are editor-only content.

    Other package roles are manifest-owned and deliberately use a different rule.
    Callers supply a normalized project-relative path, not a filesystem guess.
    """
    parts = portable_path(project_relative_path).casefold().split("/")
    return (
        len(parts) > 2 and parts[0] == "assets" and "editor" in parts[1:-1]
    ) or is_plugin_page_path(project_relative_path)


def package_script_role(path: str, project_root: Optional[str] = None) -> str:
    """Return ``runtime`` or ``editor`` for an installed package script.

    The nearest package manifest owns the layout boundary.  This avoids
    guessing where a namespaced package reference ends when a reference itself
    contains a segment named ``runtime`` or ``editor``.
    """

    _, role, _ = _package_script_layout(path, project_root)
    return role


def package_script_reference(path: str, project_root: Optional[str] = None) -> str:
    """Return the project-relative package identity that owns one script."""

    roots = get_project_script_roots(project_root)
    if len(roots) != 2:
        return ""
    package_root, role, _ = _resolved_package_script_layout(_script_path(path), roots[1], project_root)
    if not package_root or not role:
        return ""
    return relative_path(package_root, roots[1], resolve=False).strip("/")


def _package_script_layout(
    path: str,
    project_root: Optional[str] = None,
) -> tuple[str, str, str]:
    """Return ``(package_root, role, role_relative_path)`` for package code."""

    roots = get_project_script_roots(project_root)
    if len(roots) != 2:
        return "", "", ""
    return _resolved_package_script_layout(_script_path(path), roots[1], project_root)


def _resolved_package_script_layout(
    candidate: str, packages_root: str, project_root: Optional[str],
) -> tuple[str, str, str]:
    # Canonicalize at the boundary. Ancestor comparisons can then share
    # the resolved candidate and root without querying them again.
    if not is_lexical_path_within(candidate, packages_root, allow_root=False):
        return "", "", ""

    from infernux.engine.platform_player_bootstrap import mounted_project_vfs
    mounted = mounted_project_vfs(candidate)
    if mounted is None:
        current = _nearest_package_manifest(os.path.dirname(candidate), packages_root)
        if current:
            return _layout_within_package(candidate, current)
    registry, packed = _package_registry_index(project_root or _context().root)
    if mounted is not None and not packed:
        current = _nearest_package_manifest(os.path.dirname(candidate), packages_root)
        if current:
            return _layout_within_package(candidate, current)
    # Player builds intentionally omit package control manifests.  The staged
    # runtime registry is then the authoritative package boundary, especially
    # for namespaced references such as ``vendor/tool``.
    if packed:
        parts = relative_path(candidate, packages_root, resolve=False).split("/")
        folded = tuple(os.path.normcase(part) for part in parts)
        for depth in range(len(parts) - 1, 0, -1):
            reference = registry.references_by_parts.get(folded[:depth])
            if reference is not None:
                layout = _layout_within_package(candidate, os.path.join(packages_root, *reference))
                if layout[1]:
                    return layout
    else:
        # Loose authoring packages may use filesystem aliases. Resolve their
        # registered roots at this boundary rather than caching alias targets.
        for reference in registry.references:
            package_root = resolved_path(os.path.join(packages_root, *reference))
            if is_lexical_path_within(candidate, package_root, allow_root=False):
                layout = _layout_within_package(candidate, package_root)
                if layout[1]:
                    return layout
    # A local author may develop a simple package directly as
    # Packages/<name>/{runtime,editor}/... without writing a manifest.  The
    # first directory is then the package identity boundary; namespaced
    # references use an explicit manifest to remove that ambiguity.
    relative = relative_path(candidate, packages_root, resolve=False)
    parts = relative.split("/")
    role = parts[1].casefold() if len(parts) >= 2 else ""
    if len(parts) >= 3 and role in {"runtime", "editor"}:
        package_root = os.path.join(packages_root, parts[0])
        return package_root, role, "/".join(parts[2:])
    return "", "", ""


def _layout_within_package(candidate: str, package_root: str) -> tuple[str, str, str]:
    logical = relative_path(candidate, package_root, resolve=False)
    first, separator, remainder = logical.partition("/")
    role = first.casefold()
    return (package_root, role, remainder) if separator and role in {"runtime", "editor"} else ("", "", "")


def _nearest_package_manifest(directory: str, packages_root: str) -> str:
    context = _context()
    if context.package_layout_reads is None:
        from infernux.core.file_read_cache import FileReadCache
        context.package_layout_reads = FileReadCache()

    def prepare(observed):
        current = directory
        while is_lexical_path_within(current, packages_root, allow_root=False):
            observed.watch(current)
            try:
                with os.scandir(current) as entries:
                    for entry in entries:
                        if entry.name.casefold() == "inx_package.json":
                            observed.watch(entry.path)
                            if entry.is_file():
                                return current
            except OSError:
                pass
            current = os.path.dirname(current)
        return ""

    return context.package_layout_reads.get((directory, packages_root), prepare)


def _package_registry_index(project_root: Optional[str]) -> tuple[_PackageRegistryIndex, bool]:
    if not project_root:
        return _EMPTY_PACKAGE_REGISTRY, False
    context = _context()
    root = project_root if project_root == context.root else resolved_path(project_root)
    path = os.path.join(root, "ProjectSettings", "InxPlugins.json")
    from infernux.engine.platform_player_bootstrap import mounted_project_vfs, read_project_json

    def parse(document):
        installed = document.get("installed") if isinstance(document, dict) else None
        if not isinstance(installed, list):
            raise ValueError(f"Plugin registry has no installed package list: {path}")
        references = {}
        disabled = set()
        for package in installed:
            if not isinstance(package, dict):
                continue
            reference = str(package.get("reference", "")).strip("/")
            parts = tuple(reference.split("/"))
            if not reference or any(part in {"", ".", ".."} for part in parts):
                continue
            references[tuple(os.path.normcase(part) for part in parts)] = parts
            if not bool(package.get("enabled", True)):
                disabled.add(portable_path(reference).casefold())
        return _PackageRegistryIndex(tuple(sorted(references.values(), key=lambda parts: (len(parts), parts), reverse=True)),
                                     MappingProxyType(references), frozenset(disabled))

    def read():
        try:
            return parse(read_project_json(path))
        except FileNotFoundError:
            return _EMPTY_PACKAGE_REGISTRY
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Plugin registry is unreadable: {path}") from exc

    mounted = mounted_project_vfs(path)
    if mounted is not None:
        entry = mounted.stat(path)
        if entry is None:
            return _EMPTY_PACKAGE_REGISTRY, True
        if entry.archive_file_offset:
            if not entry.generation:
                # Unversioned providers cannot prove that a mount is unchanged.
                return read(), True
            identity = (entry.generation, entry.archive_file_offset, entry.raw_bytes)
            cached = context.package_registry_cache
            if cached is not None and cached[:2] == (path, identity):
                return cached[2], True
            index = read()
            current = mounted.stat(path)
            if current is not None and (current.generation, current.archive_file_offset, current.raw_bytes) == identity:
                context.package_registry_cache = path, identity, index
            return index, True
        # A loose VFS mount can change without remounting; its host files remain
        # mutable, and a virtual path need not identify an observable disk file.
        return read(), False
    if context.package_registry_reads is None:
        from infernux.core.file_read_cache import FileReadCache
        context.package_registry_reads = FileReadCache(capacity=1)

    def prepare(observed):
        observed.watch(path)
        return read()

    return context.package_registry_reads.get(path, prepare), False


def _package_role_root(package_root: str, role: str) -> str:
    """Return the on-disk role directory while normalizing its identity."""

    try:
        with os.scandir(package_root) as entries:
            matches = sorted(
                entry.path for entry in entries
                if entry.is_dir() and entry.name.casefold() == role
            )
    except OSError:
        matches = []
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous package role '{role}': " + ", ".join(matches)
        )
    if matches:
        return resolved_path(matches[0])
    return resolved_path(os.path.join(package_root, role))


_preload_python_libraries: dict[str, tuple[str, ...]] = {}


def register_preload_python_library(owner: str, path: str) -> None:
    """Source owned by a preload lifetime, not a component reload transaction."""
    root = resolved_path(path)
    if not os.path.isdir(root):
        raise ValueError("A preload Python library must be an existing directory")
    from infernux.components.serializable_object import _promote_shared_library_types
    _promote_shared_library_types(root)
    roots = _preload_python_libraries.get(owner, ())
    if root not in roots:
        _preload_python_libraries[owner] = (*roots, root)
        from infernux.engine.reload.owners import current_owner

        reload_owner = current_owner()
        if reload_owner is not None and reload_owner.coordinator is not None:
            reload_owner.coordinator.register_owned_library(reload_owner, root)
    from infernux.engine.script_source import track_preload_sources
    track_preload_sources()


def release_preload_python_libraries(owner: str) -> None:
    _preload_python_libraries.pop(owner, None)
    from infernux.engine.script_source import track_preload_sources
    track_preload_sources()


def is_preload_python_library(path: str) -> bool:
    """Return whether a library root or source is owned by a live preload."""
    return bool(_preload_python_libraries) and _is_preload_source(_script_path(path))


def _is_preload_source(candidate: str) -> bool:
    return any(is_lexical_path_within(candidate, library, allow_root=True)
               for libraries in _preload_python_libraries.values() for library in libraries)


def is_project_component_script(
    path: str,
    project_root: Optional[str] = None,
    *,
    _source_roots: Optional[tuple[str, ...]] = None,
) -> bool:
    """Return whether *path* belongs to the project's gameplay script domain."""
    return _is_script_in_domain(
        path, project_root, include_editor=False, source_roots=_source_roots, exclude_preloads=True,
    )


def is_reloadable_script(
    path: str,
    project_root: Optional[str] = None,
    *,
    _source_roots: Optional[tuple[str, ...]] = None,
) -> bool:
    """Editor/runtime libraries and component sources share one reload domain."""
    return _is_script_in_domain(path, project_root, include_editor=True, source_roots=_source_roots)


def is_project_script(path: str, project_root: Optional[str] = None) -> bool:
    """Include packaged libraries while sharing the same source ownership rules."""
    return _is_script_in_domain(path, project_root, include_editor=False)


def _is_script_in_domain(
    path: str,
    project_root: Optional[str],
    *,
    include_editor: bool,
    source_roots: Optional[tuple[str, ...]] = None,
    exclude_preloads: bool = False,
) -> bool:
    host_source = not is_gpu_source(path)
    if not host_source and not include_editor:
        return False
    roots = get_project_script_roots(project_root) if source_roots is None else source_roots
    if not roots:
        return False
    candidate = _script_path(path)
    if exclude_preloads and _preload_python_libraries and _is_preload_source(candidate):
        return False
    if host_source and is_lexical_path_within(candidate, roots[0], allow_root=False):
        return True
    package_root, role, _ = _resolved_package_script_layout(candidate, roots[1], project_root)
    if not ((role == "runtime" and host_source) or (role == "editor" and include_editor)):
        return False
    reference = relative_path(package_root, roots[1], resolve=False).casefold()
    return reference not in _disabled_package_references(project_root or _context().root)


def _disabled_package_references(project_root: str) -> frozenset[str]:
    """Return explicitly disabled installed packages from the durable registry."""

    return _package_registry_index(project_root)[0].disabled


def _is_valid_module_segment(segment: str) -> bool:
    return bool(segment) and segment.isidentifier() and not keyword.iskeyword(segment)


def _package_reference_module_segment(segment: str) -> str:
    """Encode one package-reference segment as a reversible Python identifier."""

    encoded = []
    for byte in segment.encode("utf-8"):
        char = chr(byte)
        if char.isascii() and char.isalnum():
            encoded.append(char)
        else:
            encoded.append(f"_{byte:02x}")
    value = "".join(encoded)
    if not value or value[0].isdigit() or keyword.iskeyword(value):
        value = "p_" + value
    return value


def get_script_module_name(
    path: Optional[str],
    project_root: Optional[str] = None,
) -> Optional[str]:
    """Return the canonical Python module name for a user script.

    Scripts inside ``Assets/`` map to import names relative to that folder:
    - ``Assets/a2.py`` -> ``a2``
    - ``Assets/scripts/foo.py`` -> ``scripts.foo``

    Installed package code uses an isolated, deterministic namespace:
    ``Packages/vendor/tool/runtime/foo.py`` maps to
    ``_infernux_packages.vendor.tool.runtime.foo``.  The package namespace
    prevents two plugins with the same filenames from sharing ``sys.modules``.

    Returns ``None`` when the script is outside the gameplay/editor script
    domains or its code-relative path is not a valid Python module name.
    """
    if path and is_gpu_source(path):
        return None
    if path and project_root and not os.path.isabs(path):
        resolved = resolved_path(os.path.join(project_root, path))
    else:
        resolved = resolve_script_path(path) if path else None
    if not resolved:
        return None

    root = project_root or _script_project_root(resolved)
    roots = get_project_script_roots(root)
    if not roots:
        return None
    assets_root, packages_root = roots
    resolved_abs = resolved
    rel_path = ""
    prefix: list[str] = []
    if is_lexical_path_within(resolved_abs, assets_root):
        rel_path = relative_path(resolved_abs, assets_root, resolve=False)
    else:
        package_root, role, role_relative = _resolved_package_script_layout(
            resolved_abs, packages_root, root,
        )
        if not package_root or not role:
            return None
        reference = relative_path(package_root, packages_root, resolve=False)
        reference_parts = [
            _package_reference_module_segment(part)
            for part in reference.split("/")
            if part
        ]
        if not reference_parts:
            return None
        prefix = ["_infernux_packages", *reference_parts, role]
        rel_path = role_relative

    module_path, ext = os.path.splitext(rel_path)
    if ext not in (".py", ".pyc"):
        return None

    parts = portable_path(module_path).split("/")
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return ".".join(prefix) if prefix else None
    if any(not _is_valid_module_segment(part) for part in parts):
        return None
    return ".".join((*prefix, *parts))


def get_script_import_paths(path: Optional[str] = None) -> list[str]:
    """Return Python import roots for a user script.

    Rules:
    - Scripts directly under ``Assets/`` can import siblings as ``import foo``.
    - Scripts under subfolders use asset-root-relative imports such as
      ``from scripts.foo import Bar``.
    """
    resolved = resolve_script_path(path) if path else None
    resolved_abs = resolved or ""
    original_root = get_project_root()
    project_root = _script_project_root(resolved_abs) if resolved_abs else original_root
    assets_root = get_assets_root()
    if project_root and project_root != original_root:
        assets_root = os.path.join(project_root, "Assets")

    roots: list[str] = []

    if assets_root and resolved_abs:
        if is_path_within(resolved_abs, assets_root):
            original_assets = get_assets_root()
            if original_assets and original_assets != assets_root:
                roots.append(original_assets)
            roots.append(assets_root)
            parent_dir = os.path.dirname(resolved_abs)
            if parent_dir and parent_dir not in roots:
                roots.append(parent_dir)
            return roots

    package_root, role, _ = _package_script_layout(resolved_abs, project_root)
    if package_root and role:
        roots.append(_package_role_root(package_root, role))
        roots.append(package_root)

    if assets_root:
        roots.append(assets_root)
    if project_root and project_root not in roots:
        roots.append(project_root)
    if resolved_abs:
        parent_dir = os.path.dirname(resolved_abs)
        if parent_dir and parent_dir not in roots:
            roots.append(parent_dir)
    return roots


@contextmanager
def temporary_script_import_paths(path: Optional[str]) -> Iterator[None]:
    """Temporarily prepend the relevant import roots for a user script."""
    old_path = sys.path
    temporary = old_path.copy()
    for import_path in reversed(get_script_import_paths(path)):
        if import_path and import_path not in temporary:
            temporary.insert(0, import_path)
    # A concurrent PathFinder keeps the list it began traversing. Do not
    # mutate that snapshot while publishing or retiring author import roots.
    sys.path = temporary
    try:
        yield
    finally:
        sys.path = old_path


def script_file_exists(path: str) -> bool:
    if '_INFERNUX_PLAYER_VFS_PROJECT_ROOT' in os.environ and os.fspath(path).endswith('.pyc'):
        from .platform_player_bootstrap import project_file_exists
        return project_file_exists(path)
    return os.path.isfile(path)


def resolve_script_path(path: Optional[str]) -> Optional[str]:
    """Resolve a possibly relative script path to an absolute path.

    In packaged builds the original ``.py`` sources are compiled to
    ``.pyc`` and removed.  If the resolved ``.py`` path does not exist
    but a corresponding ``.pyc`` does, the ``.pyc`` path is returned
    so that callers transparently load the compiled version.
    """
    if not path:
        return path
    if not os.path.isabs(path) and _context().root:
        path = os.path.join(_context().root, path)
    resolved = _script_path(path)

    # Fallback: .py → .pyc for packaged builds
    if resolved.endswith('.py') and not os.path.exists(resolved):
        pyc = resolved + 'c'
        if script_file_exists(pyc):
            return _script_path(pyc)
    return resolved


def resolve_script_guid_to_path(guid: str) -> Optional[str]:
    """Resolve a script GUID using the build-time manifest.

    In packaged builds the original ``.py`` sources are compiled to
    ``.pyc`` and removed.  The C++ ``AssetDatabase`` cannot register
    ``.pyc`` files, so GUID look-ups return empty.  At build time a
    ``_script_guid_map.json`` manifest is written that maps GUIDs to
    relative ``.pyc`` paths.  This function loads and queries it.
    """
    # An unbound lookup cannot consume the future project's load-once state.
    if not guid or not _context().root:
        return None
    if not _context().guid_manifest_loaded:
        _context().guid_manifest_loaded = True
        if _context().root:
            from infernux.engine.platform_player_bootstrap import project_file_exists, read_project_json

            manifest = os.path.join(_context().root, "_script_guid_map.json")
            if project_file_exists(manifest):
                try:
                    _context().guid_manifest = read_project_json(manifest)
                except (json.JSONDecodeError, OSError) as exc:
                    Debug.log_suppressed("project_context.load_guid_manifest", exc)
    if _context().guid_manifest and guid and guid in _context().guid_manifest:
        rel = _context().guid_manifest[guid]
        if _context().root:
            return os.path.join(_context().root, rel)
    return None
