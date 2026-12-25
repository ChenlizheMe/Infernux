"""Source execution facts for preload-owned Python libraries.

Use Python's normal import machinery, but compile the selected source itself.
Timestamp bytecode caches cannot identify the source of a live data schema.
"""

from __future__ import annotations

import hashlib
import builtins
import importlib.machinery
import importlib.util
import sys
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from types import CodeType, ModuleType

from infernux._compiler.source_metadata import compute_source_records
from infernux.engine.path_utils import is_lexical_path_within, is_path_within, path_key, resolved_path


_import_roots = ContextVar("infernux_source_import_roots", default=())
_executing_sources = ContextVar("infernux_executing_sources", default=())


@dataclass(frozen=True)
class ModuleCode:
    code: CodeType
    source_sha256: str | None
    compute_sources: tuple[tuple[tuple[str, int], tuple[str, int]], ...] = ()

    def execute(self, namespace: dict) -> None:
        if self.compute_sources:
            namespace["__infernux_compute_sources__"] = dict(self.compute_sources)
        exec(self.code, namespace)


_accepted_module_codes = {}


class _PlayerBytecodeLoader(importlib.machinery.SourcelessFileLoader):
    """Use the mounted bytes and keep CPython's bytecode version and header checks."""

    def get_data(self, path):
        from .platform_player_bootstrap import mounted_project_vfs

        registry = mounted_project_vfs(path)
        if registry is not None and registry.exists(path):
            return registry.read_all(path)
        return super().get_data(path)


def prepare_module_code(name, path, *, source=None, code=None, source_key=None):
    """One first-import/stage compiler; published code never consults disk again."""
    if source is None and code is None:
        key = source_key or path_key(path)
        if key in _accepted_module_codes:
            return _accepted_module_codes[key]
    if code is None:
        if source is None and path.endswith('.pyc'):
            return ModuleCode(_PlayerBytecodeLoader(name, path).get_code(name), None)
        if source is None:
            source = importlib.machinery.SourceFileLoader(name, path).get_data(path)
        code = compile(source, path, 'exec', dont_inherit=True)
    if source is None:
        return ModuleCode(code, None)
    raw = source.encode('utf8') if isinstance(source, str) else source
    text = source if isinstance(source, str) else importlib.util.decode_source(source)
    return ModuleCode(code, hashlib.sha256(raw).hexdigest(), tuple(compute_source_records(text).items()))


def publish_module_code(path, value, *, source_key=None):
    key = source_key or path_key(path)
    previous = _accepted_module_codes.get(key)
    _accepted_module_codes[key] = value
    return previous


def restore_module_codes(before):
    for key, previous in before.items():
        if previous is None:
            _accepted_module_codes.pop(key, None)
        else:
            _accepted_module_codes[key] = previous


def retire_module_code(path):
    _accepted_module_codes.pop(path_key(path), None)


def clear_module_codes():
    _accepted_module_codes.clear()


def _is_shared_serializable_source(name, path):
    """Positive host-provider authority, never 'outside project therefore shared'."""
    if not path:
        return False
    from infernux.engine.project_context import _is_engine_package_source, is_preload_python_library
    if is_preload_python_library(path):
        return True
    if name == 'infernux' or name.startswith('infernux.'):
        return _is_engine_package_source(path, sys.modules['infernux'].__path__)
    return False


def remember_source_import(namespace, imported):
    """Copy the provider's execution facts before its live module can change."""
    if not isinstance(imported, ModuleType):
        return
    provider = vars(imported)
    fact = provider.get("__infernux_source__")
    if fact is None:
        return
    facts = provider["__infernux_source_dependencies__"]
    for scope in (namespace, *_executing_sources.get()):
        if not facts.issubset(scope["__infernux_source_dependencies__"]):
            scope["__infernux_source_dependencies__"] |= facts


def remember_source_imports(namespace, absolute, imported, fromlist):
    remember_source_import(namespace, sys.modules.get(absolute))
    end = absolute.find(".")
    while end != -1:
        remember_source_import(namespace, sys.modules.get(absolute[:end]))
        end = absolute.find(".", end + 1)
    for item in fromlist or ():
        exports = (vars(imported).get("__all__", tuple(
            name for name in vars(imported) if not name.startswith("_")
        )) if item == "*" else (item,))
        for export in exports:
            remember_source_import(namespace, vars(imported).get(export))


@contextmanager
def module_source_scope(module, path, source_sha256):
    """Publish facts for the exact source snapshot selected by either loader."""
    from .project_context import script_path_key

    namespace = module.__dict__
    fact = (script_path_key(path), source_sha256)
    namespace.update(__infernux_source__=fact, __infernux_source_dependencies__=frozenset((fact,)))
    remember_source_import(namespace, module)
    token = _executing_sources.set((*_executing_sources.get(), namespace))
    try:
        yield fact[0]
    finally:
        _executing_sources.reset(token)


class SourceFileLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        if self.path.endswith('.pyc'):
            code = _PlayerBytecodeLoader(fullname, self.path).get_code(fullname)
            self.prepared_code = prepare_module_code(fullname, self.path, code=code)
        else:
            source = self.get_data(self.path)
            self.prepared_code = prepare_module_code(fullname, self.path, source=source)
        self.source_sha256 = self.prepared_code.source_sha256
        return self.prepared_code.code

    def get_source(self, fullname):
        return None if self.path.endswith('.pyc') else super().get_source(fullname)

    def exec_module(self, module):
        from infernux.components.serializable_object import (
            _candidate_serializable_scope, _publish_serializable_types,
        )

        from infernux.components.serializable_object import (
            _declaration_catalog, _AUTHOR_SERIALIZABLE_REGISTRY, _SHARED_SERIALIZABLE_REGISTRY,
        )
        catalog = _declaration_catalog(module.__name__, {module.__name__: module})
        module.__infernux_serializable_catalog__ = catalog
        shared = catalog is _SHARED_SERIALIZABLE_REGISTRY
        code = self.get_code(module.__name__)
        namespace = module.__dict__

        def source_import(name, globals=None, locals=None, fromlist=(), level=0):
            imported = builtins.__import__(name, globals, locals, fromlist, level)
            absolute = importlib.util.resolve_name("." * level + name, globals["__package__"]) if level else name
            remember_source_imports(namespace, absolute, imported, fromlist)
            return imported

        module.__builtins__ = dict(vars(builtins), __import__=source_import)
        types = {}
        from infernux.components.value_ownership import value_world
        # _import_roots is the existing Preload provider-import window.
        # Before-own helpers are still source declarations at module exec;
        # the preload() business hook itself retains ordinary caller owner.
        source_module = shared or (catalog is _AUTHOR_SERIALIZABLE_REGISTRY
            and any(is_path_within(self.path, root, allow_root=False) for root in _import_roots.get()))
        with ((value_world(None) if source_module else nullcontext()),
              _candidate_serializable_scope(types, module.__name__),
              module_source_scope(module, self.path, self.source_sha256) as source_key):
            self.prepared_code.execute(namespace)
        _publish_serializable_types(types, {module.__name__})
        module.__infernux_accepted_code__ = self.prepared_code
        publish_module_code(self.path, self.prepared_code, source_key=source_key)
        from infernux.components.script_loader import (
            _class_literal_defaults, _declared_class_literals, _remember_module_literals,
        )
        from .script_closure_reload import remember_closure_code
        _class_literal_defaults.update(_declared_class_literals((module,)))
        _remember_module_literals(module)
        remember_closure_code(module, code)


class _PreloadSourceFinder:
    def __init__(self):
        self.path_finder = importlib.machinery.PathFinder

    def find_spec(self, fullname, path=None, target=None):
        from infernux.engine.project_context import (
            get_project_script_roots, _script_project_root,
        )

        spec = self.path_finder.find_spec(fullname, path, target)
        if (spec is not None
                and isinstance(spec.loader, (importlib.machinery.SourceFileLoader,
                                             importlib.machinery.SourcelessFileLoader))):
            if not _is_shared_serializable_source(fullname, spec.origin):
                source = resolved_path(spec.origin)
                roots = get_project_script_roots(_script_project_root(source))
                if (not any(is_lexical_path_within(source, root, allow_root=False) for root in roots)
                        and not any(is_path_within(source, root, allow_root=False) for root in _import_roots.get())):
                    return spec
            spec.loader = SourceFileLoader(fullname, spec.origin)
        return spec


_finder = _PreloadSourceFinder()


def track_preload_sources() -> None:
    """Keep one PathFinder adapter while any preload owns a Python library."""
    from infernux.engine.project_context import _preload_python_libraries, get_project_root

    active = bool(_preload_python_libraries) or bool(_import_roots.get()) or bool(get_project_root())
    if active and _finder not in sys.meta_path:
        for index, finder in enumerate(sys.meta_path):
            if isinstance(finder, type) and issubclass(finder, importlib.machinery.PathFinder):
                _finder.path_finder = finder
                sys.meta_path.insert(index, _finder)
                break
        else:
            raise RuntimeError("Preload source tracking requires a Python path finder")
    elif not active and _finder in sys.meta_path:
        sys.meta_path.remove(_finder)


@contextmanager
def source_imports(project_root):
    """Also cover helper imports made before own_python_library is declared."""
    token = _import_roots.set((*_import_roots.get(), project_root))
    track_preload_sources()
    try:
        yield
    finally:
        _import_roots.reset(token)
        track_preload_sources()


def validate_loaded_preload_sources(paths) -> None:
    """Reject old live schemas instead of silently restarting active preloads."""
    from infernux.engine.project_context import is_preload_python_library
    from infernux.lib import _Infernux as native

    sources = {path_key(path): path for path in paths}
    hashes = {}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path or not is_preload_python_library(path) or (key := path_key(path)) not in sources:
            continue
        facts = {*getattr(module, "__infernux_source_dependencies__", ()),
                 getattr(module, "__infernux_source__", (key, None))}
        for dependency, expected in facts:
            source_path = sources.get(dependency)
            if source_path is None:
                # The matched host SDK supplies its own Python sources, outside
                # the project's asset catalog. Use the same positive package
                # root authority as the source loader, and still compare the
                # executed snapshot's digest. Project libraries must be built.
                package = sys.modules["infernux"]
                if (is_preload_python_library(dependency) or not any(
                        is_path_within(dependency, root, allow_root=False)
                        for root in package.__path__)):
                    raise RuntimeError(f"Loaded preload dependency is absent from the build: {dependency}")
                source_path = dependency
            if dependency not in hashes:
                with native._FileInput(source_path) as source:
                    hashes[dependency] = source.sha256()
            if expected != hashes[dependency]:
                raise RuntimeError(
                    f"Loaded preload library {path} does not match source {source_path}. "
                    "Reload the owning preload before building."
                )
