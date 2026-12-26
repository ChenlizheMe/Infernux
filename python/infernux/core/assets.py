"""
Asset Manager — Python-side unified asset loading & caching.

Provides a singleton interface for loading GUID-backed managed assets and for
explicitly accessing root-confined loose files.

Usage::

    from infernux.core.assets import AssetManager

    # Load by path
    mat = AssetManager.load("Assets/Materials/gold.mat")

    # Load by GUID
    mat = AssetManager.load_by_guid("a1b2c3d4-e5f6-...")

    # Search (returns GUID-backed managed file handles)
    material_files = AssetManager.find_assets("Assets/Materials/*.mat")
    mat = material_files[0].load()
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import weakref
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from itertools import islice
from pathlib import PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Type

from infernux.core.material import Material
from infernux.core.texture import Texture
from infernux.core.shader import Shader
from infernux.core.mesh import Mesh
from infernux.core.audio_clip import AudioClip
from infernux.core.physic_material import PhysicMaterial
from infernux.core.asset_editor_hooks import asset_editor_observer
from infernux.core.document_store import PathWriteScope
from infernux._source_kinds import is_gpu_source, is_host_python_source, source_extension
from infernux.core.asset_types import (
    SpriteFrame, TextureType,
    IMAGE_EXTENSIONS, SHADER_EXTENSIONS, SHADER_DEPENDENCY_EXTENSIONS,
    SHADER_SOURCE_EXTENSIONS, MATERIAL_EXTENSIONS, AUDIO_EXTENSIONS,
    MESH_EXTENSIONS, FONT_EXTENSIONS,
    ANIMCLIP_EXTENSIONS,
    ANIMCLIP3D_EXTENSIONS,
    ANIMFSM_EXTENSIONS,
    ANIMTIMELINE_EXTENSIONS,
    TIMELINEFSM_EXTENSIONS,
    RENDER_EFFECT_EXTENSIONS,
    PARTICLE_GRAPH_EXTENSIONS,
    PHYSIC_MATERIAL_EXTENSIONS,
)
from infernux.core.animation_clip import AnimationClip
from infernux.core.animation_clip3d import AnimationClip3D
from infernux.core.anim_state_machine import AnimStateMachine
from infernux.core.animation_timeline import AnimationTimeline
from infernux.debug import Debug
from infernux.engine.path_utils import managed_asset_glob_match, path_key, portable_path, resolved_path

if TYPE_CHECKING:
    from infernux.core.document_store import DocumentWriteTicket

# ── Constants ──
_META_SUPPRESSION_TIMEOUT: float = 2.0  # seconds
_DEFAULT_DEBOUNCE_SEC: float = 0.35  # seconds
_RUNTIME_VOLUME_TEXTURE_EXTENSIONS = frozenset({".inxvfield", ".inxsdf"})


@dataclass(slots=True)
class _AssetRevisionState:
    """Monotonic persistence/preview state owned by the unified AssetManager."""

    edit_revision: int = 0
    requested_write_revision: int = 0
    persisted_revision: int = 0
    imported_disk_revision: int = 0
    preview_dependency_revision: int = 0
    expected_file_state: Any = None
    persisted_file_state: Any = None
    content_token: str = ""
    commit_chain_token: str = ""


@dataclass(slots=True)
class _PendingDocumentWrite:
    path: str
    ticket: DocumentWriteTicket
    edit_revision: int = 0
    requested_write_revision: int = 0
    commit_token: str = ""
    content_token: str = ""
    file_path: str = ""
    document_id: str = ""
    imported_disk_revision: int = 0
    callback: Optional[Callable[[str], None]] = None


@dataclass(slots=True)
class _SelfWriteCommit:
    """The last exact publication that a watcher may acknowledge."""

    ticket: DocumentWriteTicket | None
    commit_token: str
    content_token: str
    file_state: Any = None


@dataclass(frozen=True, slots=True, repr=False)
class AssetFile:
    """Opaque handle for one managed file returned by an asset query.

    The GUID remains an engine-owned identity.  Gameplay receives a loadable
    file handle instead of the catalog key so Editor and Player use the same
    API without making GUID strings part of ordinary file-query code.
    """

    _guid: str

    def __post_init__(self) -> None:
        guid = self._guid.strip() if isinstance(self._guid, str) else ""
        if not guid:
            raise ValueError("AssetFile requires a non-empty GUID")
        object.__setattr__(self, "_guid", guid)

    def __repr__(self) -> str:
        return "AssetFile()"

    def load(self, asset_type: Optional[Type] = None) -> Optional[Any]:
        """Load the managed asset represented by this immutable handle."""
        return AssetManager.load_by_guid(self._guid, asset_type=asset_type)

    def _read_path(self) -> str:
        """Resolve the current payload without exposing its catalog identity."""
        from infernux.application import Application

        if Application.is_player():
            from infernux.engine.project_context import resolve_runtime_asset_guid

            path = resolve_runtime_asset_guid(self._guid)
            if not path:
                raise FileNotFoundError("Managed asset file is not available")
            return path

        path = AssetManager._get_path_from_guid(self._guid)
        if not path:
            raise FileNotFoundError("Managed asset file is not available")
        project_root = Application.data_path()
        if not project_root:
            raise RuntimeError("Managed asset access requires an active Editor project")
        assets_root = os.path.join(project_root, "Assets")
        candidate = resolved_path(path)
        from infernux.engine.path_utils import is_lexical_path_within

        if not is_lexical_path_within(candidate, assets_root, allow_root=False):
            raise PermissionError("Managed asset file resolves outside Assets")
        return candidate

    def read_bytes(self) -> bytes:
        """Read the current managed payload while retaining GUID identity."""
        path = self._read_path()
        from infernux.engine.platform_player_bootstrap import read_project_bytes

        return read_project_bytes(path)

    def read_text(self, encoding: str = "utf-8") -> str:
        """Decode the current managed payload as text."""
        return self.read_bytes().decode(encoding)


@dataclass(frozen=True, slots=True)
class _SpriteSheet:
    revision: tuple[int, int]
    width: int
    height: int
    frames: tuple[SpriteFrame, ...]
    by_id: Mapping[str, SpriteFrame]


class _AssetReferenceRevision:
    """The cache generation shared by live references to one asset GUID."""

    __slots__ = ("current", "__weakref__")

    def __init__(self):
        self.current = True

    def __deepcopy__(self, memo):
        return self


class AssetManager:
    """Python-side asset loading & caching manager (singleton pattern).

    Integrates with the C++ AssetDatabase for GUID ↔ path resolution
    and caches loaded assets via weak references.
    """

    # Weak-ref cache: guid → weakref to loaded Python wrapper
    _cache: Dict[str, weakref.ref] = {}
    _reference_revisions = weakref.WeakValueDictionary()

    # Runtime DataAsset values live in their actual World's Python companion;
    # this Host catalog keeps authored wrappers and immutable resource publications.

    # Bounded LRU cache for textures: guid → Texture (OrderedDict capped at _MAX_TEXTURE_CACHE_ENTRIES).
    # _cache keeps weak references to externally owned textures.
    _MAX_TEXTURE_CACHE_ENTRIES: int = 256
    _texture_cache: Dict[str, Any] = OrderedDict()
    _sprite_sheets: OrderedDict[str, _SpriteSheet] = OrderedDict()

    # Defer native texture eviction until after drawing.
    # ImGui callbacks can apply import settings while scene updates or
    # destruction are still pending.
    _pending_gpu_texture_reloads: Dict[str, str] = {}
    _pending_gpu_texture_reloads_lock = threading.Lock()

    # Reference to the C++ AssetDatabase (set during engine init)
    _asset_database = None

    # Reference to engine for resource pipeline
    _engine = None

    # Debounced save scheduler: key -> {deadline: float, save_fn: callable}
    _scheduled_saves: Dict[str, Dict[str, Any]] = {}

    # Category -> strategy callables
    _import_apply_handlers: Dict[str, Callable[[str, object], bool]] = {}
    _save_handlers: Dict[str, Callable[[object], object]] = {}
    _execution_strategies_initialized: bool = False

    # Pre-captured material JSON snapshots for async save.
    # Key = normalized file path, value = serialized JSON string.
    _material_save_snapshots: Dict[str, str] = {}

    # JSON snapshots are captured on the main thread, while DocumentStore owns
    # coalescing and atomic IO on native worker threads.
    _render_effect_save_snapshots: Dict[str, str] = {}
    _document_save_expected_states: Dict[str, Any] = {}
    _document_write_metadata: Dict[str, Dict[str, Any]] = {}
    _asset_revision_states: Dict[str, _AssetRevisionState] = {}
    # Keep every ticket, including a ticket superseded by a newer queued
    # generation. This queue is the sole owner of pending document writes.
    _pending_document_write_records: Dict[str, list[_PendingDocumentWrite]] = {}
    _self_write_commits: Dict[str, list[_SelfWriteCommit]] = {}

    # Cached reference to C++ AssetRegistry singleton
    _registry = None

    # Paths for which .meta-watcher notifications should be suppressed.
    # Maps normalized path → expiry time (monotonic).  The Apply flow already
    # handles the reload synchronously, so all watcher events that arrive
    # within the window are redundant (Windows may fire >1 event per write).
    _meta_write_suppression: Dict[str, float] = {}
    _watcher_echo_suppression: Dict[
        tuple[str, str, str],
        tuple[int, int, int] | None,
    ] = {}
    _pending_model_instance_sync: Dict[str, tuple[int, float | None]] = {}
    # A dependency error may outlive its file. Accepted compiler receipts
    # resolve it when all of its rejected consumers have been repaired.
    _shader_diagnostic_roots: Dict[str, tuple[str, frozenset[str]]] = {}
    _shader_refresh_diagnostics: set[str] = set()
    _rejected_refreshed_shader_sources: set[str] = set()

    @classmethod
    def initialize(cls, engine) -> None:
        """Initialize the AssetManager with the engine.

        Called once during engine startup. Sets up the C++ AssetDatabase
        reference and AssetRegistry for unified asset management.
        """
        native = getattr(engine, "_engine", engine)
        if native is None or not hasattr(native, "get_asset_database"):
            raise RuntimeError("AssetManager requires an initialized native engine")
        database = native.get_asset_database()
        if database is None:
            raise RuntimeError("AssetManager requires an initialized AssetDatabase")

        from infernux.lib import AssetRegistry

        registry = AssetRegistry.instance()
        if registry is None:
            raise RuntimeError("AssetManager requires the native AssetRegistry")
        cls._engine = engine
        cls._asset_database = database
        cls._registry = registry

    @classmethod
    def require_asset_database(cls):
        """Return the process AssetDatabase or fail on invalid engine lifecycle."""
        if cls._asset_database is None:
            raise RuntimeError("AssetManager is not initialized with an AssetDatabase")
        return cls._asset_database

    @classmethod
    def release_engine(cls, engine=None) -> None:
        """Drop every project/native reference before its Engine is destroyed."""
        if engine is not None and cls._engine is not engine:
            return
        cls.flush()
        with cls._pending_gpu_texture_reloads_lock:
            cls._pending_gpu_texture_reloads.clear()
        cls._scheduled_saves.clear()
        cls._material_save_snapshots.clear()
        cls._render_effect_save_snapshots.clear()
        cls._document_save_expected_states.clear()
        cls._document_write_metadata.clear()
        cls._asset_revision_states.clear()
        cls._pending_document_write_records.clear()
        cls._self_write_commits.clear()
        from infernux.core.document_store import DocumentStore

        DocumentStore.release_publication_watches()
        cls._meta_write_suppression.clear()
        cls._watcher_echo_suppression.clear()
        cls._pending_model_instance_sync.clear()
        cls._shader_diagnostic_roots.clear()
        cls._clear_shader_refresh_diagnostics()
        cls._rejected_refreshed_shader_sources.clear()
        Shader._clear_runtime_publications()
        cls._asset_database = None
        cls._registry = None
        cls._engine = None

    @classmethod
    def refresh_pending(cls) -> bool:
        """Return whether the native catalog is scanning or committing.

        Published query snapshots remain readable during refresh, but asset
        mutation APIs are intentionally unavailable until the atomic commit
        completes. Runtime product builders use this as a readiness gate.
        """
        database = cls._asset_database
        if database is None:
            return False
        try:
            return bool(database.refresh_pending)
        except (AttributeError, RuntimeError):
            return False

    @classmethod
    def load(
        cls,
        path: str,
        asset_type: Optional[Type] = None,
        *,
        raw_filesystem: bool = False,
    ) -> Optional[Any]:
        """Load a managed asset, or acquire an explicitly loose-file handle.

        Supports: .mat (Material)
        More types will be added as wrappers are implemented.

        Args:
            path: An asset GUID or an authored path below ``Assets``. Authored
                paths are resolved to GUIDs before the asset is loaded in both
                Editor and Player.
            asset_type: Optional type hint. If None, inferred from extension.
            raw_filesystem: Opt into loose-file access.  The returned
                :class:`SandboxPath` is rooted at the project ``Assets``
                directory in Editor and beside the executable in Player.

        Returns:
            The loaded asset wrapper, or None if loading failed.
        """
        if raw_filesystem:
            if asset_type is not None:
                raise TypeError("asset_type is not used for raw filesystem handles")
            from infernux.core.sandbox_files import SandboxPath

            return SandboxPath.create(path)

        guid = cls._managed_guid(path)
        if not guid:
            return None
        return cls.load_by_guid(guid, asset_type=asset_type)

    @classmethod
    def load_by_guid(cls, guid: str, asset_type: Optional[Type] = None) -> Optional[Any]:
        """Load an asset by its GUID.

        ParticleGraph and ParticleScript assets return their cooked
        ``ParticleArtifact`` in Player. Editor loading returns the authoring
        ``ParticleGraphAsset``.

        Args:
            guid: The asset GUID string.
            asset_type: Optional type hint.

        Returns:
            The loaded asset wrapper, or None.
        """
        if cls._current_asset_error(guid):
            cls.invalidate(guid)
            return None
        cached = cls._get_cached(guid)
        if cached is not None:
            return cached

        # Editor resolves through its live database. Player resolves the same
        # GUID through the immutable cooked catalog and never consults an
        # authored source path.
        from infernux.application import Application

        player = Application.is_player()
        if player:
            from infernux.engine.project_context import resolve_runtime_asset_guid, runtime_asset_extension

            path = resolve_runtime_asset_guid(guid)
            # Cooked documents share an extension. The catalog retains the
            # authored asset type; never guess it from the cooked filename.
            ext = runtime_asset_extension(guid)
        else:
            path = cls._get_path_from_guid(guid)
            ext = source_extension(path or "")
        if not path:
            return None

        try:
            if player and (ext in PARTICLE_GRAPH_EXTENSIONS or ext == ".particle.py"):
                from infernux.particle.artifact import ParticleArtifactRegistry

                asset = ParticleArtifactRegistry.get(guid=guid)
                if asset is None:
                    asset = ParticleArtifactRegistry.load_runtime_reference(guid=guid)
            else:
                resolved_type = asset_type or (
                    AnimationClip3D if "::subanim:" in path else cls._type_from_extension(ext)
                )
                if resolved_type is Texture:
                    asset = Texture._load_asset(guid)
                elif resolved_type is AnimationClip3D and "::subanim:" in path:
                    asset = AnimationClip3D._load_imported_guid(guid, path, cls.require_asset_database())
                else:
                    asset = cls._load_by_type(path, resolved_type, guid=guid)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            error = f"Runtime load failed: {exc}"
            if player:
                from infernux.debug import Debug
                Debug.log_error(error, source_file=path)
            else:
                cls._report_import_failure(path, error, guid=guid, runtime=True)
            return None
        if asset is not None:
            if hasattr(asset, "_guid"):
                try:
                    asset._guid = guid
                except (AttributeError, TypeError):
                    # Some asset wrappers expose _guid as a property without
                    # a setter; the underlying GUID lookup still works via the
                    # cache key, so a missing setter is benign here.
                    pass
            cls._put_cache(guid, asset)
        return asset

    @classmethod
    def find_assets(
        cls,
        pattern: str,
        asset_type: Optional[Type] = None,
        *,
        raw_filesystem: bool = False,
    ) -> List[Any]:
        """Query the published asset catalog or explicitly sandboxed loose files.

        Args:
            pattern: Exact asset path or GUID, or a case-insensitive glob.
                Exact paths follow platform filesystem identity. Use a
                sandbox-relative glob when ``raw_filesystem`` is true.
            asset_type: If specified, filter by type.
            raw_filesystem: Query real files rather than the asset database.

        Returns:
            Managed mode returns GUID-backed :class:`AssetFile` handles. Raw mode returns
            :class:`SandboxPath` handles. Managed searches never inspect source files;
            external changes appear after catalog publication. Reading/loading a
            result accesses its payload. Player queries use the build-frozen index.
        """
        if raw_filesystem:
            if asset_type is not None:
                raise TypeError("asset_type is not used for raw filesystem queries")
            from infernux.core.sandbox_files import find_sandbox_paths

            return find_sandbox_paths(pattern)

        token = str(pattern or "").strip()
        if not token:
            return []
        portable_token = token.replace("\\", "/")
        has_glob = any(char in token for char in "*?[")
        guid_query = not has_glob and not cls._looks_like_asset_path(token)
        if not guid_query and (
            not portable_token.casefold().startswith("assets/")
            and portable_token.casefold() != "assets"
        ):
            raise ValueError(
                "managed asset queries must use a GUID or full Assets/... path"
            )
        if not guid_query:
            cls._validate_author_asset_pattern(token)

        from infernux.application import Application

        if Application.is_player():
            from infernux.engine.project_context import (
                query_runtime_asset_guids,
                runtime_asset_extension,
            )

            results = list(query_runtime_asset_guids(token))
            if asset_type is None:
                return [AssetFile(guid) for guid in results]
            results = [
                guid for guid in results
                if cls._type_from_extension(
                    runtime_asset_extension(guid)
                ) == asset_type
            ]
            return [AssetFile(guid) for guid in results]

        database = cls.require_asset_database()
        if guid_query:
            entries = [(token, database.get_path_from_guid(token))]
        else:
            project_root = Application.data_path()
            if not project_root:
                return []
            assets_root = os.path.join(project_root, "Assets")
            if has_glob:
                entries = ((guid, database.get_path_from_guid(guid)) for guid in database.get_all_guids())
            else:
                candidate = os.path.join(assets_root, *portable_token.split("/")[1:])
                guid = database.get_guid_from_catalog_path(candidate)
                if guid:
                    entries = [(guid, database.get_path_from_guid(guid))]
                else:
                    entries = [(entry["guid"], entry["path"]) for entry in database.get_directory_catalog(candidate)]
        results: list[str] = []
        from infernux.engine.path_utils import relative_path

        for guid, path in entries:
            if not path or "::" in path:
                continue
            if asset_type is not None and cls._type_from_extension(source_extension(path)) != asset_type:
                continue
            if has_glob:
                try:
                    logical = ("Assets/" + relative_path(path, assets_root, resolve=False)
                               if os.path.isabs(path) else portable_path(path))
                except ValueError:
                    continue  # Built-in and package assets are outside this Assets query.
                if not managed_asset_glob_match(logical, portable_token):
                    continue
            results.append(str(guid))
        return [AssetFile(guid) for guid in sorted(results)]

    @staticmethod
    def _looks_like_asset_path(value: str) -> bool:
        token = str(value or "").strip()
        return (
            token in {".", ".."}
            or token.replace("\\", "/").casefold() == "assets"
            or token.replace("\\", "/").casefold().startswith("assets/")
            or os.path.isabs(token)
            or bool(PureWindowsPath(token).anchor)
            or "/" in token
            or "\\" in token
            or bool(os.path.splitext(token)[1])
        )

    @staticmethod
    def _validate_author_asset_pattern(pattern: str) -> None:
        portable = pattern.replace("\\", "/")
        if (
            os.path.isabs(pattern)
            or PurePosixPath(pattern).is_absolute()
            or bool(PureWindowsPath(pattern).anchor)
        ):
            raise ValueError("asset query patterns must stay below Assets")
        parts = portable.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("asset query patterns must stay below Assets")
        if (
            portable.casefold() != "assets"
            and not portable.casefold().startswith("assets/")
        ):
            raise ValueError("asset query patterns must be Assets-relative")

    @classmethod
    def _managed_guid(cls, value: str) -> str:
        """Resolve a GUID or authored path to one authoritative GUID identity."""
        token = str(value or "").strip()
        if not token:
            return ""
        is_asset_path = cls._looks_like_asset_path(token)
        if is_asset_path:
            cls._validate_author_asset_pattern(token)
            token = "Assets" + token.replace("\\", "/")[len("assets"):]
        from infernux.application import Application

        if Application.is_player():
            from infernux.engine.project_context import (
                query_runtime_asset_guids,
                resolve_runtime_asset_guid,
            )

            if not is_asset_path:
                return token if resolve_runtime_asset_guid(token) else ""
            guids = query_runtime_asset_guids(token, exact=True)
            if len(guids) > 1:
                raise RuntimeError(f"Player asset path is ambiguous: {token}")
            return guids[0] if guids else ""

        database = cls.require_asset_database()
        if not is_asset_path:
            return token if database.get_path_from_guid(token) else ""

        project_root = Application.data_path()
        if not project_root:
            return ""
        candidate = os.path.join(project_root, *token.replace("\\", "/").split("/"))
        guid = database.get_guid_from_path(candidate)
        return str(guid) if guid else ""

    @classmethod
    def _reference_revision(cls, guid: str) -> _AssetReferenceRevision:
        revision = cls._reference_revisions.get(guid)
        if revision is None:
            revision = _AssetReferenceRevision()
            cls._reference_revisions[guid] = revision
        return revision

    @classmethod
    def _sprite_sheet(cls, guid: str) -> _SpriteSheet | None:
        """Share validated frame tables, never a renderer's selection or material."""
        from infernux.lib import AssetDependencyGraph
        from infernux.core.asset_types import TextureImportSettings, read_asset_metadata

        database = cls.require_asset_database()
        revision = (database.catalog_generation, AssetDependencyGraph.instance().get_content_revision(guid))
        sheets = cls._sprite_sheets
        sheet = sheets.get(guid)
        if sheet is not None and sheet.revision == revision:
            sheets.move_to_end(guid)
            return sheet
        path = database.get_path_from_guid(guid)
        if not path:
            return None
        metadata = read_asset_metadata(path, guid=guid)
        if metadata is None:
            return None
        settings = TextureImportSettings.from_dict(metadata)
        frames = tuple(settings.sprite_frames) if settings.texture_type is TextureType.SPRITE else ()
        sheet = _SpriteSheet(
            revision, int(metadata.get("width", 0)), int(metadata.get("height", 0)),
            frames, MappingProxyType({frame.stable_id: frame for frame in frames}),
        )
        sheets[guid] = sheet
        sheets.move_to_end(guid)
        if len(sheets) > cls._MAX_TEXTURE_CACHE_ENTRIES:
            sheets.popitem(last=False)
        return sheet

    @classmethod
    def invalidate(cls, guid: str) -> None:
        """Invalidate a cached asset (e.g. on file change).

        Args:
            guid: GUID of the asset to invalidate.
        """
        cls._cache.pop(guid, None)
        cls._texture_cache.pop(guid, None)
        cls._sprite_sheets.pop(guid, None)
        revision = cls._reference_revisions.pop(guid, None)
        if revision is not None:
            revision.current = False

    @classmethod
    def invalidate_path(cls, path: str) -> None:
        """Invalidate a cached asset by path."""
        guid = cls._get_guid_from_path(path)
        if guid:
            cls.invalidate(guid)

    @classmethod
    def flush(cls) -> None:
        """Clear all cached assets."""
        cls._cache.clear()
        cls._texture_cache.clear()
        cls._sprite_sheets.clear()
        for revision in cls._reference_revisions.values():
            revision.current = False
        cls._reference_revisions.clear()
        runtime_cache = cls._runtime_data_asset_cache()
        if runtime_cache is not None:
            runtime_cache.clear()

    @classmethod
    def _runtime_data_asset_cache(cls):
        from infernux.engine.runtime_worlds import current_world_runtime
        domain = current_world_runtime()
        return domain.data_assets if domain is not None else None

    # ======================================================================
    # Unified execution APIs (Inspector-facing)
    # ======================================================================

    @classmethod
    def register_import_strategy(cls, asset_category: str, apply_fn: Callable[[str, object], bool]):
        """Register import-settings apply function for an asset category."""
        cls._import_apply_handlers[asset_category] = apply_fn

    @classmethod
    def register_save_strategy(cls, asset_category: str, save_fn: Callable[[object], object]):
        """Register save function for an editable asset category."""
        cls._save_handlers[asset_category] = save_fn

    @classmethod
    def _ensure_execution_strategies(cls):
        if cls._execution_strategies_initialized:
            return

        cls.register_save_strategy("material", cls._save_material_resource)
        cls.register_save_strategy("data_asset", lambda resource: resource.save() is not False)
        cls.register_save_strategy("render_effect", cls._save_render_effect_resource)
        cls.register_save_strategy("physic_material", lambda resource: resource.save() is not False)
        cls.register_save_strategy("render_texture", lambda resource: resource.save() is not False)
        cls.register_save_strategy("animclip", cls._save_animclip_resource)
        cls.register_save_strategy("animclip3d", cls._save_animclip3d_resource)
        cls.register_save_strategy("animfsm", cls._save_animfsm_resource)
        cls.register_save_strategy("animtimeline", cls._save_animtimeline_resource)
        cls.register_save_strategy("timelinefsm", cls._save_animfsm_resource)

        cls._execution_strategies_initialized = True

    @staticmethod
    def _import_settings_document(asset_category: str, path: str, settings_obj) -> dict | None:
        from infernux.core.asset_types import (
            AudioImportSettings, MeshImportSettings, TextureImportSettings, _canonical_texture_import_settings,
        )

        if asset_category == "texture":
            settings = TextureImportSettings.from_dict(settings_obj.to_dict())
            return _canonical_texture_import_settings(path, settings).to_dict()
        if asset_category == "audio":
            return AudioImportSettings.from_dict(settings_obj.to_dict()).to_dict()
        if asset_category == "mesh":
            return MeshImportSettings.from_dict(settings_obj.to_dict()).to_dict()
        return None

    @classmethod
    def apply_import_settings(cls, asset_category: str, path: str, settings_obj) -> bool:
        """Apply import settings by category and trigger reimport in one unified step."""
        cls._ensure_execution_strategies()

        snapshot = cls._import_settings_document(asset_category, path, settings_obj)
        if snapshot is not None:
            return bool(cls.reimport_asset(path, import_settings=snapshot))

        apply_fn = cls._import_apply_handlers.get(asset_category)
        if apply_fn is None:
            return False

        # Import-settings writes go through DocumentStore atomic replace of the
        # .meta sidecar; suppress only META_DELETED echoes for that path.
        cls._suppress_meta_watcher(path)

        ok = apply_fn(path, settings_obj)
        if not ok:
            cls._meta_write_suppression.pop(cls._normalize_asset_path(path), None)
            return False
        if cls.reimport_asset(path):
            return True
        cls._meta_write_suppression.pop(cls._normalize_asset_path(path), None)
        return False

    @classmethod
    def begin_model_reimport(cls, path: str, settings_obj):
        category = "texture" if "::subtex:" in path else "mesh"
        return cls.begin_import_settings_apply(category, path, settings_obj)

    @classmethod
    def begin_import_settings_apply(cls, category: str, path: str, settings_obj):
        """Submit an immutable settings snapshot to the catalog's Apply queue."""
        from infernux.engine.interaction import action_origin_scope, current_action_origin

        database = cls._mutation_database()
        snapshot = cls._import_settings_document(category, path, settings_obj)
        if snapshot is None:
            raise ValueError(f"unsupported import settings category: {category}")
        origin = current_action_origin()

        def on_published(result, old_version, old_scale):
            with action_origin_scope(origin):
                cls._suppress_meta_watcher(result.path)
                published = cls._publish_reimport_result(
                    result.path, result, database=database, suppress_watcher_echo=False,
                    model_baseline=(old_version, old_scale), source_unchanged=True,
                )
                if not published:
                    raise RuntimeError(published.error)

        database.begin_model_reimport(path, snapshot, on_published=on_published)
        return database

    @classmethod
    def poll_model_reimport(cls, database):
        """Poll the owner-thread result of a model Apply."""
        return database.try_commit_model_reimport()

    @classmethod
    def _resident_model_baseline(cls, guid: str) -> tuple[int, float | None]:
        if not guid:
            return (0, None)
        registry = cls._get_registry()
        mesh = registry.get_mesh(guid)
        return (registry.get_asset_version(guid), float(mesh.imported_scale)) if mesh is not None else (0, None)

    @classmethod
    def _mutation_database(cls, database=None):
        result = database if database is not None else cls._asset_database
        if result is None:
            raise RuntimeError("AssetManager requires an initialized AssetDatabase")
        return result

    @staticmethod
    def _mutation_failure(operation: str, path: str, error_code, error: str, *, guid: str = "", previous_path: str = ""):
        from infernux.lib import AssetMutationResult

        result = AssetMutationResult()
        result.operation = operation
        result.path = path
        result.previous_path = previous_path
        result.guid = guid
        result.error_code = error_code
        result.error = error
        return result

    @classmethod
    def _suppress_meta_watcher(cls, path: str) -> None:
        """Ignore transient META_DELETED echoes from DocumentStore meta writes."""
        normalized = cls._normalize_asset_path(path)
        if normalized:
            cls._meta_write_suppression[normalized] = time.monotonic() + _META_SUPPRESSION_TIMEOUT

    @classmethod
    def _submit_internal_script_change(
        cls,
        path: str,
        *,
        catalog_event: str | None,
    ) -> None:
        """Feed successful internal Python mutations into the shared collector.

        Asset mutations suppress their matching watchdog echo, so ordinary
        Host Python files need an explicit ingress here. Static GPU and
        particle sources remain with their respective compilers.
        """
        if not is_host_python_source(path):
            return
        # A lost script-change event silently breaks component/script refresh;
        # failures here must surface instead of being suppressed.
        from infernux.engine.interaction import current_action_origin
        from infernux.engine.resources_manager import ResourcesManager

        action_origin = current_action_origin()
        origin_value = getattr(action_origin, "value", str(action_origin))
        collector_origin = {
            "automation": "automation",
            "external": "watchdog",
        }.get(origin_value, "editor")
        manager = ResourcesManager.instance()
        if manager is not None:
            manager.submit_script_change(
                path,
                origin=collector_origin,
                catalog_event=catalog_event,
                change_kind=catalog_event or "modified",
            )

    @classmethod
    def import_asset(cls, path: str, *, database=None, suppress_watcher_echo: bool = True, write_scope=None):
        """Import one new asset and publish its editor-visible creation."""
        return cls._import_asset(path, database, suppress_watcher_echo, write_scope)

    @classmethod
    def _import_project_asset(cls, path: str, database, *, write_scope=None):
        """Register a Project command's asset before its GPU program is ready."""
        shader_handler = None
        if source_extension(path) in SHADER_EXTENSIONS | SHADER_DEPENDENCY_EXTENSIONS:
            shader_handler = cls._editor_shader_handler(database)
        if shader_handler is None:
            return cls.import_asset(path, database=database, write_scope=write_scope)
        return cls._import_asset(path, database, True, write_scope, shader_handler=shader_handler)

    @staticmethod
    def _editor_shader_handler(database):
        from infernux.engine.resources_manager import ResourcesManager

        manager = ResourcesManager.instance()
        return manager._shader_import_handler(database) if manager is not None else None

    @classmethod
    def _queue_project_shader_edit(cls, path: str, database) -> bool:
        if source_extension(path) not in SHADER_EXTENSIONS | SHADER_DEPENDENCY_EXTENSIONS:
            return False
        handler = cls._editor_shader_handler(database)
        if handler is None:
            return False
        handler.submit_project_shader_edit(path)
        return True

    @classmethod
    def _import_asset(cls, path, database, suppress_watcher_echo, write_scope, *, shader_handler=None):
        asset_database = cls._mutation_database(database)
        # Meta sidecars are written through DocumentStore atomic replace, which
        # briefly deletes the previous .meta and must not trigger rebuild work.
        cls._suppress_meta_watcher(path)
        result = asset_database.import_asset(path, write_scope=write_scope or PathWriteScope())
        if not result:
            if not result.database_committed:
                cls._meta_write_suppression.pop(cls._normalize_asset_path(path), None)
            if not cls._publish_shader_import_failure(path, result):
                cls._report_import_failure(path, result.error, guid=result.guid, database=asset_database)
            return result

        native = cls._native_engine() if shader_handler is not None else None
        shader_pending = native is not None and native.has_renderer
        if shader_pending:
            shader_handler.prepare_registered_shader(path, result.guid)
        return cls._publish_import_result(
            path, result, database=asset_database, suppress_watcher_echo=suppress_watcher_echo,
            write_scope=write_scope, shader_pending=shader_pending,
        )

    @classmethod
    def _report_import_failure(cls, path, error, *, guid="", database=None, runtime=False) -> None:
        """Publish a failed import through the shared asset-error presenter."""
        from infernux.application import Application

        database = database if database is not None else cls._asset_database
        if not guid and database is not None:
            guid = database.get_guid_from_path(path)
        if guid:
            cls.invalidate(guid)
            if runtime and database is not None:
                database.report_runtime_load_failure(guid, error)
        if Application.is_player():
            from infernux.debug import Debug

            Debug.log_error(f"Asset load failed for {path}: {error}")
            return

        observer = asset_editor_observer()
        if observer is not None:
            observer.invalidate_resource_preview(path)
        cls._invalidate_font_ui_cache(path)
        from infernux.core.asset_load_reporting import report_asset_load_error

        report_asset_load_error(path, error)

    @classmethod
    def _publish_import_result(cls, path, result, *, database, suppress_watcher_echo, write_scope=None,
                               shader_reload=None, shader_pending=False):
        if shader_pending:
            shader_error = ""
        elif shader_reload is None:
            shader_error = cls._compile_shader_dependency_runtime(path)
        else:
            native, shader_error = shader_reload
            cls._publish_shader_compile_result(path, shader_error, native)
        if shader_error:
            from infernux.lib import AssetMutationErrorCode
            result.succeeded = False
            result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
            result.error = shader_error
            cls._invalidate_project_panel_cache()
            return result

        effect_error = cls._compile_render_effect_runtime(path, result.guid, database=database)
        if effect_error:
            from infernux.lib import AssetMutationErrorCode

            result.succeeded = False
            result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
            result.error = effect_error
            return result
        particle_error = cls._compile_particle_runtime(
            path,
            result.guid,
            database=database,
            write_scope=write_scope,
        )
        if particle_error:
            from infernux.lib import AssetMutationErrorCode

            result.succeeded = False
            result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
            result.error = particle_error
            return result
        if suppress_watcher_echo:
            cls._suppress_watcher_echo("created", path)
        if shader_reload is not None:
            cls.note_imported_disk_change(path, capture_file_state=False)
        cls._invalidate_shader_authoring_cache(path)
        cls._invalidate_project_panel_cache()
        cls._prime_material_preview(path)
        cls._publish_asset_content_change(path, "created", guid=result.guid)
        if suppress_watcher_echo:
            cls._submit_internal_script_change(path, catalog_event="created")
        return result

    @classmethod
    def reimport_asset(cls, path: str, *, database=None, suppress_watcher_echo: bool = True,
                       import_settings=None):
        """Reimport through AssetDatabase, then refresh any loaded runtime copy."""
        asset_database = cls._mutation_database(database)
        guid = asset_database.get_guid_from_path(path)
        if not guid:
            from infernux.lib import AssetMutationErrorCode
            return cls._mutation_failure(
                "reimport", path, AssetMutationErrorCode.NOT_FOUND, "asset is not registered"
            )

        from infernux.lib import ResourceType
        metadata = asset_database.get_meta_by_guid(guid)
        model_baseline = (
            cls._resident_model_baseline(guid)
            if metadata is not None and metadata.get_resource_type() == ResourceType.Mesh else (0, None)
        )
        runtime = cls._reimport_shader_runtime(path, metadata)

        # Persist metadata before touching runtime state. Pre-reload used to run
        # first and could abort reimport (and meta rebuild) on transient IO races
        # while DocumentStore was still publishing the asset or its .meta sidecar.
        cls._suppress_meta_watcher(path)
        registry = cls._get_registry()
        before_version = None
        if registry is not None and registry.is_loaded(guid):
            before_version = registry.get_asset_residency(guid).runtime_version
        result = (asset_database.reimport_asset(path) if import_settings is None
                  else asset_database.reimport_asset(path, settings=import_settings))
        if not result:
            cls._meta_write_suppression.pop(cls._normalize_asset_path(path), None)
            # A rejected settings Apply did not replace the source metadata or
            # its cooked publication. Marking that committed asset unavailable
            # would discard a valid model because an unpublished draft failed.
            # The native Apply reports its error; the caller retains the draft.
            if (import_settings is None or result.database_committed) and not cls._publish_shader_import_failure(
                path, result
            ):
                cls._report_import_failure(path, result.error, guid=guid, database=asset_database)
            return result
        runtime_already_reloaded = bool(
            before_version is not None and registry is not None
            and registry.is_loaded(guid)
            and registry.get_asset_residency(guid).runtime_version != before_version
        )

        if "::subtex:" in path:
            path = result.path
            cls._suppress_meta_watcher(path)
        return cls._publish_reimport_result(
            path, result, database=asset_database, suppress_watcher_echo=suppress_watcher_echo,
            model_baseline=model_baseline, source_unchanged=import_settings is not None,
            runtime_already_reloaded=runtime_already_reloaded, **runtime,
        )

    @classmethod
    def _reimport_shader_runtime(cls, path, metadata):
        ext = source_extension(path)
        previous_shader_id = ""
        if ext in SHADER_EXTENSIONS and metadata is not None and metadata.has_key("shader_id"):
            previous_shader_id = metadata.get_string("shader_id")
        native = cls._native_engine()
        return dict(native=native, previous_shader_id=previous_shader_id,
                    has_shader_runtime=bool((ext in SHADER_SOURCE_EXTENSIONS or is_gpu_source(path))
                                            and native is not None and native.has_renderer))

    @classmethod
    def _publish_reimport_result(cls, path, result, *, database, suppress_watcher_echo=True,
                                 native=None, has_shader_runtime=False, previous_shader_id="",
                                 model_baseline=(0, None), source_unchanged=False, capture_file_state=True,
                                 runtime_already_reloaded=False, shader_reload_error=None):
        from infernux.lib import ResourceType

        guid = result.guid
        ext = os.path.splitext(path)[1].lower()
        is_mesh = result.resource_type == ResourceType.Mesh
        is_ordinary_script = is_host_python_source(path)
        if is_ordinary_script:
            # Ordinary scripts have their own validated collector and atomic
            # class-publication transaction. Broadcasting the same edit to
            # every generic asset/preview listener first made source saves pay
            # for two independent invalidation graphs on the main thread.
            # Their exact bytes and SHA-256 revision are already captured by
            # ScriptChangeCollector; the asset revision ledger exists for
            # persisted document/preview products and would hash the same
            # Python source a second time.
            cls.invalidate(guid)
            if suppress_watcher_echo:
                cls._suppress_watcher_echo("modified", path)
                cls._submit_internal_script_change(path, catalog_event="modified")
            return result

        effect_error = cls._compile_render_effect_runtime(path, guid, database=database)
        if effect_error:
            from infernux.lib import AssetMutationErrorCode

            result.succeeded = False
            result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
            result.error = effect_error
            return result
        particle_error = cls._compile_particle_runtime(
            path,
            guid,
            database=database,
        )
        if particle_error:
            from infernux.lib import AssetMutationErrorCode

            result.succeeded = False
            result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
            result.error = particle_error
            return result

        if has_shader_runtime:
            error = (native.reload_shader_runtime(path, previous_shader_id)
                     if shader_reload_error is None else shader_reload_error)
            cls._publish_shader_compile_result(path, error, native)
            if error:
                from infernux.lib import AssetMutationErrorCode
                result.succeeded = False
                result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
                result.error = error
                return result
        elif ext == ".py" and not str(path).lower().endswith(".particle.py"):
            # Ordinary project scripts are published by the unified script
            # collector below.  AssetManager owns the catalog/cache mutation,
            # but must never execute a script or reload the registry before
            # the collector has produced a validated revision.
            pass
        elif not is_mesh and (
            ext not in IMAGE_EXTENSIONS or ext in _RUNTIME_VOLUME_TEXTURE_EXTENSIONS
        ) and not cls._is_compiled_authoring_source(path):
            # Textures have one authoritative runtime publication path below:
            # native reload_texture(). Runtime vector fields/SDFs are the
            # exception: their immutable volume generation is owned by the
            # loaded registry object and must advance in place on reimport.
            registry = cls._get_registry()
            if (registry and not runtime_already_reloaded and registry.is_loaded(guid)
                    and not registry.reload_asset(guid)):
                from infernux.lib import AssetMutationErrorCode
                result.succeeded = False
                result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
                result.error = "loaded asset registry rejected reload"
                return result

        if ext == ".prefab" and suppress_watcher_echo:
            from infernux.engine.prefab_manager import _published_prefab_sources_for
            from infernux.engine.scene_manager import SceneFileManager

            if _published_prefab_sources_for(database) is not None:
                try:
                    SceneFileManager.instance().sync_prefab_dependents(guid)
                except Exception as exc:
                    from infernux.lib import AssetMutationErrorCode

                    result.succeeded = False
                    result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
                    result.error = str(exc)
                    return result

        cls._invalidate_shader_authoring_cache(path)
        if os.path.splitext(path)[1].lower() not in RENDER_EFFECT_EXTENSIONS:
            cls.invalidate(guid)
        if ext in IMAGE_EXTENSIONS:
            cls._invalidate_texture_ui_cache(path)
            cls._schedule_gpu_texture_reload(path)
        if is_mesh:
            cls._schedule_model_instance_sync(guid, model_baseline)
        cls.note_imported_disk_change(path, source_unchanged=source_unchanged, capture_file_state=capture_file_state)
        if suppress_watcher_echo:
            cls._suppress_watcher_echo("modified", path)
        cls._publish_asset_content_change(path, "modified", guid=guid)
        if suppress_watcher_echo:
            cls._submit_internal_script_change(path, catalog_event="modified")
        return result

    @classmethod
    def _publish_compile_diagnostic(cls, path: str, error: str = "", *, line: int = 0,
                                    key_path: str = "", summary: str = "") -> None:
        """Replace this source's diagnostic after one compiler result."""
        key = path_key(key_path or path)
        cls._shader_refresh_diagnostics.discard(key)
        if error:
            Debug.set_diagnostic("asset.compile", key, summary or error.splitlines()[0],
                                 source_file=path, source_line=line, details=error)
        else:
            Debug.resolve_diagnostic("asset.compile", key)

    @classmethod
    def _publish_shader_error(cls, path: str, error: str, diagnostics) -> None:
        diagnostic = next((item for item in diagnostics if item["severity"] in {"error", "fatal error"}), None)
        if diagnostic is None:
            cls._publish_compile_diagnostic(path, error)
        else:
            cls._publish_compile_diagnostic(diagnostic["path"] or path, error, line=diagnostic["line"], key_path=path,
                                             summary=diagnostic.get("message", ""))

    @classmethod
    def _publish_shader_import_failure(cls, path: str, result) -> bool:
        diagnostics = result.shader_diagnostics
        if not diagnostics:
            return False
        key = path_key(path)
        # A watcher can finish preparing the same rejected draft after the
        # refresh. Keep the diagnostic eligible for the next catalog result.
        tracked_by_refresh = key in cls._shader_refresh_diagnostics
        cls._shader_diagnostic_roots.pop(key, None)
        cls._publish_shader_error(path, result.error, diagnostics)
        if tracked_by_refresh:
            cls._shader_refresh_diagnostics.add(key)
        return True

    @classmethod
    def _clear_shader_refresh_diagnostics(cls, retained: set[str] | None = None) -> None:
        stale = cls._shader_refresh_diagnostics - (retained or set())
        for key in stale:
            Debug.resolve_diagnostic("asset.compile", key)
        cls._shader_refresh_diagnostics.difference_update(stale)

    @classmethod
    def _publish_catalog_shader_diagnostics(cls, diagnostics) -> None:
        by_source = {}
        for diagnostic in diagnostics:
            path = diagnostic["path"]
            by_source.setdefault(path_key(path), []).append(diagnostic)
        cls._clear_shader_refresh_diagnostics(set(by_source))
        for key, rows in by_source.items():
            path = rows[0]["path"]
            details = "\n".join(item["message"] for item in rows if item["message"])
            cls._shader_diagnostic_roots.pop(key, None)
            cls._publish_shader_error(path, details, rows)
            cls._shader_refresh_diagnostics.add(key)

    @classmethod
    def _run_catalog_refresh(cls, complete: Callable[[], bool | None]) -> bool | None:
        """Publish source diagnostics at the same boundary as a refresh result."""
        from infernux.lib import ShaderCompilationError

        try:
            result = complete()
        except ShaderCompilationError as error:
            cls._publish_catalog_shader_diagnostics(error.diagnostics)
            raise
        if result is not False:
            cls._clear_shader_refresh_diagnostics()
            cls._publish_refreshed_shader_sources()
        return result

    @classmethod
    def _publish_refreshed_shader_sources(cls) -> None:
        database = cls._asset_database
        if database is None:
            return
        changes = database._take_refreshed_shader_sources()
        if not changes:
            return
        handler = cls._editor_shader_handler(database)
        native = cls._native_engine()
        live = {}
        removed = []
        for guid, path, previous_path in changes:
            if not path:
                if not database.get_path_from_guid(guid):
                    cls._invalidate_shader_authoring_cache(previous_path)
                    cls._rejected_refreshed_shader_sources.discard(guid)
                    removed.append((guid, previous_path))
                continue
            if database.get_guid_from_path(path) != guid:
                continue
            cls._invalidate_shader_authoring_cache(path)
            if previous_path:
                cls._move_shader_diagnostics(previous_path, path)
            live[guid] = (path, previous_path)
        if live and native is not None and native.has_renderer:
            pending = {guid for guid in cls._rejected_refreshed_shader_sources if database.get_path_from_guid(guid)}
            cls._rejected_refreshed_shader_sources = pending
            if handler is not None:
                pending = pending | {guid for guid in handler.pending_refreshed_shader_sources()
                                     if database.get_path_from_guid(guid)}
            for group in native._group_refreshed_shader_sources(sorted(live.keys() | pending)):
                # A corrected source retries the rest of its previously rejected material pair.
                guid = next((key for key in group if key in live), None)
                if guid is None:
                    continue
                path, previous_path = live[guid]
                if handler is not None:
                    handler.prepare_registered_shader(path, guid, previous_path=previous_path, refreshed_sources=group)
                else:
                    ticket = native._begin_shader_author_reload(path, refreshed_sources=group)
                    error = native._try_commit_shader_author_reload(ticket, wait=True)
                    if not ticket.superseded:
                        cls._record_refreshed_shader_outcome(group, error)
                        cls._publish_shader_compile_result(path, error, native)
        for guid, previous_path in removed:
            cls._retire_shader_source(previous_path, guid, database)

    @classmethod
    def _record_refreshed_shader_outcome(cls, sources, error: str) -> None:
        if error:
            cls._rejected_refreshed_shader_sources.update(sources)
        else:
            cls._rejected_refreshed_shader_sources.difference_update(sources)

    @classmethod
    def _finish_editor_catalog_refresh(cls, complete: Callable[[], bool | None]) -> None:
        """Finish refresh observation while the editor can keep using its published catalog."""
        from infernux.lib import ShaderCompilationError

        try:
            cls._run_catalog_refresh(complete)
        except ShaderCompilationError:
            # The rejected transaction left the previous catalog intact.
            pass

    @staticmethod
    def _catalog_refresh_counts(database) -> dict[str, int]:
        return {
            "asset_count": int(database.asset_count),
            "imported": int(database.last_refresh_imported_count),
            "reused": int(database.last_refresh_reused_count),
            "scanned": int(database.last_refresh_scanned_count),
        }

    @classmethod
    def _publish_shader_compile_result(cls, path: str, error: str, native) -> None:
        """Retire source diagnostics only after their consumers accept a candidate."""
        sources = tuple(native._shader_reload_sources)
        roots = frozenset(path_key(source) for source in sources)
        key = path_key(path)
        if error:
            cls._publish_shader_error(path, error, native._shader_reload_diagnostics)
            if roots:
                cls._shader_diagnostic_roots[key] = (path, roots)
            else:
                cls._shader_diagnostic_roots.pop(key, None)
            return
        Shader._record_runtime_publication(cls._asset_database, sources or (path,))
        if key not in cls._shader_diagnostic_roots:
            cls._publish_compile_diagnostic(path)
        for owner, (source, outstanding) in tuple(cls._shader_diagnostic_roots.items()):
            remaining = outstanding - roots
            if not remaining:
                cls._publish_compile_diagnostic(source)
                del cls._shader_diagnostic_roots[owner]
            elif remaining != outstanding:
                cls._shader_diagnostic_roots[owner] = (source, remaining)

    @classmethod
    def _compile_render_effect_runtime(cls, path: str, guid: str, *, database=None) -> str:
        """Compile and publish an effect artifact before notifying live users."""
        if os.path.splitext(path)[1].lower() not in RENDER_EFFECT_EXTENSIONS:
            return ""
        try:
            from infernux.renderstack.render_effect import RenderEffect
            from infernux.renderstack.render_effect_asset import RenderEffectAsset
            from infernux.renderstack.render_effect_compiler import (
                RenderEffectArtifactRegistry,
            )

            previous_error = RenderEffectArtifactRegistry.error(path, guid)
            artifact, document = RenderEffectArtifactRegistry.compile_and_publish(
                path,
                guid=guid,
            )
            loaded = cls._get_cached(guid)
            if isinstance(loaded, RenderEffect) and isinstance(document, RenderEffectAsset):
                loaded._publish_compiled_source(
                    document,
                    artifact_revision=artifact.revision,
                    file_path=path,
                    guid=guid,
                )
            if previous_error:
                database = database if database is not None else cls._asset_database
                clear_failure = getattr(database, "clear_runtime_load_failure", None)
                if clear_failure is not None and clear_failure(guid):
                    from infernux.core.asset_load_reporting import clear_asset_load_error

                    clear_asset_load_error(path)
            cls._publish_compile_diagnostic(path)
            return ""
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            error = f"render effect compile failed: {exc}"
            cls._report_import_failure(path, error, guid=guid, database=database, runtime=True)
            return error

    @staticmethod
    def _is_particle_source(path: str) -> bool:
        lower = str(path or "").lower()
        return lower.endswith(".particlegraph") or lower.endswith(".particle.py")

    @classmethod
    def _is_compiled_authoring_source(cls, path: str) -> bool:
        return (
            os.path.splitext(path)[1].lower() in RENDER_EFFECT_EXTENSIONS
            or cls._is_particle_source(path)
            or is_gpu_source(path)
        )

    @classmethod
    def _compile_particle_runtime(cls, path: str, guid: str, *, database=None, write_scope=None) -> str:
        """Compile ParticleGraph/ParticleScript before publishing file changes."""
        if not cls._is_particle_source(path):
            return ""
        from infernux.particle.artifact import ParticleArtifactRegistry, ParticleArtifactSuperseded

        try:
            runtime_artifact_path = ""
            if database is not None:
                from infernux.lib import ResourceType

                runtime_artifact_path = str(
                    database.get_runtime_artifact_path(
                        guid,
                        ResourceType.ParticleGraph,
                    )
                    or ""
                )
            ParticleArtifactRegistry.compile_path(
                path,
                guid=guid,
                runtime_artifact_path=runtime_artifact_path,
                write_scope=write_scope,
            )
            cls._publish_compile_diagnostic(path)
            return ""
        except ParticleArtifactSuperseded:
            raise
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            error = f"particle compile failed: {exc}"
            cls._report_import_failure(path, error, guid=guid, database=database, runtime=True)
            return error

    @classmethod
    def _publish_asset_content_change(
        cls,
        path: str,
        event_type: str = "modified",
        *,
        guid: str = "",
    ) -> None:
        """Publish one committed database consequence to Interaction Core."""
        if not path:
            return
        from infernux.application import Application

        if Application.is_player():
            return
        from infernux.core.asset_load_reporting import clear_asset_load_error

        clear_asset_load_error(path)
        cls._invalidate_font_ui_cache(path)
        # Dropped mutation events desynchronize every listener (panels,
        # preload catalogs, undo); failures must surface.
        from infernux.engine.interaction import (
            AssetMutationKind,
            AssetMutationService,
            current_action_origin,
        )

        service = AssetMutationService.instance()
        if service is not None:
            service.publish_content_change(
                path,
                AssetMutationKind(str(event_type).casefold()),
                guid=guid,
                origin=current_action_origin(),
            )

    @classmethod
    def _invalidate_font_ui_cache(cls, path: str) -> None:
        if os.path.splitext(path)[1].lower() in FONT_EXTENSIONS:
            from infernux.ui.ui_font_asset import invalidate_ui_font_asset

            invalidate_ui_font_asset(path, cls._native_engine())

    @staticmethod
    def _invalidate_shader_authoring_cache(path: str) -> None:
        """Publish shader catalog changes independently of runtime renderer state."""
        if source_extension(path) not in SHADER_SOURCE_EXTENSIONS:
            return
        from infernux.core._shader_catalog import bump_shader_property_generation

        bump_shader_property_generation()

    @classmethod
    def _compile_shader_dependency_runtime(cls, path: str, previous_path: str = "") -> str:
        if not any(source_extension(source) in SHADER_DEPENDENCY_EXTENSIONS
                   for source in (path, previous_path)):
            return ""
        native = cls._native_engine()
        if native is None or not native.has_renderer:
            return ""
        error = (native.reload_shader_runtime(path, "", previous_path) if previous_path
                 else native.reload_shader_runtime(path, ""))
        cls._publish_shader_compile_result(path, error, native)
        return error

    @classmethod
    def _move_shader_diagnostics(cls, old_path: str, new_path: str) -> None:
        old, new = path_key(old_path), path_key(new_path)
        if old == new:
            return
        cls._publish_compile_diagnostic(old_path)
        cls._shader_diagnostic_roots.pop(old, None)
        for key, (source, roots) in cls._shader_diagnostic_roots.items():
            if old in roots:
                cls._shader_diagnostic_roots[key] = (source, (roots - {old}) | {new})

    @classmethod
    def _retire_shader_source(cls, path: str, guid: str, database) -> None:
        extension = source_extension(path)
        if not guid or extension not in SHADER_SOURCE_EXTENSIONS:
            return
        # Published consumers keep their dependency edges until they accept a replacement.
        registry = cls._get_registry()
        published = (database.get_path_from_guid(consumer)
                     for consumer in database.dependency_graph.get_dependents(guid)
                     if registry is not None and registry.get_asset_version(consumer))
        roots = frozenset(path_key(source) for source in published
                          if source_extension(source) in SHADER_SOURCE_EXTENSIONS)
        key = path_key(path)
        if extension == ".frag.py":
            cls._shader_diagnostic_roots.pop(key, None)
            cls._publish_compile_diagnostic(path)
            native = cls._native_engine()
            if not roots or native is None or not native.has_renderer:
                return
            handler = cls._editor_shader_handler(database)
            if handler is not None:
                handler.prepare_registered_shader(path, guid, removed_surface=True)
            else:
                ticket = native._begin_shader_author_reload(path, guid)
                error = native._try_commit_shader_author_reload(ticket, wait=True)
                if not ticket.superseded and native._shader_reload_sources:
                    cls._publish_shader_compile_result(native._shader_reload_sources[0], error, native)
            return
        if roots:
            cls._shader_diagnostic_roots[key] = (path, roots)
            cls._publish_compile_diagnostic(path, f"Shader dependency deleted: {os.path.basename(path)}")
        else:
            cls._shader_diagnostic_roots.pop(key, None)
            cls._publish_compile_diagnostic(path)

    @classmethod
    def move_asset(
        cls,
        old_path: str,
        new_path: str,
        *,
        database=None,
        suppress_watcher_echo: bool = True,
        origin="system",
        operation_id: str = "",
        publish_interaction: bool = True,
        write_scope=None,
    ):
        """Commit one GUID-stable catalog move and update loaded runtime state.

        Project workspace operations preflight and publish a complete relocation
        batch themselves, so they disable the per-entry interaction publication.
        """
        return cls._move_asset(
            old_path, new_path, database=database, suppress_watcher_echo=suppress_watcher_echo,
            origin=origin, operation_id=operation_id, publish_interaction=publish_interaction,
            write_scope=write_scope,
        )

    @classmethod
    def _move_project_asset(cls, old_path: str, new_path: str, *, database=None, **options):
        handler = cls._editor_shader_handler(database if database is not None else cls._asset_database)
        if handler is None:
            return cls.move_asset(old_path, new_path, database=database, **options)
        return cls._move_asset(old_path, new_path, database=database, shader_handler=handler, **options)

    @classmethod
    def _move_asset(cls, old_path, new_path, *, database=None, suppress_watcher_echo=True, origin="system",
                    operation_id="", publish_interaction=True, write_scope=None, shader_handler=None):
        asset_database = cls._mutation_database(database)
        guid = asset_database.get_guid_from_path(old_path)
        mutations = None
        plan = None
        if publish_interaction:
            from infernux.engine.interaction import ActionOrigin, AssetMutationService

            mutations = AssetMutationService.instance()
            action_origin = ActionOrigin(origin)
            if mutations is not None and action_origin is not ActionOrigin.EXTERNAL:
                plan = mutations.prepare_relocation(
                    ((old_path, new_path, guid),),
                    origin=action_origin,
                    operation_id=operation_id,
                )
        result = asset_database.move_asset(old_path, new_path, write_scope=write_scope or PathWriteScope())
        if not result:
            if mutations is not None and plan is not None:
                mutations.abort_relocation(plan)
            return result
        runtime_error = cls._finalize_asset_move(
            old_path,
            new_path,
            guid=guid,
            suppress_watcher_echo=suppress_watcher_echo,
            shader_handler=shader_handler,
        )
        if mutations is not None:
            if plan is not None:
                mutations.commit_relocation(plan)
            elif publish_interaction:
                mutations.publish_move(
                    old_path,
                    new_path,
                    guid=guid,
                    origin=origin,
                    operation_id=operation_id,
                )
        if runtime_error:
            from infernux.lib import AssetMutationErrorCode
            result.succeeded = False
            result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
            result.error = runtime_error
        return result

    @classmethod
    def _finalize_asset_move(
        cls,
        old_path: str,
        new_path: str,
        *,
        guid: str = "",
        suppress_watcher_echo: bool = True,
        shader_handler=None,
    ) -> str:
        """Project a completed native catalog move into editor caches."""
        cls._invalidate_font_ui_cache(old_path)
        cls._invalidate_font_ui_cache(new_path)
        if guid:
            cls.invalidate(guid)
        if os.path.splitext(old_path)[1].lower() in IMAGE_EXTENSIONS:
            cls._invalidate_texture_ui_cache(old_path)
        if suppress_watcher_echo:
            cls._suppress_watcher_echo("moved", old_path, new_path)
        cls._invalidate_shader_authoring_cache(old_path)
        runtime_error = ""
        if is_gpu_source(old_path) or is_gpu_source(new_path):
            cls._move_shader_diagnostics(old_path, new_path)
            if shader_handler is not None and cls._can_prepare_shader_move(old_path, new_path):
                shader_handler.prepare_registered_shader(new_path, guid, previous_path=old_path)
            else:
                runtime_error = cls._compile_shader_dependency_runtime(new_path, old_path)
        if os.path.splitext(old_path)[1].lower() != os.path.splitext(new_path)[1].lower():
            cls._invalidate_shader_authoring_cache(new_path)
        cls._invalidate_project_panel_cache()
        if suppress_watcher_echo and (
            old_path.lower().endswith(".py") or new_path.lower().endswith(".py")
        ):
            from infernux.engine.resources_manager import ResourcesManager

            resources = ResourcesManager.instance()
            if resources is not None:
                resources.reload_moved_script(old_path, new_path)
        return runtime_error

    @staticmethod
    def _can_prepare_shader_move(old_path: str, new_path: str) -> bool:
        extension = source_extension(new_path)
        return (extension in SHADER_EXTENSIONS | SHADER_DEPENDENCY_EXTENSIONS
                and extension == source_extension(old_path))

    @classmethod
    def move_assets_batch(
        cls,
        moves,
        *,
        database=None,
        suppress_watcher_echo: bool = True,
        write_scope=None,
    ):
        """Commit one native catalog batch, then project runtime consequences."""
        return cls._move_assets_batch(moves, database=database, suppress_watcher_echo=suppress_watcher_echo,
                                      write_scope=write_scope)

    @classmethod
    def _move_project_assets(cls, moves, *, database, write_scope=None):
        handler = cls._editor_shader_handler(database)
        if handler is None:
            return cls.move_assets_batch(moves, database=database, write_scope=write_scope)
        return cls._move_assets_batch(moves, database=database, write_scope=write_scope, shader_handler=handler)

    @classmethod
    def _move_assets_batch(cls, moves, *, database, suppress_watcher_echo=True, write_scope=None, shader_handler=None):
        asset_database = cls._mutation_database(database)
        pairs = tuple((str(old), str(new)) for old, new in moves)
        results = asset_database.move_assets_batch(pairs, write_scope=write_scope or PathWriteScope())
        if len(results) != len(pairs) or any(not result for result in results):
            return results
        for (old_path, new_path), result in zip(pairs, results):
            runtime_error = cls._finalize_asset_move(
                old_path,
                new_path,
                guid=str(result.guid or ""),
                suppress_watcher_echo=suppress_watcher_echo,
                shader_handler=shader_handler,
            )
            if runtime_error:
                from infernux.lib import AssetMutationErrorCode
                result.succeeded = False
                result.error_code = AssetMutationErrorCode.RUNTIME_APPLY_FAILED
                result.error = runtime_error
        return results

    @classmethod
    def delete_asset(
        cls,
        path: str,
        *,
        database=None,
        suppress_watcher_echo: bool = True,
        guid_hint: str = "",
        write_scope=None,
    ):
        """Evict loaded state while preserving serialized references by GUID.

        A deleted asset becomes a missing reference in live documents. Keeping
        that identity intact lets Undo or a later reimport reconnect it without
        silently rewriting user data.
        """
        from infernux.core.asset_types import MATERIAL_EXTENSIONS

        asset_database = cls._mutation_database(database)
        guid = asset_database.get_guid_from_path(path) or str(guid_hint or "").strip()
        ext = os.path.splitext(path)[1].lower()

        # The catalog mutation owns dependency notification.  Do not evict
        # live payloads before it commits: a failed metadata/database delete
        # must leave the running editor exactly as it was.
        result = asset_database.delete_asset(path, write_scope=write_scope or PathWriteScope())
        if not result:
            return result

        # Revision ordering survives deletion, but the deleted document's
        # content cannot deduplicate edits to a new asset at the same path.
        revision_state = cls._asset_revision_states.get(path_key(path))
        if revision_state is not None:
            revision_state.content_token = ""

        if guid:
            cls.invalidate(guid)

        native = cls._native_engine()
        if native is not None:
            native.release_asset_preview_tasks(resolved_path(path))

        if ext in MATERIAL_EXTENSIONS:
            if guid:
                cls._remove_material_pipeline(guid)
            else:
                cls._remove_material_pipeline_by_path(path)
        if ext in IMAGE_EXTENSIONS:
            cls._invalidate_texture_ui_cache(path)
            cls._schedule_gpu_texture_reload(path)

        if ext == ".py" and guid:
            from infernux.engine.play_mode import PlayModeManager

            play_mode = PlayModeManager.instance()
            if play_mode is not None:
                play_mode.mark_components_missing_for_script(guid, path)
        if suppress_watcher_echo:
            cls._suppress_watcher_echo("deleted", path)
        cls._invalidate_shader_authoring_cache(path)
        cls._invalidate_project_panel_cache()
        cls._publish_asset_content_change(path, "deleted", guid=guid)
        cls._retire_shader_source(path, guid, asset_database)
        return result

    @classmethod
    def schedule_save(cls, key: str, save_fn: Callable[[], object], debounce_sec: float = _DEFAULT_DEBOUNCE_SEC):
        """Schedule a debounced save callback for a resource key (usually file path)."""
        record = cls._scheduled_saves.get(key)
        if record is not None:
            record["save_fn"] = save_fn
            # Preserve an already-armed next-flush save so continuous edits
            # still commit once per frame instead of being postponed forever.
            if float(debounce_sec) > 0.0:
                record["deadline"] = time.perf_counter() + float(debounce_sec)
                record["wait_one_flush"] = False
            return

        wait_one_flush = float(debounce_sec) <= 0.0
        cls._scheduled_saves[key] = {
            "deadline": time.perf_counter() + max(0.0, float(debounce_sec)),
            "save_fn": save_fn,
            "wait_one_flush": wait_one_flush,
        }

    @classmethod
    def schedule_asset_save(cls, asset_category: str, key: str, resource_obj, debounce_sec: float = _DEFAULT_DEBOUNCE_SEC):
        """Schedule a debounced save by category strategy, without exposing save callback to caller."""
        if asset_category == "material" and key and "::submat:" in key:
            return
        cls._ensure_execution_strategies()

        save_handler = cls._save_handlers.get(asset_category)
        if save_handler is None:
            return

        # schedule_save owns debounce timing and replaces the pending callback.
        # Always supply the current resource/strategy; the same path can have
        # a new authoring object while its previous save is still queued.
        if asset_category == "material":
            # The document controller owns the durable target.  Python
            # Material wrappers intentionally expose data rather than relying
            # on a view/native object's incidental file_path attribute.
            cls.schedule_save(
                key,
                lambda: save_handler(resource_obj, key),
                debounce_sec=debounce_sec,
            )
        else:
            cls.schedule_save(
                key,
                lambda: save_handler(resource_obj),
                debounce_sec=debounce_sec,
            )

    @classmethod
    def cancel_scheduled_save(cls, key: str) -> bool:
        """Cancel a debounced write that has not reached its persistence backend."""
        removed = cls._scheduled_saves.pop(key, None) is not None
        normalized = path_key(key) if key else ""
        if normalized:
            cls._material_save_snapshots.pop(normalized, None)
            cls._render_effect_save_snapshots.pop(normalized, None)
            cls._document_save_expected_states.pop(normalized, None)
            cls._document_write_metadata.pop(normalized, None)
        return removed

    @classmethod
    def _asset_revision_state(cls, file_path: str) -> _AssetRevisionState:
        normalized = path_key(file_path) if file_path else ""
        if not normalized:
            raise ValueError("asset revision state requires a file path")
        return cls._asset_revision_states.setdefault(normalized, _AssetRevisionState())

    @classmethod
    def _ensure_commit_chain_token(
        cls,
        file_path: str,
        *,
        document_id: str = "",
    ) -> str:
        state = cls._asset_revision_state(file_path)
        if not state.commit_chain_token:
            state.commit_chain_token = (
                f"document:{document_id}"
                if document_id
                else f"asset:{uuid.uuid4().hex}"
            )
        metadata = cls._document_write_metadata.setdefault(path_key(file_path), {})
        metadata["commit_chain_token"] = state.commit_chain_token
        return state.commit_chain_token

    @staticmethod
    def _content_token(value: str) -> str:
        return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()

    @staticmethod
    def _file_state_signature(state: Any):
        """Return the exact published file revision, never a content-only match."""
        if state is None:
            return None
        revision = getattr(state, "file_revision", None)
        return (
            bool(state.exists), int(state.size), int(state.content_hash), revision,
            getattr(state, "modified_ns", None) if revision is None else None,
        )

    @classmethod
    def _capture_file_fingerprint(cls, file_path: str):
        """Capture the same file revision used by native DocumentStore."""
        from infernux.core.document_store import capture_document_file_state

        return cls._file_state_signature(capture_document_file_state(file_path))

    @classmethod
    def _file_state_matches(cls, file_path: str, expected_state: Any) -> bool:
        from infernux.core.document_store import DocumentStore

        expected = cls._file_state_signature(expected_state)
        return (expected is not None and expected == cls._capture_file_fingerprint(file_path)
                and DocumentStore.publication_unchanged(file_path, expected_state))

    @classmethod
    def _register_self_write_commit(cls, record: _PendingDocumentWrite) -> None:
        committed_state = record.ticket.committed_file_state
        if committed_state is None:
            return
        try:
            from infernux.core.document_store import DocumentStore

            DocumentStore.record_self_write_state(record.file_path, committed_state)
        except Exception as exc:
            from infernux.debug import Debug

            Debug.log_suppressed("AssetManager._register_self_write_commit", exc)
        entries = cls._self_write_commits.setdefault(record.path, [])
        if any(entry.commit_token == record.commit_token for entry in entries):
            return
        entries.append(
            _SelfWriteCommit(
                ticket=record.ticket,
                commit_token=record.commit_token,
                content_token=record.content_token,
                file_state=committed_state,
            )
        )
        if len(entries) > 16:
            del entries[:-16]

    @classmethod
    def register_external_controller_write(
        cls,
        file_path: str,
        ticket: Any,
        *,
        document_id: str = "",
        content_token: str = "",
    ) -> None:
        """Track an async DocumentStore ticket submitted by AuthoringDocumentController."""
        normalized = path_key(file_path) if file_path else ""
        if not normalized or ticket is None:
            return
        records = cls._pending_document_write_records.setdefault(normalized, [])
        if any(r.ticket is ticket for r in records):
            return
        generation = getattr(ticket, "generation", 0)
        commit_token = f"authoring:{document_id or normalized}:{generation}"
        records.append(
            _PendingDocumentWrite(
                path=normalized,
                file_path=str(file_path),
                ticket=ticket,
                edit_revision=0,
                document_id=str(document_id or ""),
                commit_token=commit_token,
                content_token=str(content_token or ""),
            )
        )
        if len(records) > 16:
            del records[:-16]

    @classmethod
    def register_local_commit(
        cls,
        file_path: str,
        *,
        commit_token: str,
        content_token: str = "",
        file_state: Any = None,
        edit_revision: int = 0,
        document_id: str = "",
    ):
        """Publish a completed editor write to the watcher/CAS ledger.

        This is the synchronous counterpart of ``_submit_document_snapshot``.
        It is intentionally based on the exact committed file fingerprint, so
        the next watcher notification can acknowledge the editor's own write
        without a time-based suppression window.
        """
        normalized = path_key(file_path) if file_path else ""
        if not normalized:
            raise ValueError("local commit requires a file path")
        if not str(commit_token or "").strip():
            raise ValueError("local commit requires a commit token")
        if file_state is None:
            from infernux.core.document_store import capture_document_file_state

            file_state = capture_document_file_state(file_path)
        state = cls._asset_revision_state(normalized)
        state.persisted_file_state = file_state
        state.expected_file_state = file_state
        if edit_revision:
            state.edit_revision = max(state.edit_revision, int(edit_revision))
            state.persisted_revision = max(state.persisted_revision, int(edit_revision))
        if content_token:
            state.content_token = str(content_token)
        if document_id:
            metadata = cls._document_write_metadata.setdefault(normalized, {})
            metadata["document_id"] = str(document_id)
        entries = cls._self_write_commits.setdefault(normalized, [])
        entries[:] = [
            entry
            for entry in entries
            if entry.file_state != file_state
        ]
        entries.append(
            _SelfWriteCommit(
                ticket=None,
                commit_token=str(commit_token),
                content_token=str(content_token or ""),
                file_state=file_state,
            )
        )
        if len(entries) > 16:
            del entries[:-16]
        try:
            from infernux.core.document_store import DocumentStore

            DocumentStore.record_self_write_state(file_path, file_state)
        except Exception as exc:
            from infernux.debug import Debug

            Debug.log_suppressed("AssetManager._register_self_write_commit", exc)
        return file_state

    @classmethod
    def has_pending_local_revision(cls, file_path: str) -> bool:
        """Return whether local authored content must win over a watcher event."""
        normalized = path_key(file_path) if file_path else ""
        if not normalized:
            return False
        state = cls._asset_revision_states.get(normalized)
        if state is not None and state.edit_revision > state.persisted_revision:
            return True
        if cls._material_save_snapshots.get(normalized) is not None:
            return True
        if cls._render_effect_save_snapshots.get(normalized) is not None:
            return True
        return any(
            not record.ticket.is_complete
            for record in cls._pending_document_write_records.get(normalized, ())
        )

    @classmethod
    def local_write_event_state(cls, file_path: str) -> str:
        """Classify a modified watcher event before the importer touches memory."""
        normalized = path_key(file_path) if file_path else ""
        if not normalized:
            return "none"
        try:
            from infernux.core.document_store import DocumentStore

            in_flight_native = DocumentStore.has_in_flight_write(file_path)
        except Exception:
            in_flight_native = False
        if cls._acknowledge_self_write(normalized, file_path):
            return "ack"
        if in_flight_native:
            return "pending"
        records = cls._pending_document_write_records.get(normalized, ())
        for record in records:
            ticket = record.ticket
            if not ticket.is_complete:
                return "pending"
            if ticket.status != "succeeded":
                continue
            committed = ticket.committed_file_state
            if committed is not None and cls._file_state_matches(file_path, committed):
                cls._register_self_write_commit(record)
                return "ack"

        if cls._material_save_snapshots.get(normalized) is not None:
            return "pending"
        if cls._render_effect_save_snapshots.get(normalized) is not None:
            return "pending"
        state = cls._asset_revision_states.get(normalized)
        if state is not None and state.edit_revision > state.persisted_revision:
            # A completed write with a mismatching fingerprint is an external
            # edit; only an unsent revision should defer the event.
            if not any(
                record.ticket.is_complete
                and record.ticket.status == "succeeded"
                for record in records
            ):
                return "pending"
        return "none"

    @classmethod
    def _acknowledge_self_write(cls, normalized: str, file_path: str) -> bool:
        """Match an exact published revision, including duplicate delayed notifications."""
        try:
            from infernux.core.document_store import DocumentStore

            if DocumentStore.is_current_disk_self_write(file_path):
                return True
        except Exception as exc:
            from infernux.debug import Debug

            Debug.log_suppressed("AssetManager._register_self_write_commit", exc)
        entries = cls._self_write_commits.get(normalized, ())
        if not entries:
            return False
        for entry in reversed(entries):
            if cls._file_state_matches(file_path, entry.file_state):
                # Keep the 16-commit ring alive across burst edits and duplicate
                # Windows ReadDirectoryChangesW notifications.
                return True
        return False

    @classmethod
    def note_imported_disk_change(cls, file_path: str, *, source_unchanged: bool = False,
                                  capture_file_state: bool = True) -> None:
        """Advance the disk/dependency side of one asset's revision ledger."""
        normalized = path_key(file_path) if file_path else ""
        if not normalized:
            return
        state = cls._asset_revision_state(normalized)
        state.imported_disk_revision += 1
        state.preview_dependency_revision += 1
        # Imported content replaces the previous authoring value. A later
        # edit back to that old value is a new change, not a duplicate.
        state.content_token = ""
        cls._publish_preview_dependency_revision(file_path)
        if source_unchanged:
            return
        state.persisted_file_state = state.expected_file_state = None
        if capture_file_state or normalized in cls._document_write_metadata:
            try:
                from infernux.core.document_store import capture_document_file_state

                state.persisted_file_state = capture_document_file_state(file_path)
                state.expected_file_state = state.persisted_file_state
            except (ImportError, OSError, RuntimeError, ValueError):
                pass
        cls._self_write_commits.pop(normalized, None)
        try:
            from infernux.core.document_store import DocumentStore

            DocumentStore.clear_self_write_history(file_path)
        except Exception as exc:
            from infernux.debug import Debug

            Debug.log_suppressed("AssetManager._register_self_write_commit", exc)

    @classmethod
    def note_asset_edit(
        cls,
        file_path: str,
        *,
        edit_revision: int = 0,
        document_id: str = "",
        content_token: str = "",
        expected_file_state: Any = None,
        material_json: str = "",
    ) -> _AssetRevisionState:
        """Publish one in-memory edit through the shared asset revision ledger.

        ``edit_revision`` may originate from DocumentRegistry, but the ledger
        keeps its own monotonic high-water mark so Undo/Redo or repeated UI
        callbacks can never make an older async job look newer.  Preview
        invalidation is part of the same publication, before disk IO begins.
        """
        normalized = path_key(file_path) if file_path else ""
        if not normalized:
            raise ValueError("asset edit requires a file path")
        state = cls._asset_revision_state(normalized)
        token = str(content_token or "")
        if not token and material_json:
            token = cls._content_token(material_json)
        metadata = cls._document_write_metadata.setdefault(normalized, {})
        if document_id:
            metadata["document_id"] = str(document_id)
        cls._ensure_commit_chain_token(normalized, document_id=document_id)
        if expected_file_state is not None:
            metadata["expected_file_state"] = expected_file_state
            if state.persisted_file_state is None:
                state.expected_file_state = expected_file_state
        if token and token == state.content_token:
            if edit_revision:
                state.edit_revision = max(state.edit_revision, int(edit_revision))
            return state

        state.edit_revision = max(
            state.edit_revision + 1,
            int(edit_revision or 0),
            1,
        )
        state.content_token = token
        state.preview_dependency_revision += 1
        cls._publish_preview_dependency_revision(file_path)
        metadata["edit_revision"] = state.edit_revision
        if token:
            metadata["content_token"] = token

        if material_json:
            # This is deliberately live-document input.  It keeps the preview
            # on the in-memory value while persistence is still asynchronous.
            cls._invalidate_material_ui_cache(file_path)
            cls._prime_material_preview(file_path, material_json)
        return state

    @classmethod
    def _publish_preview_dependency_revision(cls, file_path: str) -> None:
        from infernux.lib import AssetDependencyGraph

        guid = cls._get_guid_from_path(file_path) if file_path else ""
        if guid:
            AssetDependencyGraph.instance().publish_content_change(guid)

    @classmethod
    def preview_dependency_signature(cls, file_path: str) -> int:
        """Read the shared native content revision; no filesystem scan or hash."""
        from infernux.lib import AssetDependencyGraph

        guid = cls._get_guid_from_path(file_path) if file_path else ""
        return AssetDependencyGraph.instance().get_content_revision(guid) if guid else 0

    @classmethod
    def set_material_save_snapshot(
        cls,
        file_path: str,
        json_str: str,
        *,
        edit_revision: int = 0,
        document_id: str = "",
        expected_file_state: Any = None,
    ):
        """Pre-capture a material JSON snapshot for async save.

        Called by the inspector when the final material state is known
        (drag-end / structural change).  The debounced save handler
        uses this snapshot instead of calling native_mat.serialize()
        on the main thread.
        """
        if file_path and "::submat:" in file_path:
            return
        if file_path and json_str:
            normalized = path_key(file_path)
            cls._material_save_snapshots[normalized] = json_str
            cls.note_asset_edit(
                file_path,
                edit_revision=edit_revision,
                document_id=document_id,
                content_token=cls._content_token(json_str),
                expected_file_state=expected_file_state,
                material_json=json_str,
            )

    @classmethod
    def set_render_effect_save_snapshot(
        cls,
        file_path: str,
        json_str: str,
        *,
        edit_revision: int = 0,
        document_id: str = "",
        expected_file_state: Any = None,
    ) -> None:
        """Replace the pending immutable snapshot for one RenderEffect asset."""
        if file_path and json_str:
            cls._render_effect_save_snapshots[path_key(file_path)] = json_str
            cls.note_asset_edit(
                file_path,
                edit_revision=edit_revision,
                document_id=document_id,
                content_token=cls._content_token(json_str),
                expected_file_state=expected_file_state,
            )

    @classmethod
    def set_document_save_expected_state(
        cls,
        file_path: str,
        state,
        *,
        edit_revision: int = 0,
        document_id: str = "",
    ) -> None:
        """Freeze the DocumentRegistry baseline for the next durable write."""
        normalized = path_key(file_path) if file_path else ""
        if normalized:
            cls._document_save_expected_states[normalized] = state
            metadata = cls._document_write_metadata.setdefault(normalized, {})
            metadata["expected_file_state"] = state
            if document_id:
                metadata["document_id"] = str(document_id)
            revision_state = cls._asset_revision_state(normalized)
            cls._ensure_commit_chain_token(normalized, document_id=document_id)
            if revision_state.persisted_file_state is None:
                revision_state.expected_file_state = state
            if edit_revision:
                revision_state.edit_revision = max(
                    revision_state.edit_revision,
                    int(edit_revision),
                )
                metadata["edit_revision"] = revision_state.edit_revision

    @classmethod
    def _submit_document_snapshot(
        cls,
        file_path: str,
        snapshot: str,
        *,
        callback: Optional[Callable[[str], None]] = None,
    ):
        """Submit one immutable snapshot with a monotonic editor commit token."""
        normalized = path_key(file_path)
        state = cls._asset_revision_state(normalized)
        content_token = cls._content_token(snapshot)
        metadata = cls._document_write_metadata.get(normalized, {})
        chain_token = cls._ensure_commit_chain_token(
            normalized,
            document_id=str(metadata.get("document_id", "") or ""),
        )
        if content_token != state.content_token:
            state.edit_revision = max(state.edit_revision + 1, 1)
            state.preview_dependency_revision += 1
            state.content_token = content_token
            cls._publish_preview_dependency_revision(file_path)

        cls._document_save_expected_states.pop(normalized, None)
        # Inspector and other editor asset writes replace the current target.
        # A stale CAS baseline (slider drag after a disk edit, a mtime bump,
        # or the last commit in this document chain) must not reject the
        # user's in-memory values. Explicit callers that still want
        # protection pass expected_file_state to submit_document_text.
        state.requested_write_revision += 1
        requested_revision = state.requested_write_revision
        commit_token = uuid.uuid4().hex
        from infernux.core.document_store import submit_document_text

        ticket = submit_document_text(
            file_path,
            snapshot,
            commit_chain_token=chain_token,
        )
        record = _PendingDocumentWrite(
            path=normalized,
            ticket=ticket,
            edit_revision=state.edit_revision,
            requested_write_revision=requested_revision,
            commit_token=commit_token,
            content_token=content_token,
            file_path=str(file_path),
            imported_disk_revision=state.imported_disk_revision,
            callback=callback,
        )
        cls._pending_document_write_records.setdefault(normalized, []).append(record)
        return ticket

    _render_effect_registry_cls = None

    @classmethod
    def poll_pending_asset_writes(cls) -> None:
        """Retire every submitted ticket without allowing an old one to regress state."""
        if cls._pending_document_write_records:
            for path, records in tuple(cls._pending_document_write_records.items()):
                remaining: list[_PendingDocumentWrite] = []
                for record in records:
                    ticket = record.ticket
                    if not ticket.is_complete:
                        remaining.append(record)
                        continue
                    status = ticket.status
                    state = cls._asset_revision_state(path)
                    if status == "succeeded":
                        cls._register_self_write_commit(record)
                        disk_is_current = (
                            record.imported_disk_revision == state.imported_disk_revision
                        )
                        if disk_is_current:
                            state.persisted_revision = max(
                                state.persisted_revision,
                                record.edit_revision,
                            )
                        committed_state = ticket.committed_file_state
                        if committed_state is not None and disk_is_current:
                            state.persisted_file_state = committed_state
                            state.expected_file_state = committed_state
                        if record.content_token == state.content_token and record.callback is None:
                            state.content_token = record.content_token
                    elif status not in {"superseded", "cancelled"}:
                        detail = ticket.error.strip()
                        Debug.log_error(
                            f"Asset document write failed for '{path}' "
                            f"({status or 'unknown'}): {detail or 'no diagnostic'}"
                        )
                    current_revision = (
                        record.content_token == state.content_token
                        and record.requested_write_revision == state.requested_write_revision
                        and record.imported_disk_revision == state.imported_disk_revision
                    )
                    if record.callback is not None and current_revision:
                        record.callback(status)

                if remaining:
                    cls._pending_document_write_records[path] = remaining
                else:
                    cls._pending_document_write_records.pop(path, None)

        registry = cls._render_effect_registry_cls
        if registry is None:
            from infernux.renderstack.render_effect_compiler import RenderEffectArtifactRegistry as registry

            cls._render_effect_registry_cls = registry
        if registry._pending_editor_refresh:
            registry.refresh_editor_sources()

    @classmethod
    def _save_render_effect_resource(cls, resource_obj):
        """Submit a coalesced RenderEffect source write to DocumentStore."""
        file_path = str(getattr(resource_obj, "file_path", "") or "")
        if not file_path:
            return False
        norm_path = path_key(file_path)
        snapshot = cls._render_effect_save_snapshots.pop(norm_path, "")
        if not snapshot:
            from infernux.renderstack.render_effect_asset import dump_render_effect_document

            snapshot = dump_render_effect_document(resource_obj.to_asset())
        try:
            return cls._submit_document_snapshot(
                file_path,
                snapshot,
                callback=getattr(resource_obj, "_on_save_completed", None),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            Debug.log_error(f"RenderEffect save submission failed for '{file_path}': {exc}")
            return False

    @classmethod
    def _save_material_resource(cls, resource_obj, target_path: str = ""):
        """Save a material resource without evicting its live in-memory value."""
        file_path = str(target_path or getattr(resource_obj, "file_path", "") or "")
        norm_path = path_key(file_path) if file_path else ""
        snapshot = cls._material_save_snapshots.pop(norm_path, "")
        if not snapshot:
            serialize = getattr(resource_obj, "serialize", None)
            if callable(serialize):
                snapshot = serialize() or ""
        if not file_path or not snapshot:
            return False
        # The live material has already been published by the editor. Record
        # that JSON for the preview/revision ledger before queuing disk IO;
        # disk still contains the previous value at this point.
        cls.note_asset_edit(
            file_path,
            content_token=cls._content_token(snapshot),
            material_json=snapshot,
        )
        callback = lambda status, _path=file_path, _snapshot=snapshot: (
            cls.on_material_saved(_path, _snapshot)
            if status == "succeeded"
            else None
        )
        try:
            ticket = cls._submit_document_snapshot(
                file_path,
                snapshot,
                callback=callback,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            Debug.log_error(f"Material save submission failed for '{file_path}': {exc}")
            return False
        return ticket

    @classmethod
    def on_material_saved(cls, path: str, material_json: str = "") -> None:
        """Hand a committed material preview back from memory to disk.

        The async write callback runs only after the atomic replace completed.
        Publishing the exact committed snapshot before releasing authoring
        ownership prevents ProjectPanel from briefly rendering the previous
        disk revision during the hand-off.
        """
        if not path:
            return
        if material_json:
            cls._prime_material_preview(path, material_json)
        cls.invalidate_path(path)
        cls._invalidate_material_ui_cache(path)
        observer = asset_editor_observer()
        if observer is not None and not cls.has_pending_local_revision(path):
            observer.invalidate_live_material_preview(path)

    @classmethod
    def _save_animclip_resource(cls, resource_obj):
        """Save an AnimationClip resource."""
        save = getattr(resource_obj, "save", None)
        if not callable(save):
            return False
        return save()

    @classmethod
    def _save_animclip3d_resource(cls, resource_obj):
        """Save an AnimationClip3D resource."""
        save = getattr(resource_obj, "save", None)
        if not callable(save):
            return False
        return save()

    @classmethod
    def _save_animfsm_resource(cls, resource_obj):
        """Save an AnimStateMachine resource."""
        save = getattr(resource_obj, "save", None)
        if not callable(save):
            return False
        return save()

    @classmethod
    def _save_animtimeline_resource(cls, resource_obj):
        """Save an AnimationTimeline resource."""
        save = getattr(resource_obj, "save", None)
        if not callable(save):
            return False
        return save()

    @classmethod
    def flush_scheduled_saves(cls, key: Optional[str] = None, *, force: bool = False):
        """Execute due scheduled saves. If key is given, only flush that key."""
        now = time.perf_counter()

        if key is not None:
            record = cls._scheduled_saves.get(key)
            if not record:
                if not cls._pending_document_write_records:
                    return False
                # A runtime owner (for example RenderEffect.flush()) may have
                # submitted the shared path before its Inspector controller
                # reaches the footer in the same frame. Return that exact
                # receipt so DocumentRegistry can still own completion.
                pending = cls._pending_document_write_records.get(path_key(key), ())
                return pending[-1].ticket if pending else False
            if not force and bool(record.get("wait_one_flush", False)):
                record["wait_one_flush"] = False
                return False
            if not force and now < float(record.get("deadline", 0.0)):
                return False
            result: object = True
            try:
                save_fn = record.get("save_fn")
                if callable(save_fn):
                    value = save_fn()
                    result = False if value is False else (True if value is None else value)
            finally:
                cls._scheduled_saves.pop(key, None)
            return result

        due_keys = []
        for k, v in cls._scheduled_saves.items():
            if not force and bool(v.get("wait_one_flush", False)):
                v["wait_one_flush"] = False
                continue
            if force or now >= float(v.get("deadline", 0.0)):
                due_keys.append(k)
        for k in due_keys:
            record = cls._scheduled_saves.get(k)
            try:
                if record:
                    save_fn = record.get("save_fn")
                    if callable(save_fn):
                        save_fn()
            finally:
                cls._scheduled_saves.pop(k, None)
        return bool(due_keys)

    @classmethod
    def flush_all_asset_writes(cls, *, database=None) -> None:
        """Wait for pending writes and return the outcome of any pending model Apply."""
        cls.flush_scheduled_saves(force=True)
        from infernux.core.document_store import DocumentStore

        DocumentStore.flush()
        cls.poll_pending_asset_writes()
        database = database if database is not None else cls._asset_database
        if database is not None:
            return database.complete_pending_model_reimport()
        return None

    @classmethod
    def begin_asset_write_flush(cls) -> None:
        """Submit all pending asset snapshots without blocking the UI thread.

        Call :meth:`asset_writes_idle` from a frame-driven transaction until
        it returns ``True``.  This preserves the same durable boundary as
        ``flush_all_asset_writes`` without turning a Player-build click into a
        synchronous filesystem stall.
        """
        cls.flush_scheduled_saves(force=True)

    @classmethod
    def asset_writes_idle(cls) -> bool:
        """Poll submitted writes and report whether the durable queue drained."""
        cls.poll_pending_asset_writes()
        if cls._pending_document_write_records or getattr(cls._asset_database, "model_reimport_pending", False):
            return False
        from infernux.core.document_store import DocumentStore

        return DocumentStore.is_idle()

    # ==========================================================================
    # Internal helpers
    # ==========================================================================

    @classmethod
    def _native_engine(cls):
        """Return the underlying C++ engine handle (unwrap Python wrapper if needed)."""
        engine = cls._engine
        if engine is None:
            return None
        return getattr(engine, '_engine', engine)

    @classmethod
    def _resolve_registry(cls):
        """Resolve the C++ AssetRegistry singleton (lazy, cached)."""
        from infernux.lib import AssetRegistry

        return AssetRegistry.instance()

    @classmethod
    def _get_registry(cls):
        """Return the cached AssetRegistry, resolving lazily if needed."""
        if cls._registry is None:
            cls._registry = cls._resolve_registry()
        return cls._registry

    @classmethod
    def _get_guid_from_path(cls, path: str) -> Optional[str]:
        if not cls._asset_database:
            return None
        guid = cls._asset_database.get_guid_from_path(path)
        return guid if guid else None

    @classmethod
    def _get_path_from_guid(cls, guid: str) -> Optional[str]:
        if not cls._asset_database:
            return None
        path = cls._asset_database.get_path_from_guid(guid)
        return path if path else None

    @classmethod
    def _current_asset_error(cls, guid: str) -> str:
        from infernux.application import Application

        if not guid or Application.is_player():
            return ""
        lookup = getattr(cls._asset_database, "get_import_error", None)
        return str(lookup(guid) or "") if lookup is not None else ""

    @classmethod
    def _get_cached(cls, guid: str) -> Optional[Any]:
        play_cache = cls._runtime_data_asset_cache()
        if play_cache is not None:
            isolated = play_cache.get(guid)
            if isolated is not None:
                return isolated
        # Bounded LRU texture cache (move_to_end on hit)
        tex = cls._texture_cache.get(guid)
        if tex is not None:
            cls._texture_cache.move_to_end(guid)
            return tex
        ref = cls._cache.get(guid)
        if ref is not None:
            obj = ref()
            if obj is not None:
                if isinstance(obj, Material) and obj._disposed:
                    del cls._cache[guid]
                    return None
                if isinstance(obj, AnimationClip3D) and obj._publication_revision >= 0:
                    from infernux.lib import AssetDependencyGraph

                    if obj._publication_revision != AssetDependencyGraph.instance().get_content_revision(guid):
                        del cls._cache[guid]
                        return None
                if play_cache is not None:
                    from infernux.core.data_asset import DataAsset

                    if isinstance(obj, DataAsset):
                        isolated = obj._clone_for_play()
                        play_cache[guid] = isolated
                        return isolated
                return obj
            # Dead reference — clean up
            del cls._cache[guid]
        return None

    @classmethod
    def _put_cache(cls, guid: str, asset) -> None:
        play_cache = cls._runtime_data_asset_cache()
        if play_cache is not None:
            from infernux.core.data_asset import DataAsset

            if isinstance(asset, DataAsset):
                asset._mark_play_isolated()
                play_cache[guid] = asset
                return
        if isinstance(asset, Texture):
            cls._texture_cache[guid] = asset
            cls._texture_cache.move_to_end(guid)
            while len(cls._texture_cache) > cls._MAX_TEXTURE_CACHE_ENTRIES:
                cls._texture_cache.popitem(last=False)
        try:
            cls._cache[guid] = weakref.ref(asset)
        except TypeError:
            # Object doesn't support weakref (e.g. some pybind types) —
            # caching is best-effort and the asset will simply be reloaded
            # next time it is requested.
            pass

    @classmethod
    def _type_from_extension(cls, ext: str) -> Optional[Type]:
        """Map file extension to Python asset type."""
        ext = ext.lower()
        if ext == ".inxmesh" or ext in MESH_EXTENSIONS:
            return Mesh
        if ext == ".inxtex":
            return Texture
        if ext == ".inxrtex":
            from infernux.core.render_texture import RenderTexture
            return RenderTexture
        if ext in MATERIAL_EXTENSIONS:
            return Material
        if ext in IMAGE_EXTENSIONS:
            return Texture
        if ext in SHADER_SOURCE_EXTENSIONS:
            return Shader
        if ext in AUDIO_EXTENSIONS:
            return AudioClip
        if ext in PHYSIC_MATERIAL_EXTENSIONS:
            return PhysicMaterial
        if ext in ANIMCLIP_EXTENSIONS:
            return AnimationClip
        if ext in ANIMCLIP3D_EXTENSIONS:
            return AnimationClip3D
        if ext in ANIMFSM_EXTENSIONS or ext in TIMELINEFSM_EXTENSIONS:
            return AnimStateMachine
        if ext in ANIMTIMELINE_EXTENSIONS:
            return AnimationTimeline
        if ext in {".effect", ".effectgroup"}:
            from infernux.renderstack.render_effect import RenderEffect
            return RenderEffect
        if ext in PARTICLE_GRAPH_EXTENSIONS:
            from infernux.particle.asset import ParticleGraphAsset
            return ParticleGraphAsset
        if ext in {".inxdata", ".inxasset"}:
            from infernux.core.data_asset import DataAsset
            return DataAsset
        if ext == ".rendertexture":
            from infernux.core.render_texture import RenderTexture
            return RenderTexture
        return None

    @classmethod
    def _load_by_type(cls, path: str, asset_type: Optional[Type], *, guid: str = "") -> Optional[Any]:
        """Keep the catalog identity when a GUID resolved to a cooked path."""
        from infernux.core.render_texture import RenderTexture
        if asset_type is Mesh:
            return Mesh.load(path)
        if asset_type is RenderTexture:
            return RenderTexture.load(path)
        if asset_type is Material or (asset_type is None and path.endswith(".mat")):
            return Material.load(path)
        # Shader is a static utility — return a ShaderAssetInfo descriptor instead
        if asset_type is Shader:
            from infernux.core.asset_types import ShaderAssetInfo
            guid = guid or cls._get_guid_from_path(path) or ""
            return ShaderAssetInfo.from_path(path, guid=guid)
        if asset_type is AudioClip:
            return AudioClip.load(path)
        if asset_type is PhysicMaterial:
            return PhysicMaterial.load(path)
        if asset_type is AnimationClip:
            return AnimationClip.load(path)
        if asset_type is AnimationClip3D:
            return AnimationClip3D.load(path)
        if asset_type is AnimStateMachine:
            return AnimStateMachine.load(path)
        if asset_type is AnimationTimeline:
            return AnimationTimeline.load(path)
        from infernux.renderstack.render_effect import EditableRenderEffectGroup, RenderEffect
        if asset_type is RenderEffect or (
            asset_type is None
            and path.lower().endswith((".effect", ".effectgroup"))
        ):
            try:
                from infernux.renderstack.render_effect_asset import (
                    RenderEffectAsset,
                    RenderEffectGroupAsset,
                    read_render_effect_document,
                )
                from infernux.renderstack.render_effect_compiler import (
                    RenderEffectArtifactRegistry,
                )

                guid = guid or cls._get_guid_from_path(path) or ""
                from infernux.application import Application

                artifact = None
                if Application.is_player() or path.lower().endswith((".inxdoc", ".inxeffect")):
                    document = read_render_effect_document(path)
                else:
                    artifact, document = RenderEffectArtifactRegistry.compile_and_publish(
                        path,
                        guid=guid,
                        replace_live_document=False,
                    )
                    cls._publish_compile_diagnostic(path)
                if isinstance(document, RenderEffectAsset):
                    effect = RenderEffect(document, file_path=path, guid=guid)
                    if artifact is not None:
                        effect._artifact_revision = artifact.revision
                    return effect
                if isinstance(document, RenderEffectGroupAsset):
                    return EditableRenderEffectGroup(
                        document,
                        file_path=path,
                        guid=guid,
                    )
                return None
            except (OSError, RuntimeError, TypeError, ValueError):
                return None
        from infernux.particle.asset import ParticleGraphAsset
        if asset_type is ParticleGraphAsset or (
            asset_type is None and path.lower().endswith(".particlegraph")
        ):
            try:
                from infernux.particle.artifact import ParticleArtifactRegistry

                guid = guid or cls._get_guid_from_path(path) or ""
                ParticleArtifactRegistry.compile_path(path, guid=guid)
                cls._publish_compile_diagnostic(path)
                return ParticleGraphAsset.load(path)
            except (OSError, RuntimeError, TypeError, ValueError):
                return None
        from infernux.core.data_asset import DataAsset
        if asset_type is DataAsset or (
            asset_type is None and path.lower().endswith(".inxdata")
        ):
            return DataAsset.load(path)
        return None

    @classmethod
    def _schedule_gpu_texture_reload(cls, path: str) -> None:
        """Queue the GPU refresh after the imported pixels have been published."""
        key = cls._normalize_asset_path(path) or path_key(path)
        with cls._pending_gpu_texture_reloads_lock:
            cls._pending_gpu_texture_reloads[key] = path

    @classmethod
    def flush_pending_gpu_texture_reloads(
        cls,
        *,
        paths: Optional[List[str]] = None,
        max_items: Optional[int] = 1,
    ) -> int:
        """Publish queued GPU textures at a safe point without an unbounded frame.

        Normal post-draw ticks publish one texture. Explicit import UI may pass
        ``paths`` to synchronously publish only the asset the user applied.
        """
        if max_items is not None and max_items < 1:
            raise ValueError("max_items must be positive or None")
        with cls._pending_gpu_texture_reloads_lock:
            if not cls._pending_gpu_texture_reloads:
                return 0
            if paths is None:
                keys = list(islice(cls._pending_gpu_texture_reloads, max_items))
            else:
                keys = []
                for path in paths:
                    key = cls._normalize_asset_path(path) or path_key(path)
                    if key in cls._pending_gpu_texture_reloads and key not in keys:
                        keys.append(key)
                        if len(keys) == max_items:
                            break
            pending = [
                cls._pending_gpu_texture_reloads.pop(key)
                for key in keys
            ]
        for path in pending:
            cls._reload_gpu_texture_now(path)
        return len(pending)

    @classmethod
    def _reload_gpu_texture_now(cls, path: str) -> None:
        """Refresh the renderer's texture after CPU-side import publication."""
        native = cls._native_engine()
        if native is not None and hasattr(native, 'reload_texture'):
            native.reload_texture(path)

    @classmethod
    def is_meta_watcher_suppressed(cls, path: str) -> bool:
        """Return whether the current .meta watcher event should be ignored."""
        normalized = cls._normalize_asset_path(path)
        if not normalized:
            return False
        expiry = cls._meta_write_suppression.get(normalized)
        if expiry is None:
            return False
        if time.monotonic() < expiry:
            return True
        cls._meta_write_suppression.pop(normalized, None)
        return False

    @classmethod
    def _watcher_echo_key(cls, event_type: str, path: str, destination: str = ""):
        return (
            event_type,
            cls._normalize_asset_path(path),
            cls._normalize_asset_path(destination),
        )

    @classmethod
    def _suppress_watcher_echo(
        cls,
        event_type: str,
        path: str,
        destination: str = "",
        *,
        match_any: bool = False,
    ) -> None:
        if match_any:
            fingerprint = None
        else:
            target = destination if event_type == "moved" else path
            fingerprint = cls._capture_file_fingerprint(target)
        cls._remember_watcher_echo(event_type, path, destination, fingerprint)

    @classmethod
    def _remember_watcher_echo(cls, event_type, path, destination, fingerprint):
        # Keep the exact fingerprint until the watcher presents it. A delayed
        # notification is a self-write only when its committed bytes match.
        key = cls._watcher_echo_key(event_type, path, destination)
        cls._watcher_echo_suppression[key] = fingerprint
        if event_type == "moved":
            # The watcher can see the catalog after relocation and submit this
            # rename as a write at the destination because the source is gone.
            destination_key = cls._watcher_echo_key("modified", destination)
            cls._watcher_echo_suppression[destination_key] = fingerprint

    @classmethod
    def is_watcher_echo_suppressed(cls, event_type: str, path: str, destination: str = "") -> bool:
        normalized = path_key(path) if path else ""
        if event_type == "modified" and normalized:
            # A watcher can run before the main thread polls the native ticket.
            # Inspect completed records directly so the editor's own replace is
            # acknowledged by commit fingerprint, not by a time window.
            for record in cls._pending_document_write_records.get(normalized, ()):
                if not record.ticket.is_complete:
                    continue
                if record.ticket.status != "succeeded":
                    continue
                committed = record.ticket.committed_file_state
                if committed is not None and cls._file_state_matches(path, committed):
                    cls._register_self_write_commit(record)
                    return True

            if cls._acknowledge_self_write(normalized, path):
                return True

        key = cls._watcher_echo_key(event_type, path, destination)
        suppression = cls._watcher_echo_suppression.get(key)
        if suppression is None:
            return False
        expected_fingerprint = suppression
        if expected_fingerprint is None:
            cls._watcher_echo_suppression.pop(key, None)
            return False
        target = destination if event_type == "moved" else path
        current_fingerprint = cls._capture_file_fingerprint(target)
        if current_fingerprint == expected_fingerprint:
            return True
        cls._watcher_echo_suppression.pop(key, None)
        return False

    @classmethod
    def _schedule_model_instance_sync(cls, guid, baseline):
        # The scene still has the scale from before the first unapplied publication.
        cls._pending_model_instance_sync.setdefault(guid, baseline)
        native = cls._native_engine()
        if native is None or not native.frame_work.active:
            cls.flush_model_instance_sync()

    @classmethod
    def flush_model_instance_sync(cls) -> None:
        if not cls._pending_model_instance_sync:
            return
        from infernux.engine.scene_manager import SceneFileManager

        editor = SceneFileManager.instance()
        if editor is not None and editor._is_play_mode():
            return
        registry = cls._get_registry()
        for guid, (previous_version, previous_scale) in tuple(cls._pending_model_instance_sync.items()):
            current_version, current_scale = cls._resident_model_baseline(guid)
            if current_scale is not None and current_version != previous_version:
                from infernux.engine.model_instance_sync import synchronize_loaded_model_instances

                ratio = current_scale / previous_scale if previous_scale is not None else 1.0
                synchronize_loaded_model_instances(guid, scale_ratio=ratio)
                cls._pending_model_instance_sync[guid] = (current_version, current_scale)
            if registry.pending_mesh_reload(guid) is None:
                del cls._pending_model_instance_sync[guid]

    @classmethod
    def _invalidate_project_panel_cache(cls) -> None:
        """Refresh Project Panel listing (embedded materials/animations depend on .meta)."""
        from infernux.engine.bootstrap import EditorBootstrap
        bs = EditorBootstrap.instance()
        pp = getattr(bs, "project_panel", None) if bs else None
        if pp is not None:
            pp.invalidate_dir_cache()
            native = cls._native_engine()
            if native is not None and hasattr(native, "request_full_speed_frame"):
                native.request_full_speed_frame()

    @classmethod
    def _prime_material_preview(cls, path: str, material_json: str = "") -> None:
        """Schedule the first material thumbnail as part of asset publication."""
        if os.path.splitext(path)[1].lower() != ".mat":
            return
        native = cls._native_engine()
        if native is None or not hasattr(native, "query_or_schedule_material_preview"):
            return
        try:
            normalized = resolved_path(path)
            live_document = str(material_json or "")
            stamp = 0 if live_document else int(os.stat(normalized).st_mtime_ns)
            resource_key = f"mat|{normalized}"
            native.query_or_schedule_material_preview(
                resource_key,
                normalized,
                live_document,
                stamp,
                bool(live_document),
            )
            if hasattr(native, "request_full_speed_frame"):
                native.request_full_speed_frame()
        except (OSError, RuntimeError) as exc:
            Debug.log_suppressed("AssetManager._prime_material_preview", exc)

    @staticmethod
    def _normalize_asset_path(path: str) -> str:
        return portable_path(path_key(path)) if path else ""

    @classmethod
    def _invalidate_texture_ui_cache(cls, path: str) -> None:
        """Invalidate editor-side UI texture previews for a texture asset path."""
        # Resolve GUID — the UI cache is keyed by GUID when possible
        guid = cls._get_guid_from_path(path)
        normalized = cls._normalize_asset_path(path)
        # Collect all identifiers to invalidate (GUID + path variants)
        identifiers = {path, normalized, normalized.replace("/", "\\")}
        if guid:
            identifiers.add(guid)

        from infernux.ui import get_shared_cache
        cache = get_shared_cache()
        native = cls._native_engine()
        if guid:
            cache.release_imported(native, (guid,))
        for ident in identifiers:
            if ident and ident != guid:
                cache.invalidate(ident)

        if native is not None:
            for ident in identifiers:
                if ident:
                    native.invalidate_texture_preview_task(f"ui_img|{ident}")

        observer = asset_editor_observer()
        if observer is not None:
            observer.invalidate_resource_preview(path)
            observer.invalidate_texture_thumbnail(path)

    @classmethod
    def _invalidate_material_ui_cache(cls, path: str) -> None:
        """Invalidate editor-side cached material thumbnails for a material path."""
        if not path:
            return

        # The Inspector changes the native preview stamp 120 ms after edits settle.
        # The Project panel detects file timestamp changes after saving.
        # Both paths schedule their own preview updates.

        observer = asset_editor_observer()
        if observer is not None:
            observer.invalidate_material_thumbnail(path)

    @classmethod
    def _remove_material_pipeline(cls, material_key: str) -> None:
        """Remove MaterialPipelineManager render data by material key."""
        native = cls._native_engine()
        if native is not None and hasattr(native, 'remove_material_pipeline') and material_key:
            native.remove_material_pipeline(material_key)

    @classmethod
    def _remove_material_pipeline_by_path(cls, path: str) -> None:
        """Remove MaterialPipelineManager render data for a material by file path.

        The pipeline manager keys by material name (stem of filename), so we
        derive the key from the path and call engine.remove_material_pipeline().
        """
        import os
        native = cls._native_engine()
        if native is None or not hasattr(native, 'remove_material_pipeline'):
            return
        mat_name = os.path.splitext(os.path.basename(path))[0]
        if mat_name:
            native.remove_material_pipeline(mat_name)

    @classmethod
    def invalidate_project_panel_cache(cls) -> None:
        """Refresh Project Panel listing after meta/import changes (explicit call only)."""
        cls._invalidate_project_panel_cache()
