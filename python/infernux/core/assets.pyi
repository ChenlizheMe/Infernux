"""Type stubs for AssetManager."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Literal, Optional, Type, overload
from infernux.lib import AssetDatabase, AssetMutationResult
from .sandbox_files import SandboxPath

_META_SUPPRESSION_TIMEOUT: float
_DEFAULT_DEBOUNCE_SEC: float

class AssetFile:
    """Opaque loadable managed-file handle returned by ``find_assets``."""
    def __init__(self, _guid: str) -> None: ...
    def load(self, asset_type: Optional[Type] = ...) -> Optional[Any]: ...
    def read_bytes(self) -> bytes: ...
    def read_text(self, encoding: str = ...) -> str: ...


class AssetManager:
    """Python-side asset loading & caching manager (singleton pattern)."""

    @classmethod
    def initialize(cls, engine: Any) -> None:
        """Initialize the asset manager with the engine instance."""
        ...
    @classmethod
    def refresh_pending(cls) -> bool:
        """Return whether the native asset catalog is refreshing."""
        ...
    @classmethod
    @overload
    def load(
        cls,
        path: str,
        asset_type: Optional[Type] = ...,
        *,
        raw_filesystem: Literal[False] = ...,
    ) -> Optional[Any]: ...
    @classmethod
    @overload
    def load(cls, path: str, asset_type: None = ..., *, raw_filesystem: Literal[True]) -> SandboxPath: ...
    @classmethod
    @overload
    def load(
        cls,
        path: str,
        asset_type: Optional[Type] = ...,
        *,
        raw_filesystem: bool,
    ) -> Optional[Any] | SandboxPath: ...
    @classmethod
    def load_by_guid(cls, guid: str, asset_type: Optional[Type] = ...) -> Optional[Any]:
        """Load by GUID; Player particle assets return cooked ParticleArtifact values."""
        ...
    @classmethod
    @overload
    def find_assets(
        cls,
        pattern: str,
        asset_type: Optional[Type] = ...,
        *,
        raw_filesystem: Literal[False] = ...,
    ) -> List[AssetFile]: ...
    @classmethod
    @overload
    def find_assets(
        cls,
        pattern: str,
        asset_type: None = ...,
        *,
        raw_filesystem: Literal[True],
    ) -> List[SandboxPath]: ...
    @classmethod
    @overload
    def find_assets(
        cls,
        pattern: str,
        asset_type: Optional[Type] = ...,
        *,
        raw_filesystem: bool,
    ) -> List[AssetFile] | List[SandboxPath]: ...
    @classmethod
    def invalidate(cls, guid: str) -> None:
        """Remove a cached asset by GUID, forcing reload on next access."""
        ...
    @classmethod
    def invalidate_path(cls, path: str) -> None:
        """Remove a cached asset by path, forcing reload on next access."""
        ...
    @classmethod
    def flush(cls) -> None:
        """Clear the entire asset cache."""
        ...
    @classmethod
    def register_import_strategy(cls, asset_category: str, apply_fn: Callable[[str, object], bool]) -> None:
        """Register a custom import strategy for an asset category."""
        ...
    @classmethod
    def register_save_strategy(cls, asset_category: str, save_fn: Callable[[object], object]) -> None:
        """Register a custom save strategy for an asset category."""
        ...
    @classmethod
    def apply_import_settings(cls, asset_category: str, path: str, settings_obj: Any) -> bool:
        """Apply import settings to an asset and reimport it."""
        ...
    @classmethod
    def begin_model_reimport(cls, path: str, settings_obj: Any) -> Any: ...
    @classmethod
    def begin_import_settings_apply(cls, category: str, path: str, settings_obj: Any) -> Any: ...
    @classmethod
    def poll_model_reimport(cls, database: Any) -> AssetMutationResult | None: ...
    @classmethod
    def import_asset(cls, path: str, *, database: Any = ..., suppress_watcher_echo: bool = ..., write_scope: Any = ...) -> AssetMutationResult:
        """Import a new asset and publish its creation."""
        ...
    @classmethod
    def reimport_asset(cls, path: str, *, database: Any = ..., suppress_watcher_echo: bool = ...,
                       import_settings: dict | None = ...) -> AssetMutationResult:
        """Reimport an asset from disk."""
        ...
    @classmethod
    def move_asset(cls, old_path: str, new_path: str, *, database: Any = ...,
                     suppress_watcher_echo: bool = ..., origin: Any = ...,
                   operation_id: str = ..., publish_interaction: bool = ..., write_scope: Any = ...) -> AssetMutationResult:
        """Move or rename an asset, updating all references."""
        ...
    @classmethod
    def move_assets_batch(cls, moves: Any, *, database: Any = ..., suppress_watcher_echo: bool = ..., write_scope: Any = ...) -> Any: ...
    @classmethod
    def delete_asset(cls, path: str, *, database: Any = ..., suppress_watcher_echo: bool = ..., guid_hint: str = ..., write_scope: Any = ...) -> AssetMutationResult:
        """Delete an asset after evicting loaded state."""
        ...
    @classmethod
    def is_meta_watcher_suppressed(cls, path: str) -> bool: ...
    @classmethod
    def is_watcher_echo_suppressed(cls, event_type: str, path: str, destination: str = ...) -> bool: ...
    @classmethod
    def has_pending_local_revision(cls, file_path: str) -> bool: ...
    @classmethod
    def local_write_event_state(cls, file_path: str) -> str: ...
    @classmethod
    def note_imported_disk_change(cls, file_path: str, *, source_unchanged: bool = ...,
                                  capture_file_state: bool = ...) -> None: ...
    @classmethod
    def preview_dependency_signature(cls, file_path: str) -> int: ...
    @classmethod
    def note_asset_edit(cls, file_path: str, *, edit_revision: int = ..., document_id: str = ..., content_token: str = ..., expected_file_state: Any = ..., material_json: str = ...) -> Any: ...
    @classmethod
    def register_local_commit(cls, file_path: str, *, commit_token: str, content_token: str = ..., file_state: Any = ..., edit_revision: int = ..., document_id: str = ...) -> Any: ...
    @classmethod
    def invalidate_project_panel_cache(cls) -> None: ...
    @classmethod
    def schedule_save(cls, key: str, save_fn: Callable[[], object], debounce_sec: float = ...) -> None:
        """Schedule a debounced save operation."""
        ...
    @classmethod
    def schedule_asset_save(cls, asset_category: str, key: str, resource_obj: Any, debounce_sec: float = ...) -> None:
        """Schedule a debounced save for a specific asset."""
        ...
    @classmethod
    def cancel_scheduled_save(cls, key: str) -> bool: ...
    @classmethod
    def flush_scheduled_saves(cls, key: Optional[str] = ..., *, force: bool = ...) -> object:
        """Flush pending scheduled saves immediately."""
        ...
    @classmethod
    def poll_pending_asset_writes(cls) -> None: ...
    @classmethod
    def flush_pending_gpu_texture_reloads(cls, *, paths: Optional[List[str]] = ..., max_items: Optional[int] = ...) -> int: ...
    @classmethod
    def flush_all_asset_writes(cls, *, database: AssetDatabase | None = None) -> AssetMutationResult | None: ...
    @classmethod
    def set_material_save_snapshot(cls, file_path: str, json_str: str, *, edit_revision: int = ..., document_id: str = ..., expected_file_state: Any = ...) -> None: ...
    @classmethod
    def set_render_effect_save_snapshot(cls, file_path: str, json_str: str, *, edit_revision: int = ..., document_id: str = ..., expected_file_state: Any = ...) -> None: ...
    @classmethod
    def set_document_save_expected_state(cls, file_path: str, state: Any, *, edit_revision: int = ..., document_id: str = ...) -> None: ...
    @classmethod
    def on_material_saved(cls, path: str, material_json: str = ...) -> None:
        """Invalidate caches that depend on a material asset's file contents."""
        ...
