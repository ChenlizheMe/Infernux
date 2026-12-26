"""Shared UI texture cache.

Both the UI-Editor panel (ImGui preview) and the Game-View panel
(runtime overlay) need to load project textures and convert them to
ImGui-compatible texture IDs.  This module provides a single cache
so the work is done once, regardless of which panel loads the texture
first.

Cache keys are GUIDs resolved by the project AssetDatabase. This keeps
asset identity stable across file renames and moves.
"""

from __future__ import annotations

import os
from typing import Optional

from infernux.core.asset_ref import TextureRef
from infernux.core.assets import AssetManager
from infernux.lib import _Infernux
from infernux.engine.path_utils import resolved_path
from infernux.engine.platform_player_bootstrap import project_file_exists
from infernux.engine.texture_task_bridge import texture_stamp, query_or_schedule_texture


class UITextureCache:
    """GUID-keyed texture-resource → ImGui-texture-ID cache.

    Runtime UI should pass a :class:`TextureRef`; its GUID is resolved by the
    native imported-texture path, including cooked Player artifacts.
    String paths remain an explicit editor-preview boundary and are converted
    to a GUID exactly once.  The cache is shared
    as a module-level singleton via ``get_shared_cache()``.
    """

    def __init__(self):
        self._cache: dict[str, int] = {}  # GUID → tid
        self._path_to_key: dict[str, str] = {}  # path → GUID
        self._stamp: dict[str, int] = {}        # GUID → latest stamp
        self._pending_keys: set[str] = set()
        self._prefetch_failures: set[str] = set()
        self._released_imports: set[str] = set()
        self._generation: int = 0
        self._packet_bindings = None
        self._packet_engine = None
        self._pass_bindings: dict[str, tuple[int, bool, bool]] | None = None
        self._pass_observed: set[str] | None = None
        self._pass_engine = None

    def begin_submission_pass(self, engine):
        """Reuse resolved imported-texture bindings across elements in one UI submission pass."""
        self._pass_bindings = {}
        self._pass_observed = set()
        self._pass_engine = engine

    def end_submission_pass(self):
        self._pass_bindings = None
        self._pass_observed = None
        self._pass_engine = None

    def begin_command_packet(self):
        """Record GUID texture bindings used by one retained draw packet."""
        self._packet_bindings = {}
        self._packet_engine = None

    def end_command_packet(self):
        bindings, self._packet_bindings = self._packet_bindings, None
        self._packet_engine = None
        return bindings

    def binding_state(self, guid):
        return self._cache.get(guid, 0), guid in self._pending_keys

    def _get_imported(self, engine, guid, *, observe=True, retained=False):
        # Retained groups can still reference an image from a previous draw.
        # Only a new draw or an explicit preload may reacquire a released view.
        if guid in self._released_imports:
            if retained:
                return 0
            self._released_imports.remove(guid)
        if not guid:
            raise ValueError("UI TextureRef requires a non-empty GUID")
        # One retained element may paint many quads from the same atlas.
        # Reuse only a ready binding already observed in this capture.
        bindings = self._packet_bindings
        if bindings is not None and observe and engine is not None and engine is self._packet_engine:
            bound = bindings.get(guid)
            if bound and bound[0] and not bound[1] and self.binding_state(guid) == bound:
                return bound[0]
        pass_bindings = (
            self._pass_bindings
            if self._pass_bindings is not None and engine is not None and engine is self._pass_engine
            else None
        )
        pass_observed = self._pass_observed if pass_bindings is not None else None
        if pass_bindings is not None:
            pass_bound = pass_bindings.get(guid)
            if (
                pass_bound is not None
                and pass_bound[0]
                and not pass_bound[1]
                and self.binding_state(guid) == (pass_bound[0], False)
            ):
                if observe and _Infernux.__runtime_profile__ == "desktop":
                    if pass_observed is not None:
                        if guid not in pass_observed:
                            pass_observed.add(guid)
                            _Infernux._observe_presentation_asset(guid)
                    else:
                        _Infernux._observe_presentation_asset(guid)
                if bindings is not None:
                    if not bindings and observe:
                        self._packet_engine = engine
                    elif not observe or engine is not self._packet_engine:
                        self._packet_engine = None
                    bindings[guid] = (pass_bound[0], False)
                return pass_bound[0]
        native = engine.get_native_engine() if engine is not None else None
        if native is None:
            return 0
        query = getattr(native, "_get_imported_texture_ui_texture_id", None)
        if not callable(query):
            raise RuntimeError("The current engine lacks GUID-backed UI texture binding")
        if observe and _Infernux.__runtime_profile__ == "desktop":
            if pass_observed is not None:
                if guid not in pass_observed:
                    pass_observed.add(guid)
                    _Infernux._observe_presentation_asset(guid)
            else:
                _Infernux._observe_presentation_asset(guid)
        wait_ready = (
            observe
            and bindings is not None
            and isinstance(native, _Infernux.Infernux)
            and _Infernux.SceneManager.instance().is_playing()
        )
        if pass_bindings is not None:
            pass_bound = pass_bindings.get(guid)
            if (
                pass_bound is not None
                and (pass_bound[2] or not wait_ready)
                and self.binding_state(guid) == (pass_bound[0], pass_bound[1])
            ):
                if bindings is not None:
                    if not bindings and observe:
                        self._packet_engine = engine
                    elif not observe or engine is not self._packet_engine:
                        self._packet_engine = None
                    bindings[guid] = (pass_bound[0], pass_bound[1])
                return pass_bound[0]
        tid, pending = (
            query(f"ui_img|{guid}", guid, True) if wait_ready else query(f"ui_img|{guid}", guid)
        )
        tid = int(tid)
        pending = bool(pending)
        if tid != self._cache.get(guid, 0):
            self._generation += 1
        if tid:
            self._cache[guid] = tid
            self._prefetch_failures.discard(guid)
        else:
            self._cache.pop(guid, None)
        if pending:
            self._pending_keys.add(guid)
        else:
            self._pending_keys.discard(guid)
        if pass_bindings is not None:
            pass_bindings[guid] = (tid, pending, bool(wait_ready))
        if bindings is not None:
            if not bindings and observe:
                self._packet_engine = engine
            elif not observe or engine is not self._packet_engine:
                self._packet_engine = None
            bindings[guid] = self.binding_state(guid)
        return tid

    def prepare_imported(self, engine, guids, *, retained=False):
        """Advance authored image imports before an element becomes visible."""
        for guid in guids:
            if retained and guid in self._released_imports:
                continue
            if self._cache.get(guid) or guid in self._prefetch_failures:
                continue
            if not self._get_imported(engine, guid, observe=False) and guid not in self._pending_keys:
                self._prefetch_failures.add(guid)

    def release_imported(self, native, guids):
        """Release unused imported UI bindings, including the renderer's view.

        GUID bindings are shared. Release them after the last UI consumer stops
        using them. The renderer keeps views alive for frames already submitted.
        """
        for guid in guids:
            name = f"ui_img|{guid}"
            if native is not None and (guid in self._pending_keys or native.has_imgui_texture(name)):
                native.remove_imgui_texture(name)
            tracked = guid in self._cache or guid in self._pending_keys or guid in self._released_imports
            self.invalidate(guid)
            if tracked:
                self._released_imports.add(guid)

    # ── internal ─────────────────────────────────────────────────────

    def _resolve_key(self, tex_path: str) -> str:
        """Resolve *tex_path* to its required project asset GUID."""
        cached = self._path_to_key.get(tex_path)
        if cached:
            return cached
        guid = str(
            AssetManager.require_asset_database().get_guid_from_path(tex_path) or ""
        )
        if not guid:
            raise KeyError(f"UI texture is not registered in AssetDatabase: {tex_path}")
        self._path_to_key[tex_path] = guid
        return guid

    def _resolve_asset(self, identifier) -> tuple[str, str]:
        """Resolve an explicit editor preview path to its project GUID."""
        tex_path = os.fspath(identifier)
        return self._resolve_key(tex_path), tex_path

    # ── public API ───────────────────────────────────────────────────

    def get(self, engine, tex_path) -> int:
        """Resolve a texture GUID reference, live RenderTexture, or live TensorImageSource."""
        if isinstance(tex_path, TextureRef):
            return self._get_imported(engine, str(tex_path.guid or ""))

        from infernux.core.render_texture import RenderTexture
        from infernux.ui.neural_ui import TensorImageSource

        if isinstance(tex_path, RenderTexture):
            tex_path = tex_path._native
        if isinstance(tex_path, _Infernux._RenderTexture):
            return int(engine.get_native_engine()._get_render_texture_ui_texture_id(tex_path))
        if isinstance(tex_path, TensorImageSource):
            if engine is None:
                return 0
            native = engine.get_native_engine()
            if native is None:
                return 0
            key = f"tensor_img|{tex_path.instance_id}"
            rev = int(tex_path.revision)
            cached_tid = self._cache.get(key, 0)
            if cached_tid and self._stamp.get(key) == rev:
                has_tex = getattr(native, "has_imgui_texture", None)
                if not callable(has_tex) or has_tex(key):
                    return cached_tid
            if tex_path.tensor.device == "gpu":
                publish_gpu = getattr(native, "publish_compute_buffer_imgui_texture", None)
                if callable(publish_gpu):
                    native_buf, byte_offset = tex_path.pack_gpu_rgba8_buffer()
                    tid = int(
                        publish_gpu(
                            key,
                            native_buf,
                            int(byte_offset),
                            int(tex_path.width),
                            int(tex_path.height),
                            False,
                            False,
                        )
                    )
                else:
                    rgba = tex_path.to_rgba8_view_or_array()
                    flat = memoryview(rgba).cast("B")
                    native.submit_imgui_texture(key, flat, int(tex_path.width), int(tex_path.height), False, False)
                    tid = int(native.get_imgui_texture_id(key))
            else:
                rgba = tex_path.to_rgba8_view_or_array()
                flat = memoryview(rgba).cast("B")
                publish_cpu = getattr(native, "publish_immediate_imgui_texture", None)
                if callable(publish_cpu):
                    tid = int(publish_cpu(key, flat, int(tex_path.width), int(tex_path.height), False, False))
                else:
                    native.submit_imgui_texture(key, flat, int(tex_path.width), int(tex_path.height), False, False)
                    tid = int(native.get_imgui_texture_id(key))
            if tid != cached_tid or self._stamp.get(key) != rev:
                self._generation += 1
            if tid:
                self._cache[key] = tid
                self._stamp[key] = rev
                self._pending_keys.discard(key)
            else:
                self._cache.pop(key, None)
                self._stamp.pop(key, None)
                self._pending_keys.add(key)
            return tid
        if not tex_path:
            return 0
        key, tex_path = self._resolve_asset(tex_path)
        cached = self._cache.get(key)
        if engine is None:
            return 0
        native = engine.get_native_engine()
        if native is None:
            return 0
        from infernux.engine.project_context import get_project_root
        project_root = get_project_root()
        if not project_root and not os.path.isabs(tex_path):
            return 0
        abs_path = resolved_path(tex_path if os.path.isabs(tex_path) else os.path.join(project_root, tex_path))
        if not project_file_exists(abs_path):
            if self._cache.get(key, 0) != 0:
                self._generation += 1
            self._cache[key] = 0
            self._stamp[key] = 0
            self._pending_keys.discard(key)
            return 0

        stamp = texture_stamp(abs_path, "ui_cache")
        if stamp == 0:
            if self._cache.get(key, 0) != 0:
                self._generation += 1
            self._cache[key] = 0
            self._stamp[key] = 0
            self._pending_keys.discard(key)
            return 0

        resource_key = f"ui_img|{key}"
        if cached is not None and cached != 0 and self._stamp.get(key) == stamp:
            live = int(native.get_texture_preview_texture_id(resource_key))
            if live == cached:
                return cached
            if live != 0:
                self._generation += 1
                self._cache[key] = live
                return live
            self._cache.pop(key, None)
            self._stamp.pop(key, None)

        tid, _, _ = query_or_schedule_texture(
            native,
            resource_key,
            abs_path,
            int(stamp),
            nearest=False,
            srgb=False,
        )
        # Texture preview loading is asynchronous. A zero texture id means the
        # request was queued or failed for this frame; do not cache it as final,
        # or the UI will keep returning 0 forever for the same content stamp.
        if tid != 0:
            if self._cache.get(key) != tid or self._stamp.get(key) != int(stamp):
                self._generation += 1
            self._cache[key] = tid
            self._stamp[key] = int(stamp)
            self._pending_keys.discard(key)
        else:
            self._cache.pop(key, None)
            self._stamp.pop(key, None)
            self._pending_keys.add(key)
        return tid

    @property
    def generation(self) -> int:
        """Monotonic revision for native UI command-list caching."""
        return self._generation

    @property
    def has_pending(self) -> bool:
        """Whether asynchronous UI textures still need polling."""
        return bool(self._pending_keys)

    def get_bound(self, engine):
        """Return a callable ``f(tex_path) -> tid`` bound to *engine*.

        Avoids creating a fresh lambda every frame.
        """
        # Use functools.partial-like approach with a simple closure, cached per engine id
        key = id(engine)
        cached = getattr(self, '_bound_cache', None)
        if cached is not None and cached[0] == key:
            return cached[1]

        def _lookup(tex_path, _self=self, _eng=engine):
            return _self.get(_eng, tex_path)

        self._bound_cache = (key, _lookup)
        return _lookup

    def invalidate(self, identifier: Optional[str] = None):
        """Drop cached entries.  *identifier* may be a GUID or a file path."""
        if identifier is None:
            self._cache.clear()
            self._path_to_key.clear()
            self._stamp.clear()
            self._pending_keys.clear()
            self._prefetch_failures.clear()
            self._released_imports.clear()
            if self._pass_bindings is not None:
                self._pass_bindings.clear()
            if self._pass_observed is not None:
                self._pass_observed.clear()
            self._generation += 1
        else:
            # Direct removal (identifier is a GUID key)
            self._cache.pop(identifier, None)
            self._stamp.pop(identifier, None)
            self._pending_keys.discard(identifier)
            self._prefetch_failures.discard(identifier)
            self._released_imports.discard(identifier)
            if self._pass_bindings is not None:
                self._pass_bindings.pop(identifier, None)
            if self._pass_observed is not None:
                self._pass_observed.discard(identifier)
            # Resolve path → key and remove that too
            resolved = self._path_to_key.pop(identifier, None)
            if resolved and resolved != identifier:
                self._cache.pop(resolved, None)
                self._stamp.pop(resolved, None)
                self._pending_keys.discard(resolved)
                self._prefetch_failures.discard(resolved)
                self._released_imports.discard(resolved)
                if self._pass_bindings is not None:
                    self._pass_bindings.pop(resolved, None)
                if self._pass_observed is not None:
                    self._pass_observed.discard(resolved)
            self._generation += 1


# ── module-level singleton ────────────────────────────────────────────

_shared: Optional[UITextureCache] = None


def get_shared_cache() -> UITextureCache:
    """Return (creating if needed) the module-level shared cache."""
    global _shared
    if _shared is None:
        _shared = UITextureCache()
    return _shared
