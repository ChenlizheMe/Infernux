"""
Asset reference types for InxComponent serialized fields.

Provides GUID-based asset references that lazily resolve to loaded assets.
They mirror the C++ ``AssetRef<T>`` pattern and integrate with the Inspector.

All asset ref types inherit from ``AssetRefBase`` and override ``_do_resolve``.
"""

from __future__ import annotations

import os
from typing import Any, Optional
from infernux.components.value_ownership import UNSET, resolve_in_value_world


def _get_asset_database():
    """Use the database owned by the current AssetManager lifecycle."""
    from infernux.core.assets import AssetManager

    return AssetManager._asset_database


class AssetRefBase:
    """Base class for GUID-based asset references.

    Stores a GUID string and lazily resolves to the loaded asset via
    ``AssetManager``.
    """

    __slots__ = ("_guid", "_cached", "_path_hint", "_cache_revision")

    def __init__(self, guid: str = "", path_hint: str = ""):
        from .asset_reference_types import canonical_asset_reference_identity

        self._guid, self._path_hint = canonical_asset_reference_identity(guid, path_hint)
        self._cached = None
        self._cache_revision = None

    # ── GUID ───────────────────────────────────────────────────────────

    @property
    def guid(self) -> str:
        return self._guid

    @guid.setter
    def guid(self, value: str):
        value = str(value or "").strip()
        if value != self._guid:
            self._guid = value
            self.invalidate()

    @property
    def path_hint(self) -> str:
        """Current editor path when known, otherwise the authoring hint."""
        if self._guid:
            from infernux.application import Application

            # A packed Player resolves GUIDs from its catalog. Importing the
            # editor mutation service here would load the whole document UI
            # when deserializing the first texture reference.
            if not Application.is_player():
                try:
                    from infernux.engine.interaction import AssetMutationService

                    mutations = AssetMutationService.instance()
                    if mutations is not None:
                        resolved = mutations.resolve_path_hint(self._guid)
                        if resolved:
                            return resolved
                except ImportError:
                    pass
            database = _get_asset_database()
            # Duck-typed: headless play mode injects plain-Python database
            # stubs that may not implement the display-path lookup.
            resolve_path = getattr(database, "get_path_from_guid", None)
            if callable(resolve_path):
                resolved = str(resolve_path(self._guid) or "")
                if resolved:
                    return resolved
        return self._path_hint

    @path_hint.setter
    def path_hint(self, value: str):
        self._path_hint = str(value or "").strip()

    # ── Resolution ─────────────────────────────────────────────────────

    def resolve(self):
        """Attempt to resolve the GUID to a loaded asset.

        Returns the asset object, or ``None`` if not found.
        Subclasses override ``_do_resolve``.
        """
        from infernux.core.assets import AssetManager

        if self._guid and AssetManager._current_asset_error(self._guid):
            self.invalidate()
            return None
        revision = self._cache_revision
        if self._cached is not None and (revision is None or revision.current):
            return self._cached
        if not self._guid:
            return None
        self._cache_revision = AssetManager._reference_revision(self._guid)
        self._cached = None
        self._cached = self._do_resolve()
        return self._cached

    def _seed_cache(self, asset) -> None:
        """Keep an assigned object until its GUID is republished."""
        self._cached = asset
        self._cache_revision = None
        if asset is not None and self._guid:
            from infernux.core.assets import AssetManager

            self._cache_revision = AssetManager._reference_revision(self._guid)

    def _do_resolve(self):
        """Override in subclass to call the appropriate AssetManager loader."""
        return None

    def invalidate(self):
        """Clear the cached resolved object (GUID is kept)."""
        self._cached = None
        self._cache_revision = None

    # ── Serialization ──────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {"guid": self._guid}

    @classmethod
    def from_dict(cls, d: dict) -> "AssetRefBase":
        if type(d) is not dict:
            raise TypeError("asset reference document must be an object")
        if "guid" not in d:
            raise ValueError("asset reference document requires guid")
        if type(d["guid"]) is not str:
            raise TypeError("asset reference guid must be a string")
        return cls(guid=d["guid"])

    # ── Display ────────────────────────────────────────────────────────

    @property
    def display_name(self) -> str:
        path_hint = self.path_hint
        if path_hint:
            return os.path.basename(path_hint)
        if self._guid:
            return f"GUID:{self._guid[:8]}…"
        return "None"

    @property
    def is_missing(self) -> bool:
        """True if we have a GUID but resolution failed."""
        if not self._guid:
            return False
        return self.resolve() is None

    def __bool__(self):
        return bool(self._guid)

    def __eq__(self, other):
        if isinstance(other, AssetRefBase):
            if not self._guid and not other._guid:
                return type(self) is type(other)
            return self._guid == other._guid
        return NotImplemented

    def __hash__(self):
        return hash(self._guid)

    def __repr__(self):
        cls_name = type(self).__name__
        return f"{cls_name}(guid='{self._guid}', path_hint='{self._path_hint}')"


class GenericAssetRef(AssetRefBase):
    """Typed reference for registered assets without a specialized wrapper."""

    __slots__ = ("_asset_type",)

    def __init__(self, asset_type: str, guid: str = "", path_hint: str = ""):
        from .asset_reference_types import asset_type_registry

        descriptor = asset_type_registry.require(asset_type)
        super().__init__(guid=guid, path_hint=path_hint)
        self._asset_type = descriptor.type_id

    @property
    def asset_type(self) -> str:
        return self._asset_type

    def _do_resolve(self):
        from infernux.core.assets import AssetManager

        return AssetManager.load_by_guid(self._guid)


class TextureRef(AssetRefBase):
    """Reference to a Texture asset."""

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.core.texture import Texture
        return AssetManager.load_by_guid(self._guid, asset_type=Texture)


class RenderTextureRef(AssetRefBase):
    """Persistent reference to one shared RenderTexture, not its pixel contents."""

    def resolve(self):
        # AssetManager owns reference invalidation; the native owner already
        # provides sharing. A second cache here would hide deletion/Undo.
        return self._do_resolve() if self._guid else None

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.core.render_texture import RenderTexture

        return AssetManager.load_by_guid(self._guid, asset_type=RenderTexture)


class ShaderRef(AssetRefBase):
    """Reference to a Shader asset (resolves to ShaderAssetInfo)."""

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.core.shader import Shader
        return AssetManager.load_by_guid(self._guid, asset_type=Shader)


class AudioClipRef(AssetRefBase):
    """Reference to an AudioClip asset."""

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.core.audio_clip import AudioClip
        return AssetManager.load_by_guid(self._guid, asset_type=AudioClip)


class DataAssetRef(AssetRefBase):
    """GUID selector, or a domain-owned reference materialized by a field codec.

    A public raw GUID selector keeps the existing current-domain behavior.
    Private owner None is a source token; an integer owns a concrete domain.
    GUID equality/hash remain catalog identity, independent of owner metadata.
    """

    def __init__(self, guid: str = "", path_hint: str = "", *, _owner_world_id=UNSET):
        super().__init__(guid=guid, path_hint=path_hint)
        self._value_owner_world_id = _owner_world_id

    def resolve(self):
        if not self._guid:
            return None
        owner = self._value_owner_world_id
        if owner is UNSET:
            return self._do_resolve()  # Public contextual selector contract.
        if owner is None:
            return None  # Source documents do not choose a live domain.
        from infernux.engine.runtime_dispatch import assert_runtime_owner_thread
        assert_runtime_owner_thread()
        # Use the real domain cache on every read; never retain a mutable value
        # in this wrapper after the cache is flushed or its World is retired.
        return resolve_in_value_world(owner, self._do_resolve)

    def __copy__(self):
        return type(self)(guid=self._guid, path_hint=self._path_hint,
                          _owner_world_id=self._value_owner_world_id)

    def __deepcopy__(self, memo):
        result = self.__copy__()
        memo[id(self)] = result
        return result

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.core.data_asset import DataAsset

        return AssetManager.load_by_guid(self._guid, asset_type=DataAsset)


class PhysicMaterialRef(AssetRefBase):
    """Reference to the current shared Python PhysicMaterial proxy."""

    __slots__ = ("_is_instance",)

    def __init__(self, guid: str = "", path_hint: str = ""):
        super().__init__(guid, path_hint)
        self._is_instance = False

    def __copy__(self):
        copied = type(self)(guid=self._guid, path_hint=self._path_hint)
        copied._cached, copied._is_instance = self._cached, self._is_instance
        return copied

    def __deepcopy__(self, memo):
        copied = self.__copy__()
        memo[id(self)] = copied
        return copied

    def __bool__(self):
        return bool(self._guid) or self._cached is not None

    def __eq__(self, other):
        if isinstance(other, PhysicMaterialRef):
            if self._guid or other._guid:
                return self._guid == other._guid
            return self._cached is other._cached and self._is_instance == other._is_instance
        return NotImplemented

    def __hash__(self):
        return hash(self._guid) if self._guid else hash((id(self._cached), self._is_instance))

    @property
    def display_name(self):
        if not self._guid and self._cached is not None:
            return self._cached.name or "Surface instance"
        return super().display_name

    def resolve(self):
        # The native registry owns publication/deletion. A GUID-local cache
        # would keep returning a deleted or replaced resource. Runtime-only
        # materials have no catalog identity and retain their assigned proxy.
        if self._guid:
            self._is_instance = False
            self._cached = self._do_resolve()
        return self._cached

    def _do_resolve(self):
        from infernux.core.physic_material import PhysicMaterial
        return PhysicMaterial.load_by_guid(self._guid)


class AnimStateMachineRef(AssetRefBase):
    """Reference to an AnimStateMachine (.animfsm) asset. GUID is the only identity."""

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.core.anim_state_machine import AnimStateMachine

        return AssetManager.load_by_guid(self._guid, AnimStateMachine)


class ParticleGraphRef(AssetRefBase):
    """GUID reference to ParticleGraph or ParticleScript.

    Player resolves the cooked ParticleArtifact; Editor resolves its authoring
    ParticleGraphAsset without compiling or loading the runtime product.
    """

    def _do_resolve(self):
        from infernux.application import Application

        if Application.is_player():
            from infernux.core.assets import AssetManager

            return AssetManager.load_by_guid(self._guid)
        db = _get_asset_database()
        path = db.get_path_from_guid(self._guid) if db else ""
        if not path:
            return None
        if path.lower().endswith(".particle.py"):
            from pathlib import Path
            from infernux.particle.script import ParticleScriptCompiler

            return ParticleScriptCompiler().parse(
                Path(path).read_text(encoding="utf-8"),
                source_name=path,
            )
        from infernux.particle.asset import ParticleGraphAsset

        return ParticleGraphAsset.load(path)


class RenderEffectRef(AssetRefBase):
    """Reference to a ``.effect`` asset or reusable effect group source."""

    def __init__(self, effect=None, *, guid: str = "", path_hint: str = ""):
        if effect is None:
            super().__init__(guid=guid, path_hint=path_hint)
            return
        effect_guid = str(getattr(effect, "guid", "") or guid)
        effect_path = str(getattr(effect, "file_path", "") or path_hint)
        super().__init__(guid=effect_guid, path_hint=effect_path)
        self._seed_cache(effect)

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.renderstack.render_effect import RenderEffect

        return AssetManager.load_by_guid(self._guid, asset_type=RenderEffect)

    def __bool__(self):
        return bool(self._guid or self._cached is not None)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        effect = self.resolve()
        if effect is None:
            raise AttributeError(name)
        return getattr(effect, name)

    def __copy__(self):
        copied = RenderEffectRef(guid=self._guid, path_hint=self._path_hint)
        copied._cached = self._cached
        copied._cache_revision = self._cache_revision
        return copied

    def __deepcopy__(self, memo):
        return self.__copy__()


class TimelineFSMRef(AssetRefBase):
    """Reference to a Timeline state machine (.timelinefsm) asset.

    Stored as an AnimStateMachine with ``mode == 'timeline'`` (nodes are all
    timeline states); resolved the same way as an .animfsm. GUID only.
    """

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.core.anim_state_machine import AnimStateMachine

        return AssetManager.load_by_guid(self._guid, AnimStateMachine)


class AnimationClipRef(AssetRefBase):
    """Reference to an AnimationClip (.animclip2d) asset. GUID only."""

    def _do_resolve(self):
        db = _get_asset_database()
        path = db.get_path_from_guid(self._guid) if db else ""
        if not path:
            return None
        from infernux.core.animation_clip import AnimationClip
        return AnimationClip.load(path)


class AnimationClip3DRef(AssetRefBase):
    """Reference to an AnimationClip3D (.animclip3d) asset. GUID only."""

    def resolve(self):
        # Imported clips can be renamed or removed by model Apply. The animator
        # owns its playback cache; an authoring ref must observe current output.
        return self._do_resolve() if self._guid else None

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.core.animation_clip3d import AnimationClip3D

        return AssetManager.load_by_guid(self._guid, AnimationClip3D)


class AnimationTimelineRef(AssetRefBase):
    """Reference to an AnimationTimeline (.animtimeline) asset. GUID only."""

    def _do_resolve(self):
        db = _get_asset_database()
        path = db.get_path_from_guid(self._guid) if db else ""
        if not path:
            return None
        from infernux.core.animation_timeline import AnimationTimeline
        return AnimationTimeline.load(path)


# ---------------------------------------------------------------------------
# Asset type registry — central config for all ASSET-typed serialized fields.
#
# Each entry maps an *asset_type* name (used in ``serialized_field()``) to:
#   ref_class   — AssetRefBase subclass for wrapping/resolving the GUID
#   drag_type   — ImGui drag-drop payload type emitted by the Project panel
#   extensions  — file globs for the asset picker
#   display     — human-readable type label for the inspector object field
#   prefix      — short id prefix for the inspector widget
# ---------------------------------------------------------------------------

_ASSET_REF_CLASSES: dict[str, type[AssetRefBase]] = {}


def _ensure_ref_classes():
    """Populate Python reference bindings on first access."""
    if _ASSET_REF_CLASSES:
        return
    _ASSET_REF_CLASSES.update({
        "Material": MaterialRef,
        "Texture": TextureRef,
        "RenderTexture": RenderTextureRef,
        "Shader": ShaderRef,
        "AudioClip": AudioClipRef,
        "PhysicMaterial": PhysicMaterialRef,
        "AnimStateMachine": AnimStateMachineRef,
        "ParticleGraph": ParticleGraphRef,
        "RenderEffect": RenderEffectRef,
        "DataAsset": DataAssetRef,
        "AnimationClip": AnimationClipRef,
        "AnimationClip3D": AnimationClip3DRef,
        "AnimationTimeline": AnimationTimelineRef,
        "TimelineFSM": TimelineFSMRef,
    })


def register_asset_type(asset_type: str, *, ref_class, drag_type: str, extensions: tuple,
                        display: str, prefix: str):
    """Register a new asset type for use with ``FieldType.ASSET``.

    Call this early (e.g. in a plug-in's ``__init__``) to make the type
    available to serialization and the inspector.
    """
    from .asset_reference_types import AssetReferenceType, asset_type_registry

    _ensure_ref_classes()
    normalized_extensions = frozenset(
        str(item).removeprefix("*").casefold() for item in extensions
    )
    asset_type_registry.register(
        AssetReferenceType(
            type_id=asset_type,
            display_name=display,
            extensions=normalized_extensions,
            drag_types=(drag_type,),
            widget_prefix=prefix,
        ),
        replace=asset_type_registry.get(asset_type) is not None,
    )
    _ASSET_REF_CLASSES[asset_type] = ref_class


def get_asset_type_config(asset_type: str) -> Optional[dict]:
    """Return a dynamic view over the single asset-type registry."""
    from .asset_reference_types import asset_type_registry

    _ensure_ref_classes()
    descriptor = asset_type_registry.get(asset_type)
    ref_class = _ASSET_REF_CLASSES.get(
        descriptor.type_id if descriptor is not None else str(asset_type)
    )
    if descriptor is None or ref_class is None:
        return None
    return {
        "ref_class": ref_class,
        "drag_type": descriptor.drag_types[0],
        "extensions": descriptor.patterns,
        "display": descriptor.display_name,
        "prefix": descriptor.widget_prefix,
    }


def get_all_asset_type_configs() -> dict:
    """Return dynamic configs for all registered Python reference classes."""
    _ensure_ref_classes()
    return {
        asset_type: get_asset_type_config(asset_type)
        for asset_type in _ASSET_REF_CLASSES
    }


def create_asset_ref(
    asset_type: str,
    *,
    guid: str = "",
    path_hint: str = "",
) -> AssetRefBase:
    """Create the canonical specialized or generic reference for one type."""
    from .asset_reference_types import asset_type_registry

    _ensure_ref_classes()
    descriptor = asset_type_registry.require(asset_type)
    if descriptor.compatible_types:
        from .asset_reference_types import AssetReferenceCodec
        payload = AssetReferenceCodec.normalize(
            descriptor.type_id, {"guid": guid, "path_hint": path_hint}
        )
        if payload["asset_type"] not in descriptor.compatible_types:
            raise ValueError(f"{asset_type} requires a concrete asset type")
        descriptor = asset_type_registry.require(payload["asset_type"])
    ref_class = _ASSET_REF_CLASSES.get(descriptor.type_id)
    if ref_class is None:
        return GenericAssetRef(
            descriptor.type_id,
            guid=guid,
            path_hint=path_hint,
        )
    return ref_class(guid=guid, path_hint=path_hint)


def get_asset_type_for_ref(ref) -> Optional[str]:
    """Given an AssetRefBase instance or class, return its asset_type name."""
    _ensure_ref_classes()
    if isinstance(ref, GenericAssetRef):
        return ref.asset_type
    ref_cls = ref if isinstance(ref, type) else type(ref)
    for name, registered_ref_class in _ASSET_REF_CLASSES.items():
        if registered_ref_class is ref_cls:
            return name
    return None


class MaterialRef(AssetRefBase):
    """GUID-based reference to a Material asset.

    Lazily loads the Material through ``AssetManager.load_by_guid`` on first
    access and caches the result. GUID is the only asset identity; a ref
    without a GUID can only be a runtime-created material kept alive through
    the cached object. Native input is converted to the same canonical Python
    Material proxy returned by renderer and asset queries.

    Supports attribute forwarding to the underlying Material::

        mat_ref = MaterialRef(guid="abc123")
        mat_ref.set_color("_BaseColor", (1, 0, 0, 1))  # forwards to Material
    """

    def __init__(self, material=None, *, guid: str = "", path_hint: str = ""):
        if isinstance(material, str):
            token = material.strip()
            if os.path.sep in token or "/" in token or "\\" in token or os.path.splitext(token)[1]:
                from .asset_reference_types import _resolve_path_guid

                guid = _resolve_path_guid(token)
                super().__init__(guid=guid, path_hint=token if guid else "")
            else:
                super().__init__(guid=token, path_hint=path_hint)
            return
        if material is not None:
            from infernux.core.material import Material
            from infernux.lib import InxMaterial

            if isinstance(material, InxMaterial):
                material = Material.from_native(material)
            elif not isinstance(material, Material):
                raise TypeError("MaterialRef requires a Material, native InxMaterial, string, or None")
            super().__init__(guid=material.guid, path_hint=path_hint or material.file_path or "")
            self._seed_cache(material)
        else:
            super().__init__(guid=guid, path_hint=path_hint)

    def resolve(self):
        """Return the loaded Material, or ``None`` if missing."""
        if self._cached is not None and self._cached._disposed:
            self.invalidate()
        return super().resolve()

    def _do_resolve(self):
        from infernux.core.assets import AssetManager
        from infernux.core.material import Material

        return AssetManager.load_by_guid(self._guid, asset_type=Material)

    def __bool__(self):
        """True if the ref points to a valid material (asset or runtime)."""
        return bool(self._guid) or self._cached is not None

    @property
    def display_name(self) -> str:
        current_path = self.path_hint
        if current_path:
            return os.path.basename(current_path)
        if self._guid:
            return f"GUID:{self._guid[:8]}\u2026"
        # Runtime material — use its name directly
        mat = self._cached
        if mat is not None:
            try:
                native = getattr(mat, "native", mat)
                return native.name or "(Runtime Material)"
            except RuntimeError as exc:
                from infernux.debug import Debug
                Debug.log_suppressed("MaterialRef.display_name", exc)
        return "None"

    def __getattr__(self, name: str) -> Any:
        """Forward attribute access to the underlying Material."""
        if name.startswith("_"):
            raise AttributeError(name)
        mat = self.resolve()
        if mat is None:
            return None
        return getattr(mat, name)

    def __copy__(self):
        return type(self)(guid=self._guid) if self._guid else type(self)(self._cached)

    def __deepcopy__(self, memo):
        copied = self.__copy__()
        memo[id(self)] = copied
        return copied

    def __eq__(self, other):
        if other is None:
            return not self._guid and self._cached is None
        if isinstance(other, AssetRefBase):
            if self._guid or other._guid:
                return self._guid == other._guid
            return isinstance(other, MaterialRef) and self._cached is other._cached
        return NotImplemented

    def __hash__(self):
        if self._guid:
            return hash(self._guid)
        return hash(None) if self._cached is None else hash(id(self._cached))
