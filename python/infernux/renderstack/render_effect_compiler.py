"""Compile reusable RenderEffect sources into graph passes and parameter blocks."""

from __future__ import annotations

import json
import copy
import hashlib
import inspect
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, TYPE_CHECKING
from weakref import WeakValueDictionary


from infernux.core.asset_ref import RenderEffectRef
from infernux.engine.path_utils import path_key, resolved_path
from infernux.engine.platform_player_bootstrap import read_project_json
from infernux.renderstack.render_effect import RenderEffect
from infernux.renderstack.render_effect_asset import (
    RenderEffectAsset,
    RenderEffectGroupAsset,
    dump_render_effect_document,
    parse_render_effect_document,
    read_render_effect_document,
)
from infernux.renderstack.route_policy import RoutePolicy

if TYPE_CHECKING:
    from infernux.renderstack._effect_parameter_context import EffectParameterContext


class RenderEffectCompileError(ValueError):
    """An effect source cannot satisfy its feature or graph contract."""


_ARTIFACT_SCHEMA = "infernux.render_effect_artifact"
_EFFECT_GROUP_EXPANSIONS: dict[str, tuple[RenderEffect, ...]] = {}
_EFFECT_GROUP_EXPANSION_GENERATION = 0
_LIVE_EFFECT_GROUP_DOCUMENTS: dict[str, RenderEffectGroupAsset] = {}
_LIVE_EFFECT_GROUP_VIEWS: WeakValueDictionary[int, RenderEffect] = WeakValueDictionary()
_COOKED_EFFECT_PATHS: ContextVar[Mapping[str, Path] | None] = ContextVar("cooked_effect_paths", default=None)


@contextmanager
def _using_cooked_effect_sources(paths):
    """Read only the frozen publication while constructing a startup graph."""
    token = _COOKED_EFFECT_PATHS.set(paths)
    try:
        yield
    finally:
        _COOKED_EFFECT_PATHS.reset(token)


def _clear_effect_group_expansions() -> None:
    global _EFFECT_GROUP_EXPANSION_GENERATION
    _EFFECT_GROUP_EXPANSIONS.clear()
    _EFFECT_GROUP_EXPANSION_GENERATION += 1


def _group_topology_document(document: RenderEffectGroupAsset) -> dict[str, Any]:
    value = document.to_dict()
    for entry in value["entries"]:
        entry["overrides"] = {}
    return value


def publish_live_effect_group_document(path: str, document) -> None:
    """Publish an edited group document before its asynchronous disk write.

    RenderStack compilation must consume the editor's authoritative memory
    document, not the older file that may still be waiting in the asset-save
    queue.  Invalidating the active stack swaps parameter projections on the
    next render without polling the source file every frame.
    """
    source_path = resolved_path(path)
    source = (
        document
        if isinstance(document, RenderEffectGroupAsset)
        else parse_render_effect_document(document)
    )
    if not isinstance(source, RenderEffectGroupAsset):
        raise TypeError("live render effect group publication requires a group document")
    source_key = path_key(source_path)
    previous = _LIVE_EFFECT_GROUP_DOCUMENTS.get(source_key)
    _LIVE_EFFECT_GROUP_DOCUMENTS[source_key] = source

    # Parameter-only changes keep the compiled bindings and update their
    # immutable group projections in place. Topology-affecting edits (order,
    # assets, enabled state) still rebuild the graph through the normal path.
    parameter_only = (
        previous is not None
        and _group_topology_document(previous) == _group_topology_document(source)
    )
    if parameter_only:
        overrides_by_entry = {
            entry.entry_id: entry.overrides for entry in source.entries
        }
        # Compiled bindings outlive the expansion cache used by candidate
        # validation. Publish to the live projections themselves, including
        # those retained by nested groups and multiple mounted stages.
        for effect in tuple(_LIVE_EFFECT_GROUP_VIEWS.values()):
            if effect.group_path_key == source_key:
                effect.group_resource.deserialize_document(source)
                effect.publish_group_overrides(
                    overrides_by_entry.get(effect.group_entry_id, {})
                )
        return

    _clear_effect_group_expansions()
    try:
        from infernux.renderstack.render_stack import RenderStack

        for stack in tuple(RenderStack._scene_instances.values()):
            stack.invalidate_graph()
    except (ImportError, RuntimeError):
        pass


def _validate_declared_effect_dependencies(source_asset: RenderEffectAsset) -> None:
    """Require declared identities before publishing or reusing an artifact."""
    from infernux.core.assets import AssetManager

    for reference in source_asset.dependencies:
        if not AssetManager._get_path_from_guid(reference.guid):
            raise RenderEffectCompileError(
                f"effect dependency GUID is unavailable: {reference.guid!r}"
            )


def _is_editor_effect_document(path: str) -> bool:
    from infernux.application import Application
    from infernux.engine.path_utils import is_path_within
    from infernux.engine.project_context import get_assets_root

    if not Application.is_editor() or not path.casefold().endswith((".effect", ".effectgroup")):
        return False
    assets_root = get_assets_root()
    return bool(assets_root and is_path_within(path, assets_root))


def _effect_source_can_sync(path: str, guid: str) -> bool:
    from infernux.core.assets import AssetManager
    from infernux.engine.interaction.documents import DocumentRegistry, DocumentState

    registry = DocumentRegistry.instance()
    return not AssetManager.has_pending_local_revision(path) and all(
        document.state is DocumentState.READY and not document.is_dirty
        and registry.active_save_ticket(document.document_id) is None
        for document in registry.documents_for_resource(path, guid=guid)
    )


def _sync_editor_effect_source(document, path, guid, source_text, source_stamp):
    from infernux.core.document_store import (
        DocumentWriteCancelled, DocumentWriteSuperseded, PathWriteBusy,
        capture_document_file_state, read_document_text_snapshot, write_document_text,
    )
    from infernux.engine.interaction.documents import DocumentRegistry

    feature = get_render_effect_feature(document.feature_type)
    merged = feature.with_parameter_defaults(document)
    if merged is document or not _effect_source_can_sync(path, guid):
        return document, source_text, source_stamp

    feature.instantiate(RenderEffect(merged))
    updated_text = dump_render_effect_document(merged)
    try:
        text, file_state = read_document_text_snapshot(path)
        if text != source_text:
            return document, source_text, source_stamp
        write_document_text(path, updated_text, expected_file_state=file_state)
        stat = os.stat(path)
    except (OSError, RuntimeError, DocumentWriteCancelled, DocumentWriteSuperseded, PathWriteBusy) as exc:
        from infernux.debug import Debug

        Debug.log_warning(f"Could not sync RenderEffect defaults in '{path}': {exc}")
        return document, source_text, source_stamp

    registry = DocumentRegistry.instance()
    for editor_document in registry.documents_for_resource(path, guid=guid):
        controller = editor_document.controller
        resource = getattr(controller, "resource", None)
        if not isinstance(resource, RenderEffect):
            continue
        resource._publish_compiled_source(merged, artifact_revision=resource.artifact_revision)
        if controller.reload_from_resource(document_id=editor_document.document_id, resource_path=path):
            registry.establish_loaded_baseline(
                editor_document.document_id, durable_file_state=capture_document_file_state(path),
            )
    return merged, updated_text, (stat.st_mtime_ns, stat.st_size)


@dataclass(frozen=True)
class RenderEffectArtifact:
    """Immutable, successfully compiled source revision published to runtime."""

    source_key: str
    source_hash: str
    structural_hash: str
    kind: str
    revision: int
    artifact_path: str
    features: tuple[Mapping[str, Any], ...]


class RenderEffectArtifactRegistry:
    """Publish current effect products; failed sources have no live artifact."""

    _artifacts: dict[str, RenderEffectArtifact] = {}
    _source_stamps: dict[str, tuple[int, int]] = {}
    _source_documents: dict[str, RenderEffectAsset] = {}
    _compiling: set[str] = set()
    _revision = 0
    _topology_generation = 0
    _invalidated_sources: set[str] = set()
    _failed_sources: dict[str, str] = {}
    _editor_effect_sources: dict[str, tuple[str, str, str | None]] = {}
    _pending_editor_refresh: set[str] = set()

    @classmethod
    def topology_generation(cls) -> int:
        return cls._topology_generation

    @classmethod
    def get(cls, path: str = "", guid: str = "") -> RenderEffectArtifact | None:
        return cls._artifacts.get(cls._source_key(path, guid))

    @classmethod
    def clear(cls) -> None:
        cls._artifacts.clear()
        cls._source_stamps.clear()
        cls._source_documents.clear()
        cls._compiling.clear()
        cls._revision = 0
        cls._topology_generation = 0
        cls._invalidated_sources.clear()
        cls._failed_sources.clear()
        cls._editor_effect_sources.clear()
        cls._pending_editor_refresh.clear()
        _LIVE_EFFECT_GROUP_DOCUMENTS.clear()
        _clear_effect_group_expansions()

    @classmethod
    def invalidate(cls, path: str, *, guid: str = "", error: str) -> None:
        for key in {cls._source_key(path, guid), cls._source_key(path, "")}:
            cls._artifacts.pop(key, None)
            cls._source_stamps.pop(key, None)
            cls._source_documents.pop(key, None)
            cls._failed_sources[key] = error
        _LIVE_EFFECT_GROUP_DOCUMENTS.pop(path_key(path), None)
        _clear_effect_group_expansions()
        cls._topology_generation += 1

    @classmethod
    def error(cls, path: str = "", guid: str = "") -> str:
        # Animated parameters reach this method every revision. Resolving a
        # file alias can touch the filesystem even for a packed Player asset.
        if not cls._failed_sources:
            return ""
        identity = str(guid or "").strip()
        if identity and (error := cls._failed_sources.get(identity)):
            return error
        return cls._failed_sources.get(path_key(path), "")

    @classmethod
    def invalidate_feature(cls, type_id: str) -> None:
        """Recompile mounted graphs and products owned by a replaced feature."""
        for key, artifact in cls._artifacts.items():
            if any(record["feature_type"] == type_id for record in artifact.features):
                cls._invalidated_sources.add(key)
        cls._pending_editor_refresh.update(
            key for key, (_, _, feature_type) in cls._editor_effect_sources.items()
            if feature_type == type_id or (feature_type is None and key in cls._failed_sources)
        )
        # This event is independent of parameter/document revisions. In
        # particular, a schema edit must reach bindings whose values did not
        # change, and cached group projections must be revalidated as well.
        cls._topology_generation += 1
        _clear_effect_group_expansions()

    @classmethod
    def refresh_editor_sources(cls) -> None:
        """Reimport known sources after the new script publication is visible."""
        if not cls._pending_editor_refresh:
            return
        from infernux.core.assets import AssetManager

        pending = cls._pending_editor_refresh
        effects = tuple(key for key in pending if cls._editor_effect_sources[key][2] is not None)
        # Nested group failures are recorded before the parents that use them.
        groups = tuple(
            key for key in cls._failed_sources
            if key in pending and cls._editor_effect_sources[key][2] is None
        )
        pending.intersection_update((*effects, *groups))
        for key in (*effects, *groups):
            path, guid, feature_type = cls._editor_effect_sources[key]
            if guid and path_key(AssetManager._get_path_from_guid(guid) or "") != path_key(path):
                cls._editor_effect_sources.pop(key)
            elif feature_type is None or feature_type in _FEATURES:
                if not _effect_source_can_sync(path, guid):
                    continue
                AssetManager._compile_render_effect_runtime(path, guid)
            cls._pending_editor_refresh.discard(key)

    @classmethod
    def compile_and_publish(cls, path: str, *, guid: str = "", replace_live_document: bool = True):
        """Compile one source and atomically publish it after artifact IO succeeds."""
        source_path = resolved_path(path)
        key = cls._source_key(source_path, guid)
        if key in cls._compiling:
            raise RenderEffectCompileError(
                f"render effect compile cycle detected at {source_path!r}"
            )
        cls._compiling.add(key)
        try:
            result = cls._compile_and_publish_unchecked(
                source_path,
                guid=guid,
                replace_live_document=replace_live_document,
            )
            cls._failed_sources.pop(key, None)
            cls._failed_sources.pop(cls._source_key(source_path, ""), None)
            return result
        except Exception as exc:
            cls.invalidate(source_path, guid=guid, error=str(exc))
            raise
        finally:
            cls._compiling.discard(key)

    @classmethod
    def _compile_and_publish_unchecked(
        cls,
        source_path: str,
        *,
        guid: str = "",
        replace_live_document: bool = True,
    ):
        key = cls._source_key(source_path, guid)
        existing = cls._artifacts.get(key)
        cache_current = key not in cls._invalidated_sources
        source_stamp: tuple[int, int] | None = None
        try:
            st = os.stat(source_path)
            source_stamp = (int(st.st_mtime_ns), int(st.st_size))
        except OSError as exc:
            raise RenderEffectCompileError(f"failed to read render effect source: {exc}") from exc

        cached_doc = cls._source_documents.get(key)
        if (
            existing is not None
            and cache_current
            and existing.kind == "effect"
            and cached_doc is not None
            and cls._source_stamps.get(key) == source_stamp
        ):
            _validate_declared_effect_dependencies(cached_doc)
            return existing, cached_doc

        try:
            source_text = Path(source_path).read_text(encoding="utf-8", newline="")
            document = parse_render_effect_document(source_text)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RenderEffectCompileError(f"failed to read render effect source: {exc}") from exc

        group_key = path_key(source_path)
        live_group_document = (
            _LIVE_EFFECT_GROUP_DOCUMENTS.get(group_key)
            if isinstance(document, RenderEffectGroupAsset) and not replace_live_document
            else None
        )
        live_sources = None
        if live_group_document is not None:
            cached_live_sources = _EFFECT_GROUP_EXPANSIONS.get(group_key)
            live_sources = (
                list(cached_live_sources)
                if cached_live_sources is not None
                else _expand_render_effect_group_document(
                    live_group_document,
                    source_path,
                    _group_guid=guid,
                    _trail=(group_key,),
                )
            )
            for source in live_sources:
                cls._compile_feature_record(source)
            if existing is not None and key not in cls._invalidated_sources:
                _EFFECT_GROUP_EXPANSIONS[group_key] = tuple(live_sources)
                return existing, live_group_document

        group_sources = None
        features = None
        editor_source = _is_editor_effect_document(source_path)
        if isinstance(document, RenderEffectAsset):
            _validate_declared_effect_dependencies(document)
            if editor_source:
                cls._editor_effect_sources[key] = (source_path, guid, document.feature_type)
                document, source_text, source_stamp = _sync_editor_effect_source(
                    document, source_path, guid, source_text, source_stamp,
                )
            features = (cls._compile_feature_record(
                RenderEffect(document, file_path=source_path, guid=guid)
            ),)
        else:
            if editor_source:
                cls._editor_effect_sources[key] = (source_path, guid, None)
            # A group's unchanged JSON does not establish that its referenced
            # effects are unchanged or still valid. Resolve and compile the
            # candidate leaves at import time, before accepting either cache.
            _clear_effect_group_expansions()
            group_sources = _expand_render_effect_group_document(
                document,
                source_path,
                _group_guid=guid,
                _trail=(group_key,),
            )
            features = tuple(
                cls._compile_feature_record(source) for source in group_sources
            )

        source_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
        key = cls._source_key(source_path, guid)
        existing = cls._artifacts.get(key)
        cache_current = key not in cls._invalidated_sources
        if (
            existing is not None
            and cache_current
            and existing.source_hash == source_hash
            and (features is None or existing.features == features)
        ):
            if isinstance(document, RenderEffectAsset) and source_stamp is not None:
                cls._source_stamps[key] = source_stamp
                cls._source_documents[key] = document
            if group_sources is not None:
                if live_group_document is None:
                    publish_live_effect_group_document(source_path, document)
                    _EFFECT_GROUP_EXPANSIONS[group_key] = tuple(group_sources)
                else:
                    _EFFECT_GROUP_EXPANSIONS[group_key] = tuple(live_sources)
                    return existing, live_group_document
            return existing, document

        artifact_path = cls._artifact_path(source_path, guid)
        if existing is None and artifact_path and cache_current:
            persisted = cls._load_persisted(
                artifact_path,
                key=key,
                source_hash=source_hash,
            )
            if persisted is not None and (features is None or persisted.features == features):
                cls._artifacts[key] = persisted
                cls._revision = max(cls._revision, persisted.revision)
                cls._topology_generation += 1
                if isinstance(document, RenderEffectAsset) and source_stamp is not None:
                    cls._source_stamps[key] = source_stamp
                    cls._source_documents[key] = document
                if group_sources is not None:
                    if live_group_document is None:
                        publish_live_effect_group_document(source_path, document)
                        _EFFECT_GROUP_EXPANSIONS[group_key] = tuple(group_sources)
                    else:
                        _EFFECT_GROUP_EXPANSIONS[group_key] = tuple(live_sources)
                        return persisted, live_group_document
                return persisted, document

        if features is None:
            features = cls._compile_document(document, source_path, guid)
        structural_hash = cls._structural_hash(document, features)
        next_revision = cls._revision + 1
        payload = {
            "$schema": _ARTIFACT_SCHEMA,
            "source_key": key,
            "source_hash": source_hash,
            "structural_hash": structural_hash,
            "kind": "effect" if isinstance(document, RenderEffectAsset) else "group",
            "revision": next_revision,
            "source": document.to_dict(),
            "features": list(features),
        }
        if artifact_path:
            from infernux.core.document_store import write_document_text

            os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
            write_document_text(
                artifact_path,
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            )

        artifact = RenderEffectArtifact(
            source_key=key,
            source_hash=source_hash,
            structural_hash=structural_hash,
            kind=payload["kind"],
            revision=next_revision,
            artifact_path=artifact_path,
            features=features,
        )
        cls._revision = next_revision
        cls._artifacts[key] = artifact
        cls._invalidated_sources.discard(key)
        if isinstance(document, RenderEffectAsset) and source_stamp is not None:
            cls._source_stamps[key] = source_stamp
            cls._source_documents[key] = document
        if existing is None or existing.structural_hash != structural_hash:
            cls._topology_generation += 1
        if group_sources is not None:
            if live_group_document is None:
                publish_live_effect_group_document(source_path, document)
                _EFFECT_GROUP_EXPANSIONS[group_key] = tuple(group_sources)
            else:
                _EFFECT_GROUP_EXPANSIONS[group_key] = tuple(live_sources)
                return artifact, live_group_document
        return artifact, document

    @staticmethod
    def _load_persisted(
        artifact_path: str,
        *,
        key: str,
        source_hash: str,
    ) -> RenderEffectArtifact | None:
        try:
            payload = read_project_json(artifact_path)
            if (
                type(payload) is not dict
                or set(payload) != {
                    "$schema", "source_key", "source_hash", "structural_hash",
                    "kind", "revision", "source", "features",
                }
                or payload.get("$schema") != _ARTIFACT_SCHEMA
                or payload.get("source_key") != key
                or payload.get("source_hash") != source_hash
                or payload.get("kind") not in {"effect", "group"}
                or type(payload.get("features")) is not list
                or not _is_current_feature_records(payload.get("features"))
            ):
                return None
            revision = payload.get("revision")
            structural_hash = payload.get("structural_hash")
            if type(revision) is not int or revision <= 0:
                return None
            if type(structural_hash) is not str or len(structural_hash) != 64:
                return None
            return RenderEffectArtifact(
                source_key=key,
                source_hash=source_hash,
                structural_hash=structural_hash,
                kind=payload["kind"],
                revision=revision,
                artifact_path=artifact_path,
                features=tuple(payload["features"]),
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    @classmethod
    def _compile_document(cls, document, source_path: str, guid: str):
        if isinstance(document, RenderEffectAsset):
            sources = [RenderEffect(document, file_path=source_path, guid=guid)]
        else:
            sources = _expand_render_effect_group_document(
                document,
                source_path,
                _group_guid=guid,
                _trail=(path_key(source_path),),
            )
        return tuple(cls._compile_feature_record(source) for source in sources)

    @staticmethod
    def _compile_feature_record(source: RenderEffect) -> Mapping[str, Any]:
        # Groups flatten into leaf effects here; their Shader/asset identities
        # obey the same publication contract as directly imported effects.
        _validate_declared_effect_dependencies(source.to_asset())
        feature = get_render_effect_feature(source.feature_type)
        instance = feature.instantiate(source)
        # Import has no pipeline/View/stage. Compile the portable declaration;
        # setup_passes is compiled only by the actual mount's ResourceBus.
        return {
            "feature_type": feature.type_id,
            "route_policy": feature.route_policy.value,
            "topology": [list(entry) for entry in feature.topology_signature(source)],
            "requires": sorted(instance.requires),
            "modifies": sorted(instance.modifies),
            "creates": sorted(instance.creates),
        }

    @staticmethod
    def _structural_hash(document, features) -> str:
        if isinstance(document, RenderEffectAsset):
            structural = {
                "kind": "effect",
                "feature_type": document.feature_type,
                "features": features,
            }
        else:
            structural = {
                "kind": "group",
                "source": _group_topology_document(document),
                "features": features,
            }
        encoded = json.dumps(structural, ensure_ascii=False, sort_keys=True, allow_nan=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _source_key(path: str, guid: str) -> str:
        return str(guid or "").strip() or path_key(path)

    @staticmethod
    def _artifact_path(source_path: str, guid: str) -> str:
        from infernux.engine.project_context import get_project_root

        project_root = get_project_root()
        if not project_root:
            return ""
        identity = str(guid or "").strip()
        if not identity:
            identity = hashlib.sha256(
                path_key(source_path).encode("utf-8")
            ).hexdigest()[:32]
        if not all(character.isalnum() or character in "-_" for character in identity):
            identity = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
        return os.path.join(
            project_root,
            "Library",
            "Artifacts",
            "RenderEffect",
            f"{identity}.inxeffect",
        )


def _is_current_feature_records(features) -> bool:
    if type(features) is not list:
        return False
    for feature in features:
        if type(feature) is not dict or set(feature) != {
            "feature_type",
            "route_policy",
            "topology",
            "requires",
            "modifies",
            "creates",
        }:
            return False
        if type(feature["route_policy"]) is not str:
            return False
        if type(feature["topology"]) is not list:
            return False
        for key in ("requires", "modifies", "creates"):
            if type(feature[key]) is not list or any(type(name) is not str for name in feature[key]):
                return False
    return True


@dataclass(frozen=True)
class RenderEffectFeature:
    type_id: str
    effect_class: type
    topology_parameters: frozenset[str] = frozenset()
    route_policy: RoutePolicy = RoutePolicy.ISOLATE_AND_COMPOSITE
    source_identity: tuple[str, str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Module namespaces can later be replaced or retired. Freeze the
        # declaration's provenance while its defining namespace is available.
        object.__setattr__(self, "source_identity", _effect_class_identity(self.effect_class))

    def parameter_fields(self):
        from infernux.components.fields import get_serialized_fields

        return get_serialized_fields(self.effect_class)

    def validate_parameters(self, parameters: Mapping[str, Any]) -> None:
        unknown = sorted(parameters.keys() - self.parameter_fields().keys())
        if unknown:
            raise RenderEffectCompileError(
                f"effect feature {self.type_id!r} has unknown parameters: {unknown}"
            )

    def with_parameter_defaults(self, source: RenderEffectAsset) -> RenderEffectAsset:
        missing = self.parameter_fields().keys() - source.parameters.keys()
        if not missing:
            return source
        defaults = self.effect_class().get_params_dict()
        return replace(source, parameters={
            **source.parameters,
            **{name: value for name, value in defaults.items() if name in missing},
        })

    def instantiate(self, source: RenderEffect):
        parameters = dict(source.to_asset().parameters)
        self.validate_parameters(parameters)
        instance = self.effect_class()
        instance.set_params_dict(parameters)
        return instance

    def topology_signature(self, source: RenderEffect) -> tuple:
        if not self.topology_parameters:
            return ()
        parameters = source.to_asset().parameters
        return tuple(
            (name, json.dumps(parameters.get(name), sort_keys=True, allow_nan=False))
            for name in sorted(self.topology_parameters)
        )


_FEATURES: dict[str, RenderEffectFeature] = {}
_BUILTINS_REGISTERED = False


@dataclass
class _EffectFeatureScope:
    source_key: str
    pending: dict[str, RenderEffectFeature]
    module_sources: dict[str, str]

    def owns(self, source_key: str) -> bool:
        return source_key == self.source_key or source_key in self.module_sources.values()


_FEATURE_REGISTRATION_SCOPE: ContextVar[_EffectFeatureScope | None] = ContextVar(
    "render_effect_feature_registration_scope", default=None
)


def _effect_class_identity(effect_class: type) -> tuple[str, str]:
    source_file = str(
        getattr(effect_class, "__infernux_effect_source_file__", "") or ""
    )
    if not source_file:
        scope = _FEATURE_REGISTRATION_SCOPE.get()
        if scope is not None:
            source_file = scope.module_sources.get(effect_class.__module__, "")
    if not source_file:
        try:
            source_file = inspect.getsourcefile(effect_class) or ""
        except (OSError, TypeError):
            source_file = ""
    source_identity = path_key(resolved_path(source_file)) if source_file else ""
    return source_identity, str(getattr(effect_class, "__qualname__", ""))


def _validate_feature_replacement(existing, feature) -> None:
    if existing is not None and existing != feature:
        if existing.source_identity != feature.source_identity:
            raise ValueError(f"render effect feature {feature.type_id!r} is already registered")


def _publish_effect_features(features, *, source_key: str = "", source_keys=()) -> None:
    features = tuple(features)
    # Validate the complete set before publishing any of it.
    for feature in features:
        _validate_feature_replacement(_FEATURES.get(feature.type_id), feature)
    changed = [feature.type_id for feature in features if _FEATURES.get(feature.type_id) != feature]
    declared = {feature.type_id for feature in features}
    owners = set(source_keys)
    if source_key:
        owners.add(source_key)
    retired = [type_id for type_id, feature in _FEATURES.items()
               if feature.source_identity[0] in owners and type_id not in declared]
    _FEATURES.update((feature.type_id, feature) for feature in features)
    for type_id in retired:
        del _FEATURES[type_id]
    for type_id in (*changed, *retired):
        RenderEffectArtifactRegistry.invalidate_feature(type_id)


def _snapshot_effect_features(type_ids, source_keys) -> dict[str, RenderEffectFeature | None]:
    before = {type_id: feature for type_id, feature in _FEATURES.items()
              if feature.source_identity[0] in source_keys}
    for type_id in type_ids:
        before.setdefault(type_id, _FEATURES.get(type_id))
    return before


def _restore_effect_features(before: Mapping[str, RenderEffectFeature | None]) -> None:
    for type_id, feature in before.items():
        current = _FEATURES.get(type_id)
        if current is feature:
            continue
        if feature is None:
            _FEATURES.pop(type_id, None)
        else:
            _FEATURES[type_id] = feature
        # Invalidation generations remain monotonic. An owner-side rollback
        # must retire artifacts/graphs built against the rejected publication.
        RenderEffectArtifactRegistry.invalidate_feature(type_id)


def _registered_effect_source_paths() -> set[str]:
    return {feature.source_identity[0] for feature in _FEATURES.values() if feature.source_identity[0]}


def _retire_source_effect_features(source_path: str) -> None:
    _publish_effect_features((), source_key=path_key(resolved_path(source_path)))


@contextmanager
def _stage_source_effect_features(source_path: str):
    """Publish a discovered source's declarations only after it executes."""
    _register_builtin_features()
    pending = {}
    source_key = path_key(resolved_path(source_path))
    token = _FEATURE_REGISTRATION_SCOPE.set(_EffectFeatureScope(source_key, pending, {}))
    try:
        yield
        _publish_effect_features(pending.values(), source_key=source_key)
    finally:
        _FEATURE_REGISTRATION_SCOPE.reset(token)


@contextmanager
def _capture_source_effect_features(source_path: str, pending, module_sources):
    """Capture declarations in a private importer, without publishing them."""
    _register_builtin_features()
    scope = _EffectFeatureScope(path_key(resolved_path(source_path)), pending, module_sources)
    token = _FEATURE_REGISTRATION_SCOPE.set(scope)
    try:
        yield
    finally:
        _FEATURE_REGISTRATION_SCOPE.reset(token)


def register_render_effect_feature(
    type_id: str,
    effect_class: type,
    *,
    topology_parameters=(),
    route_policy=None,
) -> RenderEffectFeature:
    """Register one AOT feature implementation for `.effect` sources."""
    normalized = str(type_id or "").strip()
    if not normalized:
        raise ValueError("render effect feature type id cannot be empty")
    feature = RenderEffectFeature(
        type_id=normalized,
        effect_class=effect_class,
        topology_parameters=frozenset(str(name) for name in topology_parameters),
        route_policy=RoutePolicy(route_policy or RoutePolicy.ISOLATE_AND_COMPOSITE),
    )
    scope = _FEATURE_REGISTRATION_SCOPE.get()
    if scope is not None and scope.owns(feature.source_identity[0]):
        pending = scope.pending
        _validate_feature_replacement(pending.get(normalized, _FEATURES.get(normalized)), feature)
        pending[normalized] = feature
    else:
        # A successfully imported dependency owns its own declarations. Do
        # not defer its registrations into the importing source's transaction.
        _publish_effect_features((feature,))
    return feature


def render_effect_feature(
    type_id: str,
    *,
    topology_parameters=(),
    route_policy=None,
):
    """Declare a project ``.effect`` implementation without eager module code."""

    frame = inspect.currentframe()
    caller = frame.f_back if frame is not None else None
    declaration_source = str(
        caller.f_globals.get("__file__", "") if caller is not None else ""
    )
    del caller
    del frame

    def decorate(effect_class: type) -> type:
        if declaration_source:
            setattr(
                effect_class,
                "__infernux_effect_source_file__",
                declaration_source,
            )
        register_render_effect_feature(
            type_id,
            effect_class,
            topology_parameters=topology_parameters,
            route_policy=route_policy,
        )
        return effect_class

    return decorate


def _builtin_render_effect_feature(type_id: str) -> RenderEffectFeature | None:
    _register_builtin_features()
    feature = _FEATURES.get(type_id)
    if feature is not None and feature.effect_class.__module__.startswith("infernux.renderstack."):
        return feature
    return None


def get_render_effect_feature(type_id: str) -> RenderEffectFeature:
    if _COOKED_EFFECT_PATHS.get() is not None:
        feature = _builtin_render_effect_feature(type_id)
        if feature is None:
            raise RenderEffectCompileError(f"effect feature {type_id!r} is prepared at runtime")
        return feature
    _register_builtin_features()
    scope = _FEATURE_REGISTRATION_SCOPE.get()
    if scope is not None and str(type_id) in scope.pending:
        return scope.pending[str(type_id)]
    if scope is None:
        # Discovery is event-cached. Reconcile edits/removals once after
        # invalidation before accepting an already registered project type.
        from infernux.renderstack.discovery import discover_effect_features

        discover_effect_features()
    feature = _FEATURES.get(str(type_id))
    if feature is None and scope is None:
        from infernux.renderstack.discovery import discover_effect_features

        discover_effect_features()
        feature = _FEATURES.get(str(type_id))
    if feature is None:
        raise RenderEffectCompileError(f"unknown render effect feature: {type_id!r}")
    return feature


def _register_builtin_features() -> None:
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    from infernux.renderstack.bloom_effect import BloomEffect
    from infernux.renderstack.channel_mixer_effect import ChannelMixerEffect
    from infernux.renderstack.chromatic_aberration_effect import ChromaticAberrationEffect
    from infernux.renderstack.color_adjustments_effect import ColorAdjustmentsEffect
    from infernux.renderstack.film_grain_effect import FilmGrainEffect
    from infernux.renderstack.motion_blur_effect import MotionBlurEffect
    from infernux.renderstack.temporal_aa_effect import TemporalAAEffect
    from infernux.renderstack.pixelation_effect import PixelationEffect
    from infernux.renderstack.sharpen_effect import SharpenEffect
    from infernux.renderstack.tonemapping_effect import ToneMappingEffect
    from infernux.renderstack.vignette_effect import VignetteEffect
    from infernux.renderstack.white_balance_effect import WhiteBalanceEffect

    register_render_effect_feature(
        "infernux.post.bloom",
        BloomEffect,
        topology_parameters={"max_iterations"},
        route_policy=RoutePolicy.ADDITIVE_EXTRACT,
    )
    register_render_effect_feature(
        "infernux.post.tonemapping",
        ToneMappingEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.post.color_adjustments",
        ColorAdjustmentsEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.post.channel_mixer",
        ChannelMixerEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.post.chromatic_aberration",
        ChromaticAberrationEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.post.film_grain",
        FilmGrainEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.post.motion_blur",
        MotionBlurEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.post.temporal_aa",
        TemporalAAEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.post.sharpen",
        SharpenEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.post.vignette",
        VignetteEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.post.white_balance",
        WhiteBalanceEffect,
        route_policy=RoutePolicy.MASK_AND_MODIFY,
    )
    register_render_effect_feature(
        "infernux.route.pixelation",
        PixelationEffect,
        route_policy=RoutePolicy.ISOLATE_AND_COMPOSITE,
    )
    _BUILTINS_REGISTERED = True


def resolve_effect_stage_route_policy(stage_ids, slot_lookup):
    """Resolve enabled assets mounted on stages into one route policy."""
    from infernux.renderstack.route_policy import merge_route_policies

    policies = []
    for stage_id in stage_ids:
        for slot in slot_lookup(stage_id):
            if not slot.enabled or not slot.effect_ref:
                continue
            try:
                sources = expand_render_effect_reference(slot.effect_ref)
                policies.extend(
                    get_render_effect_feature(source.feature_type).route_policy
                    for source in sources
                )
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                # The normal EffectStage compiler records the actionable asset
                # error. A failed source must not force a costly route target.
                continue
    try:
        return merge_route_policies(policies)
    except ValueError as exc:
        joined = ", ".join(str(stage_id) for stage_id in stage_ids)
        raise RenderEffectCompileError(
            f"incompatible route effect policies for stages [{joined}]: {exc}"
        ) from exc


def resolve_enabled_effect_requirements(slots) -> frozenset[str]:
    """Collect semantic buffers requested by enabled Effect assets."""
    requirements = {"color", "depth"}
    for slot in slots or ():
        if not slot.enabled or not slot.effect_ref:
            continue
        try:
            for source in expand_render_effect_reference(slot.effect_ref):
                feature = get_render_effect_feature(source.feature_type)
                requirements.update(getattr(feature.effect_class, "requires", ()))
                requirements.update(getattr(feature.effect_class, "modifies", ()))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return frozenset(
        str(value).strip().lower()
        for value in requirements
        if str(value).strip()
    )


@dataclass(frozen=True)
class _ParameterBlockSpec:
    block_id: str
    pass_index: int


def _pass_parameter_values(mappings):
    return tuple(tuple(params.items()) for params in mappings)


def _pass_parameter_layout(pass_values):
    return tuple(tuple(name for name, _ in values) for values in pass_values)


@dataclass
class CompiledEffectBinding:
    """A compiled effect instance whose values can update independently."""

    binding_id: str
    source: RenderEffect
    feature: RenderEffectFeature
    blocks: tuple[_ParameterBlockSpec, ...]
    topology_signature: tuple
    parameter_context: EffectParameterContext | None
    graph_structure: tuple
    parameter_layout: tuple[tuple[str, ...], ...]
    _recorded_revision: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _recorded_updates: tuple = field(default=(), init=False, repr=False)

    def collect_updates(self):
        """Give each captured view the complete parameter blocks from this source revision."""
        revision = (self.source.revision, RenderEffectArtifactRegistry.topology_generation())
        if revision != self._recorded_revision:
            rebuild, updates = self._record_updates()
            if rebuild:
                return True, []
            self._recorded_updates = tuple(updates)
            self._recorded_revision = revision
        return False, self._recorded_updates

    def _record_updates(self):
        if RenderEffectArtifactRegistry.error(self.source.file_path, self.source.guid):
            return True, []
        if self.source.feature_type != self.feature.type_id:
            return True, []
        if self.feature.topology_signature(self.source) != self.topology_signature:
            return True, []
        if self.parameter_context is None:
            mappings = self.feature.instantiate(self.source).get_pass_parameters()
            if mappings is None:
                return True, []
            pass_values = _pass_parameter_values(mappings)
        else:
            recording = self.parameter_context.record(self.source, self.feature, self.binding_id)
            if recording is None:
                return True, []
            passes, structure = recording
            if structure != self.graph_structure:
                return True, []
            pass_values = tuple(tuple(render_pass._parameters.items()) for render_pass in passes)
        if _pass_parameter_layout(pass_values) != self.parameter_layout:
            return True, []
        updates = []
        from infernux.lib import GraphParameterBlockUpdate

        for spec in self.blocks:
            update = GraphParameterBlockUpdate()
            update.id = spec.block_id
            update.revision = self.source.revision + 1
            update.values = pass_values[spec.pass_index]
            updates.append(update)
        return False, updates


def compile_effect_slots(stage, slots, graph, bus):
    """Expand and compile one ordered pipeline EffectStage slot list."""
    bindings: list[CompiledEffectBinding] = []
    errors: list[str] = []
    for slot in slots:
        if not slot.enabled or not slot.effect_ref:
            continue
        try:
            sources = expand_render_effect_reference(slot.effect_ref)
            for source_index, source in enumerate(sources):
                binding = _compile_effect(
                    source,
                    graph,
                    bus,
                    binding_id=f"{stage.stable_id}/{slot.slot_id}/{source_index}",
                )
                if binding.blocks or binding.feature.topology_parameters:
                    bindings.append(binding)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{stage.stable_id}/{slot.slot_id}: {exc}")
    return bindings, errors


def _compile_effect(
    source,
    graph,
    bus,
    *,
    binding_id: str,
) -> CompiledEffectBinding:
    if _COOKED_EFFECT_PATHS.get() is None:
        _validate_declared_effect_dependencies(source.to_asset())
    feature = get_render_effect_feature(source.feature_type)
    instance = feature.instantiate(source)
    bus_snapshot = bus.snapshot()
    from infernux.renderstack._effect_parameter_context import EffectParameterContext, EffectGraphCheckpoint, graph_structure

    scope = graph._scoped_name(f"effects/{binding_id}")
    checkpoint = EffectGraphCheckpoint(graph, scope)

    get_parameters = getattr(instance, "get_pass_parameters", None)
    mappings = get_parameters() if get_parameters is not None else None
    parameter_context = None
    try:
        with graph.name_scope(f"effects/{binding_id}"):
            instance.setup_passes(graph, bus)
        generated = checkpoint.passes(graph)
        pass_values = tuple(tuple(render_pass._parameters.items()) for render_pass in generated)
        if mappings is not None and _pass_parameter_values(mappings) != pass_values:
            raise RenderEffectCompileError(f"{feature.type_id!r} pass parameters do not match setup_passes")
    except Exception:
        checkpoint.discard_mount(graph)
        bus._resources = bus_snapshot
        raise
    if mappings is None:
        parameter_context = EffectParameterContext(graph, bus_snapshot, checkpoint)
    structure = graph_structure(graph) if parameter_context is not None else ()
    blocks = []
    for pass_index, values in enumerate(pass_values):
        if not values:
            continue
        block_id = f"effect/{binding_id}/{pass_index}"
        generated[pass_index].bind_parameter_block(block_id, dict(values))
        blocks.append(_ParameterBlockSpec(block_id, pass_index))
    return CompiledEffectBinding(
        binding_id=binding_id,
        source=source,
        feature=feature,
        blocks=tuple(blocks),
        topology_signature=feature.topology_signature(source),
        parameter_context=parameter_context,
        graph_structure=structure,
        parameter_layout=_pass_parameter_layout(pass_values),
    )


def expand_render_effect_reference(
    reference: RenderEffectRef,
    *,
    _parent: str = "",
    _trail: tuple[str, ...] = (),
) -> list[RenderEffect]:
    """Resolve one effect or recursively flatten an ordered effect group."""
    cooked_paths = _COOKED_EFFECT_PATHS.get()
    if cooked_paths is not None:
        path = cooked_paths.get(reference.guid)
        if path is None:
            raise RenderEffectCompileError(f"effect reference GUID cannot be resolved: {reference.guid!r}")
        source_path = str(path)
        if source_path in _trail:
            raise RenderEffectCompileError(f"render effect group cycle detected at {source_path!r}")
        document = read_render_effect_document(source_path)
        if isinstance(document, RenderEffectAsset):
            return [RenderEffect(document, file_path=source_path, guid=reference.guid)]
        return _expand_render_effect_group_document(
            document, source_path, _group_guid=reference.guid, _trail=(*_trail, source_path),
        )

    from infernux.core.assets import AssetManager

    error = (AssetManager._current_asset_error(reference.guid)
             or RenderEffectArtifactRegistry.error(guid=reference.guid))
    if error:
        raise RenderEffectCompileError(error)
    cached = reference.resolve()
    if isinstance(cached, RenderEffect):
        return [cached]

    local_group = getattr(reference, "_group_expansion_cache", None)
    local_identity = reference.guid
    if (
        isinstance(local_group, tuple)
        and len(local_group) == 3
        and local_group[0] == _EFFECT_GROUP_EXPANSION_GENERATION
        and local_group[1] == local_identity
    ):
        return list(local_group[2])

    path = _resolve_reference_path(reference, _parent)
    if not path:
        raise RenderEffectCompileError(
            f"effect reference GUID cannot be resolved: {reference.guid!r}"
        )
    cycle_key = path_key(path)
    if cycle_key in _trail:
        raise RenderEffectCompileError(f"render effect group cycle detected at {path!r}")
    group_sources = _EFFECT_GROUP_EXPANSIONS.get(cycle_key)
    if group_sources is not None:
        reference._group_expansion_cache = (
            _EFFECT_GROUP_EXPANSION_GENERATION,
            local_identity,
            group_sources,
        )
        return list(group_sources)

    if path.lower().endswith(".effect"):
        cached = reference.resolve()
        if isinstance(cached, RenderEffect):
            return [cached]

    document = _LIVE_EFFECT_GROUP_DOCUMENTS.get(cycle_key)
    if document is None:
        document = read_render_effect_document(path)
    if isinstance(document, RenderEffectAsset):
        cached = reference.resolve()
        if isinstance(cached, RenderEffect):
            return [cached]
        return [RenderEffect(document, file_path=path, guid=reference.guid)]
    if not isinstance(document, RenderEffectGroupAsset):
        raise RenderEffectCompileError(f"unsupported effect document: {path!r}")

    flattened = _expand_render_effect_group_document(
        document,
        path,
        _group_guid=reference.guid,
        _trail=(*_trail, cycle_key),
    )
    _LIVE_EFFECT_GROUP_DOCUMENTS[cycle_key] = document
    _EFFECT_GROUP_EXPANSIONS[cycle_key] = tuple(flattened)
    reference._group_expansion_cache = (
        _EFFECT_GROUP_EXPANSION_GENERATION,
        local_identity,
        _EFFECT_GROUP_EXPANSIONS[cycle_key],
    )
    return list(flattened)


def _expand_render_effect_group_document(
    document: RenderEffectGroupAsset,
    path: str,
    *,
    _group_guid: str = "",
    _trail: tuple[str, ...] = (),
) -> list[RenderEffect]:
    """Flatten a parsed group into live effect objects for memory publication."""
    from infernux.renderstack.render_effect import EditableRenderEffectGroup

    flattened: list[RenderEffect] = []
    group_resource = EditableRenderEffectGroup(
        document,
        file_path=path,
        guid=_group_guid,
    )
    for entry in document.entries:
        if not entry.enabled:
            continue
        child = RenderEffectRef(guid=entry.asset.guid)
        children = expand_render_effect_reference(
            child,
            _parent=os.path.dirname(path),
            _trail=_trail,
        )
        children = _apply_group_overrides(
            children,
            entry.overrides,
            entry.entry_id,
            group_resource=group_resource,
        )
        flattened.extend(children)
    return flattened


def _apply_group_overrides(
    sources,
    overrides: Mapping,
    entry_id: str,
    *,
    group_resource=None,
):
    source_fields = [
        (source, _group_source_fields(source))
        for source in sources
    ]
    for name in overrides:
        if not any(name in fields for _, fields in source_fields):
            raise RenderEffectCompileError(
                f"effect group entry {entry_id!r} overrides unknown parameter {name!r}"
            )
    return [
        _OverriddenRenderEffect(
            source,
            {name: value for name, value in overrides.items() if name in fields},
            fields=fields,
            group_resource=group_resource,
            entry_id=entry_id,
        )
        for source, fields in source_fields
    ]


def _group_source_fields(source: RenderEffect):
    if _COOKED_EFFECT_PATHS.get() is not None:
        return source.to_asset().parameters.keys()
    return get_render_effect_feature(source.feature_type).parameter_fields().keys()


class _OverriddenRenderEffect(RenderEffect):
    """Live view that overlays group-local values on a shared source asset."""

    def __init__(
        self,
        source: RenderEffect,
        overrides: Mapping[str, Any],
        *,
        fields,
        group_resource=None,
        entry_id: str = "",
    ) -> None:
        self._source = source
        self._group_parameter_names = frozenset(fields)
        self._overrides = dict(overrides)
        self._group_resource = group_resource
        self._group_entry_id = str(entry_id or "")
        self._group_document_controller = None
        self._group_revision = 0
        source_asset = source.to_asset()
        parameters = dict(source_asset.parameters)
        parameters.update(self._overrides)
        super().__init__(
            RenderEffectAsset(
                feature_type=source_asset.feature_type,
                parameters=parameters,
                dependencies=source_asset.dependencies,
            )
        )
        # RenderEffect equality follows asset identity. Group projections can
        # share that GUID while owning different entries and must stay distinct.
        if _COOKED_EFFECT_PATHS.get() is None:
            _LIVE_EFFECT_GROUP_VIEWS[id(self)] = self

    @property
    def feature_type(self) -> str:
        return self._source.feature_type

    @property
    def revision(self) -> int:
        return int(self._source.revision) + int(self._group_revision)

    @property
    def artifact_revision(self) -> int:
        return self._source.artifact_revision

    @property
    def file_path(self) -> str:
        return self._source.file_path

    @property
    def guid(self) -> str:
        return self._source.guid

    @property
    def group_resource(self):
        return self._group_resource

    @property
    def group_entry_id(self) -> str:
        return self._group_entry_id

    @property
    def group_path_key(self) -> str:
        return path_key(str(getattr(self._group_resource, "file_path", "") or ""))

    def has_parameter(self, name: str) -> bool:
        return str(name) in self._group_parameter_names

    def get_param(self, name: str, default: Any = None) -> Any:
        key = str(name)
        if key in self._overrides:
            return copy.deepcopy(self._overrides[key])
        return self._source.get_param(key, default)

    def publish_group_overrides(self, overrides: Mapping[str, Any]) -> None:
        applicable = {
            str(name): self._finite_json_clone(value)
            for name, value in overrides.items()
            if self.has_parameter(name)
        }
        source_asset = self._source.to_asset()
        parameters = dict(source_asset.parameters)
        parameters.update(applicable)
        if parameters == self._parameters and applicable == self._overrides:
            return
        self._overrides = applicable
        self._parameters = parameters
        self._group_revision += 1
        self._inspector_parameter_cache = None

    def bind_group_document_controller(self, controller) -> None:
        self._group_document_controller = controller

    def apply_group_parameter_edit(
        self,
        name: str,
        value: Any,
        *,
        view_id: str = "inspector",
        description: str = "",
        origin=None,
    ) -> bool:
        """Persist one effective value as an override on the owning entry."""
        controller = self._group_document_controller
        if controller is None or not self._group_entry_id:
            return False
        document = controller.capture_document()
        for index, entry in enumerate(document.get("entries", ())):
            if str(entry.get("entry_id", "")) != self._group_entry_id:
                continue
            updated_entry = dict(entry)
            updated_overrides = dict(updated_entry.get("overrides", {}))
            updated_overrides[str(name)] = self._finite_json_clone(value)
            updated_entry["overrides"] = updated_overrides
            document["entries"][index] = updated_entry
            return bool(
                controller.apply_document(
                    document,
                    view_id=view_id,
                    edit_key=f"entries.{self._group_entry_id}.overrides.{name}",
                    description=description or f"Set RenderEffect {name}",
                    origin=origin,
                )
            )
        return False

    def to_asset(self) -> RenderEffectAsset:
        source = self._source.to_asset()
        parameters = dict(source.parameters)
        parameters.update(self._overrides)
        return RenderEffectAsset(
            feature_type=source.feature_type,
            parameters=parameters,
            dependencies=source.dependencies,
        )


def _resolve_reference_path(reference: RenderEffectRef, parent: str) -> str:
    del parent
    if not reference.guid:
        return ""
    from infernux.core.assets import AssetManager

    path = AssetManager._get_path_from_guid(reference.guid) or ""
    return resolved_path(path) if path else ""
