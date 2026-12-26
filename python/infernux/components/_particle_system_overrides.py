"""ParticleSystem exposed-parameter and emitter instance overrides.

Mixed into :class:`infernux.components.particle_system.ParticleSystem`; methods use its state."""

from __future__ import annotations

import copy
import json
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from infernux.debug import Debug
from infernux.graph import (
    AssetReference,
    ValueType,
)
from infernux.graph.ramp import AnimationCurve, Gradient
from infernux.particle import (
    pack_gpu_particle_parameter_updates,
)
from .fields import get_raw_field_value
from ._particle_system_support import (  # noqa: F401
    _RUNTIME_BATCH_IDS,
    _RUNTIME_BATCH_ID_LOCK,
    _particle_numpy,
    _is_skinned_mesh_source_document,
    _normalize_mesh_source_value,
    _resolve_skinned_mesh_source,
    _allocate_runtime_batch_id,
    ParticleBoundsMode,
    ParticleOffscreenPolicy,
    _decode_gpu_state_value,
)


class _ParticleOverrideMixin:
    """Decode, store, reconcile and upload instance overrides."""

    def _decode_parameter_overrides(self) -> dict[str, object]:
        raw = get_raw_field_value(self, "_parameter_overrides_json")
        try:
            value = json.loads(raw or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            Debug.log_warning("[ParticleSystem] Invalid serialized parameter overrides were discarded")
            return {}
        if type(value) is not dict or any(type(key) is not str for key in value):
            Debug.log_warning("[ParticleSystem] Invalid serialized parameter overrides were discarded")
            return {}
        return value

    def _decode_emitter_overrides(self) -> dict[str, dict[str, bool]]:
        raw = get_raw_field_value(self, "_emitter_overrides_json")
        try:
            value = json.loads(raw or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            Debug.log_warning(
                "[ParticleSystem] Invalid serialized emitter overrides were discarded"
            )
            return {}
        if type(value) is not dict:
            return {}
        result = {}
        for stable_id, options in value.items():
            if (
                type(stable_id) is str
                and type(options) is dict
                and type(options.get("enabled")) is bool
                and type(options.get("play_on_start")) is bool
            ):
                result[stable_id] = {
                    "enabled": options["enabled"],
                    "play_on_start": options["play_on_start"],
                }
        return result

    def _store_parameter_overrides(self) -> None:
        if self._has_unpublished_candidate():
            return
        encoded = json.dumps(
            self._parameter_overrides,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        if get_raw_field_value(self, "_parameter_overrides_json") != encoded:
            self._parameter_overrides_json = encoded
        self._serialized_parameter_overrides_cache = encoded or "{}"
        self._instance_overrides_dirty = False

    def _store_emitter_overrides(self) -> None:
        if self._has_unpublished_candidate():
            return
        encoded = json.dumps(
            self._emitter_overrides,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        if get_raw_field_value(self, "_emitter_overrides_json") != encoded:
            self._emitter_overrides_json = encoded
        self._serialized_emitter_overrides_cache = encoded or "{}"
        self._published_emitter_overrides = {
            stable_id: dict(options) for stable_id, options in self._emitter_overrides.items()
        }
        self._instance_overrides_dirty = False

    def _sync_serialized_instance_overrides(self) -> None:
        if not self.__dict__.get("_instance_overrides_dirty", True):
            return
        if not hasattr(self, "_parameter_overrides"):
            self._ensure_runtime_state()
            return
        parameter_raw = str(
            get_raw_field_value(self, "_parameter_overrides_json") or "{}"
        )
        if parameter_raw != self._serialized_parameter_overrides_cache:
            previous = self._parameter_overrides
            previous_serialized = self._serialized_parameter_overrides_cache
            self._serialized_parameter_overrides_cache = parameter_raw
            self._parameter_overrides = self._decode_parameter_overrides()
            if self._has_runtime():
                metadata = self._particle_metadata
                resource_ids = {
                    parameter.stable_id
                    for parameter in getattr(metadata, "parameters", ())
                    if parameter.exposed
                    and parameter.value_type.value_type
                    in {ValueType.TEXTURE2D, ValueType.MESH}
                }
                resource_changed = any(
                    previous.get(stable_id) != self._parameter_overrides.get(stable_id)
                    for stable_id in resource_ids
                )
                if resource_changed:
                    self._load_saved_artifact(force=True)
                else:
                    missing = object()
                    changed_ids = tuple(
                        parameter.stable_id
                        for parameter in getattr(metadata, "parameters", ())
                        if parameter.stable_id not in resource_ids
                        and previous.get(parameter.stable_id, missing)
                        != self._parameter_overrides.get(parameter.stable_id, missing)
                    )
                    try:
                        self._upload_parameter_overrides(changed_ids)
                    except Exception:
                        self._parameter_overrides = previous
                        self._serialized_parameter_overrides_cache = previous_serialized
                        raise
                    if changed_ids:
                        self._refresh_parameter_material_bindings(changed_ids)
        emitter_raw = str(
            get_raw_field_value(self, "_emitter_overrides_json") or "{}"
        )
        if emitter_raw != self._serialized_emitter_overrides_cache:
            self._serialized_emitter_overrides_cache = emitter_raw
            self._emitter_overrides = self._decode_emitter_overrides()
            if not self._has_unpublished_candidate():
                self._published_emitter_overrides = copy.deepcopy(self._emitter_overrides)
            for emitter_index in getattr(self, "_gpu_emitter_indices", ()):
                self._apply_emitter_instance_options(emitter_index)
        self._instance_overrides_dirty = False

    def _emitter_instance_options(self, stable_id: str, *, overrides=None) -> dict[str, bool]:
        values = getattr(self, "_emitter_overrides", {}) if overrides is None else overrides
        options = values.get(str(stable_id), {})
        return {
            "enabled": bool(options.get("enabled", True)),
            "play_on_start": bool(options.get("play_on_start", True)),
        }

    def _apply_emitter_instance_options(self, emitter_index: int) -> None:
        # Enabled is consumed with playback state when the next frame request
        # is built. No second user-facing Active state exists.
        return

    def _reconciled_parameter_overrides(self, parameters) -> dict:
        # This is called only for a decoded artifact. An empty schema is known
        # to have no parameters; it is distinct from not having loaded a graph.
        by_id = {
            parameter.stable_id: parameter
            for parameter in parameters
            if parameter.exposed
        }
        reconciled = {}
        # Resource setters prepare a new binding before serializing their
        # proposed value. A directly restored document instead invalidates the
        # decoded cache; read that document without changing published state.
        overrides = self._parameter_overrides
        if str(get_raw_field_value(self, "_parameter_overrides_json") or "{}") != self._serialized_parameter_overrides_cache:
            overrides = self._decode_parameter_overrides()
        for stable_id, value in overrides.items():
            parameter = by_id.get(stable_id)
            if parameter is None:
                continue
            try:
                reconciled[stable_id] = self._normalize_parameter_value(
                    parameter, value
                )
            except (TypeError, ValueError):
                continue
        return reconciled

    def _reconciled_emitter_overrides(self, emitters) -> dict:
        valid_ids = {str(emitter.stable_id) for emitter in emitters}
        overrides = self._emitter_overrides
        if str(get_raw_field_value(self, "_emitter_overrides_json") or "{}") != self._serialized_emitter_overrides_cache:
            overrides = self._decode_emitter_overrides()
        reconciled = {
            stable_id: options
            for stable_id, options in overrides.items()
            if stable_id in valid_ids
        }
        return reconciled

    def _find_exposed_parameter(self, name: str, *, compile_if_needed: bool):
        if type(name) is not str or not name:
            return None
        metadata = self._authoring_metadata()
        if metadata is None and compile_if_needed:
            self._ensure_runtime_state()
            self._load_saved_artifact(force=True)
            metadata = self._authoring_metadata()
        by_id, by_name = self._exposed_parameter_index(metadata)
        parameter = by_id.get(name)
        return parameter if parameter is not None else by_name.get(name)

    def _exposed_parameter_index(self, metadata):
        # Metadata is an immutable publication. Index it once so per-frame
        # setters do not scan the parameter list twice for every call.
        cached = self.__dict__.get("_exposed_parameter_lookup")
        if cached is not None and cached[0] is metadata:
            return cached[1], cached[2]
        by_id = {}
        by_name = {}
        for parameter in getattr(metadata, "parameters", ()):
            if parameter.exposed:
                # Stable IDs take precedence over names, and the first
                # declaration wins within each key space.
                by_id.setdefault(parameter.stable_id, parameter)
                by_name.setdefault(parameter.name, parameter)
        self.__dict__["_exposed_parameter_lookup"] = (metadata, by_id, by_name)
        return by_id, by_name

    def _require_exposed_parameter(self, name: str):
        parameter = self._find_exposed_parameter(name, compile_if_needed=True)
        if parameter is None:
            raise KeyError(f"ParticleGraph has no exposed parameter {name!r}")
        return parameter

    @staticmethod
    def _normalize_parameter_value(parameter, value):
        kind = parameter.value_type.value_type
        if kind is ValueType.CURVE:
            try:
                curve = (
                    value
                    if isinstance(value, AnimationCurve)
                    else AnimationCurve.from_dict(value)
                )
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"particle parameter {parameter.name!r} requires a Curve"
                ) from exc
            return curve.to_dict()
        if kind is ValueType.GRADIENT:
            try:
                gradient = (
                    value
                    if isinstance(value, Gradient)
                    else Gradient.from_dict(value)
                )
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"particle parameter {parameter.name!r} requires a Gradient"
                ) from exc
            return gradient.to_dict()
        if kind is ValueType.MESH:
            return _normalize_mesh_source_value(value, parameter.name)
        if kind is ValueType.TEXTURE2D:
            if isinstance(value, AssetReference):
                reference = value
            elif type(value) is dict:
                reference = AssetReference.from_dict(value)
            else:
                raise TypeError(
                    f"particle parameter {parameter.name!r} requires an asset reference"
                )
            return reference.to_dict()
        if kind is ValueType.BOOL:
            if type(value) is not bool:
                raise TypeError(f"particle parameter {parameter.name!r} requires a bool")
            return value
        if kind in {ValueType.I32, ValueType.U32}:
            if type(value) is not int:
                raise TypeError(f"particle parameter {parameter.name!r} requires an integer")
            if kind is ValueType.U32 and value < 0:
                raise ValueError(f"particle parameter {parameter.name!r} cannot be negative")
            return int(value)
        dimension = {
            ValueType.F32: 1,
            ValueType.VEC2: 2,
            ValueType.VEC3: 3,
            ValueType.VEC4: 4,
            ValueType.COLOR: 4,
        }.get(kind)
        values = [value] if dimension == 1 else value
        if (
            dimension is None
            or not isinstance(values, (list, tuple))
            or len(values) != dimension
            or any(type(item) not in {int, float} for item in values)
        ):
            raise TypeError(f"particle parameter {parameter.name!r} has an invalid value")
        normalized = [float(item) for item in values]
        if not all(math.isfinite(item) for item in normalized):
            raise ValueError(f"particle parameter {parameter.name!r} must be finite")
        return normalized[0] if dimension == 1 else normalized

    def _set_typed_parameter(self, name: str, value, expected: ValueType) -> None:
        parameter = self._require_exposed_parameter(name)
        if parameter.value_type.value_type is not expected:
            raise TypeError(
                f"particle parameter {parameter.name!r} is {parameter.value_type.value_type.value}, "
                f"not {expected.value}"
            )
        self._set_resolved_parameter(parameter, value)

    def _get_typed_parameter(self, name: str, expected: ValueType, default):
        parameter = self._find_exposed_parameter(name, compile_if_needed=True)
        if parameter is None:
            return default
        if parameter.value_type.value_type is not expected:
            raise TypeError(
                f"particle parameter {parameter.name!r} is {parameter.value_type.value_type.value}, "
                f"not {expected.value}"
            )
        return self._parameter_overrides.get(parameter.stable_id, parameter.default)

    def _upload_parameter_overrides(self, parameter_ids: tuple[str, ...]) -> None:
        if self._has_unpublished_candidate():
            return
        kernel = self._particle_kernel
        if kernel is None or not self._has_runtime() or not parameter_ids:
            return
        updates = pack_gpu_particle_parameter_updates(
            kernel.parameters, self._parameter_overrides, parameter_ids,
        )
        native = self._native_engine()
        if native is None or not hasattr(native, "_update_gpu_particle_parameters"):
            raise RuntimeError("GPU particle parameter updates require the native particle runtime")
        error = native._update_gpu_particle_parameters(self._batch_id, updates)
        if error:
            raise RuntimeError(error)

    def _refresh_parameter_material_bindings(self, parameter_ids=None) -> None:
        """Re-author output material inputs connected to graph parameters.

        ``None`` re-applies every binding. A collection limits work to the
        outputs and bindings connected to those parameters; other bindings
        already hold the values written when they last changed.
        """
        if not self._has_runtime() or self._has_unpublished_candidate():
            return
        metadata = self._particle_metadata
        selected = None if parameter_ids is None else frozenset(parameter_ids)
        if selected is not None and not selected:
            return
        for emitter in metadata.emitters:
            for output in emitter.outputs:
                if selected is not None and not any(
                    binding.parameter_id in selected for binding in output.shader_properties
                ):
                    continue
                self._gpu_material_binding(
                    output, emitter.stable_id, metadata.parameters, only_parameter_ids=selected,
                )
