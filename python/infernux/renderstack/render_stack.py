"""
RenderStack — Scene-level rendering configuration component.

RenderStack is a scene-singleton InxComponent that manages:
- The active RenderPipeline (topology skeleton + EffectStages)
- Ordered reusable Effect assets mounted into those stages
- Graph construction and parameter-only hot updates

Architecture::

    RenderStack (InxComponent, scene singleton)
      ├── selected_pipeline: RenderPipeline  (defines topology skeleton)
      └── effect_slots: List[EffectSlot]      (stage-owned reusable assets)

    Each frame:
      1. RenderStack.render(context, view)
      2. Lazy-build graph if invalidated
      3. context.apply_graph(desc) + context.submit_culling(culling)

Usage::

    # In a scene setup script
    stack = game_object.add_component(RenderStack)
    # Default Forward is stored explicitly. Select another built-in pipeline
    # only when the scene needs it.
    stack.set_pipeline("Default Forward")
    stack.add_effect_slot("final", bloom_effect_ref)
"""

from __future__ import annotations

import json as _json
import os
import weakref
from dataclasses import dataclass, field
from contextlib import nullcontext
from typing import Dict, Optional

from infernux.components.component import InxComponent
from infernux.components.fields import FieldType, list_field
from infernux.components.decorators import disallow_multiple, add_component_menu, execute_in_edit_mode
from infernux.core.shader import Shader
from infernux.debug import Debug
from infernux.lib import _Infernux
from infernux.renderstack._pipeline_common import (
    COLOR_TEXTURE,
    ensure_standard_post_process_points,
    ensure_standard_screen_ui_tail,
)
from infernux.renderstack.effect_slot import EffectSlot
from infernux.renderstack.render_effect_compiler import RenderEffectArtifactRegistry
from infernux.renderstack.render_pipeline import RenderPipeline
from infernux.renderstack.resource_bus import ResourceBus



from ._render_pipeline_reload import PipelineReloadMixin

@dataclass
class _ViewGraphState:
    """One output-sample contract; graph and effect bindings never cross variants."""

    description: object = None
    build_failed: bool = False
    bindings: list = field(default_factory=list)
    upload_revisions: dict = field(default_factory=dict)
    errors: tuple[str, ...] = ()
    artifact_generation: int = 0
    attempted_artifact_generation: int = 0
    rejected_shader_revision: int | None = None
    pipeline_error: str = ""
    rejected_texture_inputs: tuple = ()
    lighting_signature: tuple | None = None


@disallow_multiple
@add_component_menu("Rendering/RenderStack")
@execute_in_edit_mode
class RenderStack(PipelineReloadMixin, InxComponent):
    """Scene-level rendering configuration component.

    Manages the active RenderPipeline and its reusable EffectStage assets for
    the current scene. At most one RenderStack can be active at a time.

    Attributes:
        pipeline_class_name: Selected pipeline display name.
        effect_slots: Ordered Effect assets grouped by pipeline stage.
    """

    _component_category_ = "Rendering"

    # One RenderStack is active per loaded Scene. Additive scenes are peers in
    # one World, so a process-global singleton cannot represent ownership.
    # Keep this separate from InxComponent._active_instances, whose values are
    # lists keyed by GameObject ID. A World ID may legally equal an object ID.
    _scene_instances: Dict[int, "RenderStack"] = {}
    # Every stack bound to a native component, including dormant ones. Scene
    # lookups use it to prove that no candidate exists without walking every
    # GameObject after each structural change.
    _bound_instances = weakref.WeakSet()

    @staticmethod
    def _scene_key(scene) -> int:
        return int(getattr(scene, "world_id", 0) or 0) if scene is not None else 0

    @classmethod
    def instance(cls, scene=None) -> Optional["RenderStack"]:
        """Return the RenderStack owned by *scene*, or ``None``.

        Scene replacement retains the previous native world until the new
        document has been published.  During that window an old component can
        still be valid and active, so component liveness alone is not enough
        to authorize it for rendering the new scene.
        """
        if scene is None:
            try:
                from infernux.lib import SceneManager as _NativeSceneManager

                scene = _NativeSceneManager.instance().get_active_scene()
            except Exception:
                scene = None
        key = cls._scene_key(scene)
        if key <= 0:
            return None
        inst = cls._scene_instances.get(key)
        if inst is not None and not cls._is_effectively_active(inst, scene=scene):
            cls._scene_instances.pop(key, None)
            return None
        return inst

    def _bind_native_component(self, cpp_component, game_object=None):
        super()._bind_native_component(cpp_component, game_object)
        if cpp_component is not None:
            RenderStack._bound_instances.add(self)

    def _set_game_object(self, game_object):
        super()._set_game_object(game_object)
        if game_object is not None:
            RenderStack._bound_instances.add(self)

    @classmethod
    def has_bound_candidate(cls, scene, *, exclude: Optional["RenderStack"] = None) -> bool:
        """Return whether any bound stack other than *exclude* can own *scene*.

        The bound set is a superset of every stack reachable through the
        scene graph, so ``False`` proves that a full scene scan would find
        nothing.
        """
        for stack in tuple(RenderStack._bound_instances):
            if (
                stack is not exclude
                and isinstance(stack, cls)
                and cls._is_effectively_active(stack, scene=scene)
            ):
                return True
        return False

    @classmethod
    def clear_active_instance(cls, scene=None) -> None:
        """Forget the active stack for one Scene, or all loaded Scenes."""
        if scene is None:
            cls._scene_instances.clear()
            return
        cls._scene_instances.pop(cls._scene_key(scene), None)

    @classmethod
    def activate_instance(cls, stack: "RenderStack", scene) -> None:
        """Publish one live stack as the owner of its Scene."""
        if not cls._is_effectively_active(stack, scene=scene):
            raise RuntimeError("RenderStack activation requires its live owning Scene")
        stack._owning_scene = scene
        cls._scene_instances[cls._scene_key(scene)] = stack

    @classmethod
    def refresh_active_instance(
        cls,
        scene=None,
        *,
        exclude: Optional["RenderStack"] = None,
    ) -> Optional["RenderStack"]:
        """Resolve ownership once after a scene graph has been published."""
        if scene is None:
            try:
                from infernux.lib import SceneManager as _NativeSceneManager
                scene = _NativeSceneManager.instance().get_active_scene()
            except Exception:
                return None
        if scene is None or not hasattr(scene, "get_all_objects"):
            return None
        key = cls._scene_key(scene)
        cls._scene_instances.pop(key, None)
        if not cls.has_bound_candidate(scene, exclude=exclude):
            return None
        get_py_objects = getattr(scene, "_get_py_component_objects", None)
        candidates = get_py_objects() if callable(get_py_objects) else (scene.get_all_objects() or ())
        for obj in candidates:
            if not obj.is_active_in_hierarchy():
                continue
            for component in obj.get_py_components() or ():
                if (
                    isinstance(component, cls)
                    and component is not exclude
                    and cls._is_effectively_active(component, scene=scene)
                ):
                    cls.activate_instance(component, scene)
                    component.invalidate_graph()
                    return component
        return None

    @classmethod
    def _is_effectively_active(
        cls,
        stack: Optional["RenderStack"],
        *,
        scene=None,
    ) -> bool:
        if stack is None or not stack.is_valid or not stack.enabled:
            return False
        go = stack._try_get_game_object()
        if go is None or not go.is_active_in_hierarchy():
            return False
        if scene is not None and getattr(go, "scene", None) is not scene:
            return False
        return True

    # ---- Serialized fields ----
    DEFAULT_PIPELINE_NAME = "Default Forward"

    pipeline_class_name: str = DEFAULT_PIPELINE_NAME
    pipeline_params_json: str = ""  # Persisted pipeline parameter snapshot.
    effect_slots: list = list_field(
        element_type=FieldType.SERIALIZABLE_OBJECT,
        element_class=EffectSlot,
        default=[],
        tooltip="Ordered Effect assets mounted into pipeline stages.",
    )
    # ---- Runtime state (not serialized) ----
    _pipeline = None  # Optional[RenderPipeline]
    _graph_states: dict[int, _ViewGraphState] = None
    _lighting_graph_variants: dict[tuple, dict[int, _ViewGraphState]] = None
    _effect_graph_variants: dict[int, list[_ViewGraphState]] = None
    _active_graph_state: Optional[_ViewGraphState] = None
    _output_samples: int = 0
    _resource_bus: Optional[ResourceBus] = None
    _pipeline_module = None  # module object for watchdog hot-reload subscription
    _pipeline_owner = None
    _pipeline_param_store: Dict[str, Dict[str, object]] = None
    _pipeline_catalog_signature: tuple = ()
    _topology_probe_cache = None
    _topology_probe_error: str = ""
    _pipeline_source_file: str = ""
    _pipeline_console_source: str = ""
    _pipeline_console_message: str = ""
    _owning_scene = None
    _observed_effect_slots = ()
    _shadow_lights_present: bool | None = None

    @property
    def _graph_state(self) -> _ViewGraphState:
        if self._active_graph_state is None:
            self._select_graph_state(0)
        return self._active_graph_state

    def _select_graph_state(self, output_samples: int) -> None:
        if self._active_graph_state is not None and output_samples == self._output_samples:
            return
        if self._graph_states is None:
            self._graph_states = {}
        state = self._graph_states.get(output_samples)
        if state is None:
            state = self._graph_states[output_samples] = _ViewGraphState()
        self._output_samples = output_samples
        self._active_graph_state = state

    # ==================================================================
    # Lifecycle
    # ==================================================================

    def awake(self) -> None:
        """Initialize the component.

        Multiple RenderStacks may exist in a scene, but only one can be active
        at a time. Activation is managed through ``on_enable`` and
        ``on_disable``.
        """
        # Initialize runtime fields while preserving values restored by
        # on_after_deserialize().
        if self._pipeline_param_store is None:
            self._pipeline_param_store = {}
        if self.effect_slots is None:
            self.effect_slots = []
        self._pipeline_catalog_signature = ()
        self._register_pipeline_catalog_reload()
        self._sync_pipeline_catalog()

        # If no active instance (or existing one is stale), self-promote
        # provided this component is enabled.
        scene = getattr(self.game_object, "scene", None)
        self._owning_scene = scene
        existing = RenderStack.instance(scene)
        if existing is not None and existing is not self:
            if RenderStack._is_effectively_active(existing):
                # Another valid RenderStack is active; stay dormant.
                # on_enable() will take over when this one is enabled.
                return
            # Stale — evict it
            RenderStack.clear_active_instance(scene)
        if RenderStack._is_effectively_active(self):
            RenderStack.activate_instance(self, scene)

    def on_destroy(self) -> None:
        """Dispose pipeline resources and promote another active stack if needed."""
        self._observe_effect_slots(())
        self._unregister_pipeline_catalog_reload()
        self._unregister_pipeline_reload()
        self._clear_pipeline_diagnostic()
        RenderStack._bound_instances.discard(self)
        scene = self._owning_scene
        key = RenderStack._scene_key(scene)
        was_active = RenderStack._scene_instances.get(key) is self
        if was_active:
            RenderStack.clear_active_instance(scene)
        if self._pipeline is not None and hasattr(self._pipeline, "dispose"):
            self._pipeline.dispose()
        self._pipeline = None
        self._graph_states = None
        self._lighting_graph_variants = None
        self._active_graph_state = None
        self._topology_probe_error = ""
        self._resource_bus = None
        if was_active:
            self._promote_next_stack()
        self._owning_scene = None

    def on_enable(self) -> None:
        """Become the active RenderStack when enabled."""
        if RenderStack._is_effectively_active(self):
            scene = getattr(self.game_object, "scene", None)
            self._owning_scene = scene
            self._shadow_poll_elapsed = 0.0
            self._shadow_lights_present = None
            self._shadow_light_components = []
            self._shadow_light_scene_version = -1
            RenderStack.activate_instance(self, scene)
            self.invalidate_graph()

    def update(self, delta_time: float) -> None:
        """Poll light shadow state so topology follows authored light changes."""
        if not getattr(self.pipeline, "shadows_enabled", False):
            return
        self._shadow_poll_elapsed = getattr(self, "_shadow_poll_elapsed", 0.0) + delta_time
        if self._shadow_poll_elapsed < 0.5:
            return
        self._shadow_poll_elapsed = 0.0
        present = self._scene_has_shadow_casting_lights()
        if present != self._shadow_lights_present:
            self._shadow_lights_present = present
            self.invalidate_graph()

    def on_disable(self) -> None:
        """Release active ownership and promote another enabled RenderStack."""
        scene = self._owning_scene or getattr(self.game_object, "scene", None)
        if RenderStack._scene_instances.get(RenderStack._scene_key(scene)) is self:
            RenderStack.clear_active_instance(scene)
            self._promote_next_stack()
        self.invalidate_graph()

    # ------------------------------------------------------------------
    # Singleton promotion
    # ------------------------------------------------------------------

    def _promote_next_stack(self) -> None:
        """Scan the scene for another enabled RenderStack and promote it."""
        try:
            scene = self._owning_scene
        except Exception as _exc:
            Debug.log(f"[Suppressed] {type(_exc).__name__}: {_exc}")
            return
        RenderStack.refresh_active_instance(scene, exclude=self)

    # ------------------------------------------------------------------
    # Serialization hooks
    # ------------------------------------------------------------------

    def on_before_serialize(self) -> None:
        """Persist the current pipeline parameter snapshot."""
        self.sync_pipeline_parameters()

    def sync_pipeline_parameters(self) -> None:
        """Mirror live pipeline parameters into the serialized component state."""
        self._save_current_pipeline_params()
        serialized = _json.dumps(self._pipeline_param_store, allow_nan=False)
        if self.pipeline_params_json != serialized:
            self.pipeline_params_json = serialized

    def set_pipeline_parameter(
        self,
        field_name: str,
        value,
        *,
        pipeline_class_name: str | None = None,
    ) -> None:
        """Commit one pipeline parameter through the persistent stack document.

        Pipeline instances are disposable runtime projections. Undo/redo and
        editor automation call this API so a graph rebuild never leaves a
        command pointing at a stale Python pipeline object.
        """
        from infernux.components.fields import (
            coerce_serialized_field_input, get_serialized_fields, normalize_runtime_field_value,
        )
        from infernux.components.value_codec import VALUE_CODECS

        selected_pipeline = (
            self.pipeline_class_name
            if pipeline_class_name is None
            else str(pipeline_class_name or "").strip() or self.DEFAULT_PIPELINE_NAME
        )
        key = self._pipeline_key(selected_pipeline)
        pipeline = self.pipeline if selected_pipeline == self.pipeline_class_name else None
        if pipeline is not None:
            pipeline_type = type(pipeline)
        elif selected_pipeline == self.DEFAULT_PIPELINE_NAME:
            from infernux.renderstack.forward_parameters import DefaultForwardParameters
            pipeline_type = DefaultForwardParameters
        else:
            pipeline_type = self.discover_pipelines().get(selected_pipeline)
        if pipeline_type is not None:
            fields = get_serialized_fields(pipeline_type)
            if field_name not in fields:
                raise AttributeError(
                    f"pipeline '{selected_pipeline}' has no serialized parameter "
                    f"'{field_name}'"
                )
            value = coerce_serialized_field_input(value, fields[field_name], f"{selected_pipeline}.{field_name}")
            value = normalize_runtime_field_value(value, fields[field_name])
        if pipeline is not None:
            previous_params = self._encode_pipeline_params(pipeline)
            params = self._encode_pipeline_params(pipeline, {field_name: value})
        else:
            params = dict((self._pipeline_param_store or {}).get(key, {}))
            params[field_name] = VALUE_CODECS.encode(value, f"{selected_pipeline}.{field_name}")

        candidate = dict(self._pipeline_param_store or {})
        candidate[key] = params
        serialized = _json.dumps(candidate, allow_nan=False)
        changed = pipeline is None or previous_params != params
        previous_signature = None
        if changed and pipeline is not None and field_name in {"global_illumination", "ray_quality"}:
            previous_signature = self._lighting_graph_signature(pipeline, previous_params)
        # Validate and encode the entire candidate before changing the live
        # projection or its authoritative saved document.
        if pipeline is not None and changed:
            previous_deserializing = getattr(pipeline, "_inf_deserializing", False)
            pipeline._inf_deserializing = True
            try:
                setattr(pipeline, field_name, value)
            finally:
                pipeline._inf_deserializing = previous_deserializing
        self._pipeline_param_store = candidate
        if self.pipeline_params_json != serialized:
            self.pipeline_params_json = serialized
        if selected_pipeline == self.pipeline_class_name and changed:
            if previous_signature is None:
                self.invalidate_graph()
            else:
                self._switch_lighting_graph_variant(
                    previous_signature, self._lighting_graph_signature(pipeline, params),
                )

    @staticmethod
    def _lighting_graph_signature(pipeline, params=None):
        # Custom pipelines may depend on mutable state beyond their serialized
        # parameters; only the built-in lighting declarations have this contract.
        from infernux.renderstack.default_forward_pipeline import DefaultForwardPipeline
        from infernux.renderstack.default_deferred_pipeline import DefaultDeferredPipeline
        from infernux.renderstack._platform_quality import lighting_profile_signature

        if type(pipeline) not in (DefaultForwardPipeline, DefaultDeferredPipeline):
            return None
        return (
            type(pipeline), Shader._runtime_revision,
            RenderEffectArtifactRegistry.topology_generation(),
            lighting_profile_signature(),
            _json.dumps(RenderStack._encode_pipeline_params(pipeline) if params is None else params,
                        sort_keys=True, allow_nan=False),
        )

    def _switch_lighting_graph_variant(self, previous_signature, signature) -> None:
        variants = self._lighting_graph_variants
        if variants is None:
            variants = self._lighting_graph_variants = {}
        # Shader/effect/source/profile changes cannot resurrect older graphs.
        for key in tuple(variants):
            if key[:-1] != signature[:-1]:
                del variants[key]
        reusable = {
            samples: state for samples, state in (self._graph_states or {}).items()
            if state.description is not None and not state.build_failed
            and state.lighting_signature == previous_signature
        }
        if reusable and previous_signature[:-1] == signature[:-1]:
            variants.pop(previous_signature, None)
            variants[previous_signature] = reusable
        self._graph_states = variants.pop(signature, {})
        while len(variants) > 6:
            del variants[next(iter(variants))]
        self._active_graph_state = None
        self._select_graph_state(self._output_samples)
        self._topology_probe_cache = None
        self._publish_pipeline_diagnostic()
        self._notify_graph_edit()

    def on_after_deserialize(self) -> None:
        """Restore the canonical pipeline and EffectStage state."""
        # Normalize the removed empty-string sentinel at the component
        # boundary so every public reader observes the same pipeline state.
        if not str(self.pipeline_class_name or "").strip():
            self.pipeline_class_name = self.DEFAULT_PIPELINE_NAME
        # Register as the active instance so that the fast-path in
        # RenderStackPipeline._find_render_stack works even in edit mode
        # (where awake() is not called).
        game_object = self._try_get_game_object()
        scene = getattr(game_object, "scene", None) if game_object is not None else None
        if scene is not None and RenderStack.instance(scene) is None and RenderStack._is_effectively_active(self, scene=scene):
            self._owning_scene = scene
            RenderStack.activate_instance(self, scene)

        if self._pipeline_param_store is None:
            self._pipeline_param_store = {}

        self._normalize_effect_slots()

        data = _json.loads(self.pipeline_params_json) if self.pipeline_params_json else {}
        if type(data) is not dict:
            raise TypeError("RenderStack pipeline parameters must be an object")
        from infernux.components.fields import get_serialized_fields
        from infernux.components.value_codec import VALUE_CODECS
        from infernux.renderstack.forward_parameters import DefaultForwardParameters

        pipeline_types = {"__default__": DefaultForwardParameters, **self.discover_pipelines()}
        current = {}
        for pipeline_name, params in data.items():
            if type(params) is not dict:
                raise TypeError(f"RenderStack pipeline '{pipeline_name}' parameters must be an object")
            pipeline_type = pipeline_types.get(pipeline_name)
            if pipeline_type is None:
                # Missing implementation is not evidence that author fields
                # were removed. Preserve them until their provider is restored.
                current[pipeline_name] = params
                continue
            declared = get_serialized_fields(pipeline_type)
            current[pipeline_name] = {}
            for name, value in params.items():
                if name in declared:
                    VALUE_CODECS.validate(value, declared[name], f"{pipeline_name}.{name}")
                    current[pipeline_name][name] = value
        serialized = _json.dumps(current, allow_nan=False)
        self._pipeline_param_store = current
        self.pipeline_params_json = serialized

        # Deserialization may be repeated on an existing editor component.
        # Recreate the selected pipeline only after its parameter store exists.
        self._pipeline = None
        self.invalidate_graph()
        self._cached_ips = None

    # ==================================================================
    # Pipeline management
    # ==================================================================

    @property
    def effect_compile_errors(self) -> tuple[str, ...]:
        """Current non-destructive diagnostics for mounted Effect assets."""
        errors = tuple(dict.fromkeys(
            error for state in (self._graph_states or {}).values()
            for error in (*state.errors, state.pipeline_error) if error
        ))
        if self._topology_probe_error:
            return (*errors, self._topology_probe_error)
        return errors

    @property
    def effect_stages(self):
        """Pipeline-declared EffectStages in topology order."""
        return tuple(self._build_full_topology_probe().effect_stages)

    @property
    def orphan_effect_slots(self):
        """Saved slots whose stage was removed from the current pipeline."""
        stages = self.effect_stages
        return tuple(
            slot
            for slot in (self.effect_slots or ())
            if not any(stage.stable_id == slot.stage_id for stage in stages)
        )

    def _resolve_effect_stage(self, stage_id: str):
        from infernux.renderstack.effect_stage import validate_effect_stage_id

        normalized_id = validate_effect_stage_id(stage_id)
        for stage in self.effect_stages:
            if stage.stable_id == normalized_id:
                return stage
        valid = [stage.stable_id for stage in self.effect_stages]
        raise ValueError(
            f"pipeline '{self.pipeline.name}' does not declare EffectStage "
            f"{normalized_id!r}; valid stages: {valid}"
        )

    def get_effect_stage_slots(self, stage_id: str):
        """Return the ordered structured slots for one stable EffectStage."""
        stage = self._resolve_effect_stage(stage_id)
        return tuple(
            slot for slot in (self.effect_slots or ()) if stage.stable_id == slot.stage_id
        )

    def set_effect_stage_slots(self, stage_id: str, slots) -> None:
        """Replace one stage list while preserving all other stage bindings."""
        import copy

        stage = self._resolve_effect_stage(stage_id)
        replacement = []
        for slot in slots:
            if not isinstance(slot, EffectSlot):
                raise TypeError("RenderStack stage slots must be EffectSlot values")
            slot = copy.deepcopy(slot)
            slot.stage_id = stage.stable_id
            replacement.append(slot)
        candidate = [
            slot for slot in self.effect_slots if stage.stable_id != slot.stage_id
        ] + replacement
        self._normalize_effect_slots(candidate)
        self.effect_slots = candidate
        self.invalidate_graph()

    def add_effect_slot(self, stage_id: str, effect=None, *, enabled: bool = True) -> EffectSlot:
        """Append a serializable Effect asset slot to one pipeline stage."""
        stage = self._resolve_effect_stage(stage_id)
        slot = EffectSlot(
            stage_id=stage.stable_id,
            effect=effect,
            enabled=enabled,
        )
        self.effect_slots = [*self.effect_slots, slot]
        self.invalidate_graph()
        return slot

    def get_effect(self, stage_id: str, index: int = 0):
        """Resolve one mounted Effect for ordinary runtime scripts."""
        slots = self.get_effect_stage_slots(stage_id)
        if index < 0 or index >= len(slots):
            return None
        return slots[index].effect

    def remap_orphan_effect_stage(self, old_stage_id: str, new_stage_id: str) -> int:
        """Move preserved orphan slots onto one currently declared stage."""
        from infernux.renderstack.effect_stage import validate_effect_stage_id

        old_id = validate_effect_stage_id(old_stage_id)
        if any(stage.stable_id == old_id for stage in self.effect_stages):
            raise ValueError(f"EffectStage {old_id!r} is declared and is not orphaned")
        target = self._resolve_effect_stage(new_stage_id)
        remapped = 0
        for slot in self.effect_slots or ():
            if slot.stage_id == old_id:
                slot.stage_id = target.stable_id
                remapped += 1
        if remapped:
            self._normalize_effect_slots()
            self.invalidate_graph()
        return remapped

    def _normalize_effect_slots(self, slots=None) -> None:
        import uuid
        from infernux.renderstack.effect_stage import validate_effect_stage_id

        slot_ids = set()
        normalized = []
        for slot in (self.effect_slots or []) if slots is None else slots:
            if not isinstance(slot, EffectSlot):
                raise TypeError("RenderStack.effect_slots must contain EffectSlot values")
            stage_id = validate_effect_stage_id(slot.stage_id)
            slot_id = slot.slot_id or uuid.uuid4().hex
            if slot_id in slot_ids:
                raise ValueError(f"duplicate effect slot_id: {slot_id!r}")
            slot_ids.add(slot_id)
            normalized.append((slot, stage_id, slot_id))
        # Publish normalization only after the complete list is valid, including
        # IDs owned by other stages. Rejection must not mutate live/caller slots.
        for slot, stage_id, slot_id in normalized:
            slot.stage_id = stage_id
            slot.slot_id = slot_id

    @staticmethod
    def discover_pipelines() -> Dict[str, type]:
        """Discover all RenderPipeline subclasses in the project.

        Returns:
            A mapping of ``{display_name: class}``.
        """
        from infernux.renderstack.discovery import discover_pipelines

        return discover_pipelines()

    def set_pipeline(self, pipeline_class_name: str) -> None:
        """Switch the active render pipeline.

        An empty value is normalized to the explicit default pipeline name.
        """
        pipeline_class_name = str(pipeline_class_name or "").strip() or self.DEFAULT_PIPELINE_NAME
        if self.pipeline_class_name == pipeline_class_name:
            return
        self._save_current_pipeline_params()
        self.pipeline_class_name = pipeline_class_name
        self._pipeline = None
        self._pipeline_source_file = ""
        self._cached_ips = None
        self.invalidate_graph()

    @property
    def pipeline(self):  # -> RenderPipeline
        """Current pipeline instance, created lazily."""
        if self._pipeline is None:
            candidate = self._create_pipeline()
            self._restore_pipeline_params(candidate)
            self._pipeline = candidate
            # Wire back-reference so pipeline param changes can
            # invalidate the graph via self._render_stack.
            if hasattr(self._pipeline, '_render_stack'):
                self._pipeline._render_stack = self
        return self._pipeline

    def _scene_has_shadow_casting_lights(self) -> bool:
        owner = self._try_get_game_object()
        scene = owner.scene if owner is not None else None
        if scene is None:
            return True
        native_query = getattr(scene, "_has_shadow_casting_lights", None)
        if callable(native_query):
            return bool(native_query())
        version = int(getattr(scene, "structure_version", 0))
        if version != getattr(self, "_shadow_light_scene_version", -1):
            from infernux import Light

            self._shadow_light_components = [
                light
                for obj in scene.get_all_objects()
                if obj.is_active_in_hierarchy()
                for light in (obj.get_component(Light),)
                if light is not None
            ]
            self._shadow_light_scene_version = version
        return any(
            light.enabled and int(light.shadows) != 0
            for light in getattr(self, "_shadow_light_components", ())
        )

    # ==================================================================
    # Graph construction
    # ==================================================================

    def _build_full_topology_probe(self):
        """Return a RenderGraph with the pipeline-defined topology.

        Used by the common Inspector model to display the same sequence the
        pipeline explicitly defines.
        """
        if self._topology_probe_cache is not None:
            return self._topology_probe_cache

        from infernux.rendergraph.graph import RenderGraph

        try:
            g = RenderGraph("_FullTopologyProbe")
            if getattr(self.pipeline, "shadows_enabled", False):
                g._shadow_lights_present = self._scene_has_shadow_casting_lights()
            self.pipeline._defining_graph = g
            try:
                owner = self._pipeline_owner
                with owner.enter() if owner is not None else nullcontext():
                    self.pipeline.define_topology(g)
            finally:
                self.pipeline._defining_graph = None
            # Keep the Inspector probe consistent with build(): custom
            # pipelines also expose the mandatory display-space Screen UI tail.
            ensure_standard_post_process_points(g)
            ensure_standard_screen_ui_tail(g)
        except Exception as exc:
            diagnostic = f"Pipeline topology is invalid: {type(exc).__name__}: {exc}."
            diagnostic += " Current Inspector topology is unavailable."
            # This probe describes Inspector topology, not runtime publication.
            # The renderer owns the Console diagnostic for a rejected candidate.
            self._topology_probe_error = diagnostic
            raise

        self._topology_probe_error = ""
        self._topology_probe_cache = g
        return g

    def _clear_pipeline_diagnostic(self) -> None:
        if self._pipeline_console_source:
            Debug.clear_source_entries(
                self._pipeline_console_source, f"[RenderStack:{self.component_id}] ",
            )
        self._pipeline_console_source = ""
        self._pipeline_console_message = ""

    def _publish_pipeline_diagnostic(self) -> None:
        """One source-owned Console diagnostic across this stack's output variants."""
        # The Player has no Inspector. Include disabled effect slots in its
        # diagnostic even if the remaining graph was accepted by the renderer.
        player = os.environ.get("_INFERNUX_PLAYER_MODE") == "1"
        errors = self.effect_compile_errors if player else tuple(dict.fromkeys(
            state.pipeline_error for state in (self._graph_states or {}).values()
            if state.pipeline_error
        ))
        message = "\n".join(errors)
        source = self._pipeline_source_file or __file__
        if message and message == self._pipeline_console_message and source == self._pipeline_console_source:
            return
        self._clear_pipeline_diagnostic()
        if message:
            from datetime import datetime
            from infernux.debug import DebugConsole, LogEntry, LogType

            self._pipeline_console_source = source
            self._pipeline_console_message = message
            diagnostic = f"[RenderStack:{self.component_id}] {message}"
            if player:
                from infernux.engine.player_log import write_player_log

                write_player_log(f"[Error] {diagnostic}")
            DebugConsole.instance().log(LogEntry(
                message=diagnostic,
                log_type=LogType.ERROR,
                timestamp=datetime.now(),
                source_file=source,
                context=self,
            ))

    def _reject_graph_publication(self, description, diagnostic: str) -> None:
        """Latch a native refusal without reapplying a historical graph."""
        from infernux.renderstack.render_effect_compiler import RenderEffectArtifactRegistry

        state = self._graph_state
        state.description = None
        state.bindings = []
        state.upload_revisions = {}
        state.build_failed = True
        state.attempted_artifact_generation = RenderEffectArtifactRegistry.topology_generation()
        state.rejected_shader_revision = Shader._runtime_revision
        state.pipeline_error = (
            f"Pipeline graph publication rejected: native graph rejected '{description.name}' "
            f"(source_revision={description.source_revision}). This view was not submitted."
        )
        if diagnostic:
            state.pipeline_error += f"\n{diagnostic}"
        self._publish_pipeline_diagnostic()

    def invalidate_graph(self) -> None:
        """Mark the graph as needing a rebuild.

        This is called automatically after effect or pipeline changes.
        """
        self._clear_graph_cache()
        self._notify_graph_edit()

    def _notify_graph_edit(self) -> None:
        if self._scene_instances.get(self._scene_key(self._owning_scene)) is self:
            owner = self._try_get_game_object()
            if owner is not None:
                _Infernux._notify_presentation_author_edit(owner)

    def _clear_graph_cache(self) -> None:
        self._lighting_graph_variants = None
        self._effect_graph_variants = None
        for state in (self._graph_states or {}).values():
            state.description = None
            state.bindings = []
            state.upload_revisions = {}
            state.build_failed = False
            state.rejected_shader_revision = None
            state.rejected_texture_inputs = ()
            state.lighting_signature = None
        # A new declaration/parameter edit may reproduce the same error after
        # script publication has retired the preceding source diagnostics.
        self._pipeline_console_message = ""
        self._topology_probe_cache = None

    def _observe_effect_slots(self, slots) -> None:
        # Subscribe when topology changes. Disabled slots must also wake the graph.
        for slot in self._observed_effect_slots:
            slot._unobserve(self)
        self._observed_effect_slots = tuple(slots)
        for slot in self._observed_effect_slots:
            slot._observe(self)

    def build_graph(self, *, output_samples: int = 0):  # -> RenderGraphDescription
        """Build the complete RenderGraph.

        The pipeline defines topology and EffectStages. Structured EffectSlot
        assets are compiled only at those stages before the graph is built.

        Returns:
            Compiled ``RenderGraphDescription`` ready for
            ``context.apply_graph()``.
        """
        from infernux.rendergraph.graph import RenderGraph

        self._select_graph_state(output_samples)
        self._observe_effect_slots(self.effect_slots)
        graph = RenderGraph("Pipeline+Stack", output_samples=output_samples)
        self._resource_bus = ResourceBus(graph=graph)
        compiled_effects = []
        effect_errors = []

        from infernux.renderstack.render_effect_compiler import (
            resolve_enabled_effect_requirements,
        )

        from infernux.renderstack.geometry_buffers import (
            DEFAULT_GEOMETRY_BUFFERS,
            provider_specs,
        )

        effect_requirements = resolve_enabled_effect_requirements(self.effect_slots)
        # A stage emitted by this graph already has a validated ID. Asking the
        # Inspector to validate it again would re-enter define_topology while
        # the pipeline is still writing the current graph.
        slots_by_stage = {}
        for slot in self._observed_effect_slots:
            slots_by_stage.setdefault(slot.stage_id, []).append(slot)
        provider_names = {
            semantic for semantic, _phase in provider_specs(type(self.pipeline))
        }
        graph.set_geometry_buffer_requirements(
            effect_requirements & (DEFAULT_GEOMETRY_BUFFERS | provider_names)
        )

        def on_effect_stage(stage) -> None:
            from infernux.renderstack.render_effect_compiler import compile_effect_slots

            # A route/layer/stage/composite mount owns a local semantic image
            # set. Reusing one bus across mount points leaks the last isolated
            # route color into the final scene output.
            bus = ResourceBus(graph=graph)
            self._resource_bus = bus
            source_result = graph.current_pass_result
            semantic_resources = (
                source_result.snapshot if source_result is not None
                else graph.current_effect_resources
            )
            for resource_name in stage.contract.inputs:
                resource = semantic_resources.get(resource_name)
                if resource is None:
                    resource = graph.get_texture(resource_name) or graph.get_buffer(resource_name)
                if resource is not None:
                    bus.set(resource_name, resource)

            stage_color = bus.get(COLOR_TEXTURE)
            bindings, errors = compile_effect_slots(
                stage,
                slots_by_stage.get(stage.stable_id, ()),
                graph,
                bus,
            )
            compiled_effects.extend(bindings)
            effect_errors.extend(errors)

            effect_color = bus.get(COLOR_TEXTURE)
            if (stage_color is not None
                    and effect_color is not None
                    and effect_color is not stage_color):
                with graph.name_scope(f"effects/{stage.stable_id}"):
                    with graph.add_pass("Commit") as render_pass:
                        render_pass.set_texture("source_tex", effect_color)
                        render_pass.write_color(stage_color)
                        # Custom effects may publish a different resolution.
                        # Equal-size commits must not resample their pixels.
                        same_extent = (
                            effect_color.size == stage_color.size
                            and effect_color.size_divisor == stage_color.size_divisor
                        )
                        render_pass.fullscreen_quad(
                            "infernux/internal/fullscreen_copy" if same_extent else "infernux/internal/fullscreen_blit"
                        )
                bus.set(COLOR_TEXTURE, stage_color)

            if source_result is not None:
                result_buffers = source_result.snapshot | bus.snapshot()
                effect_result = graph.derive_pass_result(
                    f"effect:{stage.stable_id}",
                    source_result,
                    result_buffers,
                )
                graph.replace_current_pass_result(effect_result)

        graph._effect_stage_callback = on_effect_stage

        from infernux.renderstack.render_effect_compiler import (
            resolve_effect_stage_route_policy,
        )

        graph._effect_route_policy_resolver = lambda stage_ids: (
            resolve_effect_stage_route_policy(
                stage_ids,
                self.get_effect_stage_slots,
            )
        )
        graph._effect_stage_active_resolver = lambda stage_id: any(
            slot.enabled for slot in self.get_effect_stage_slots(stage_id)
        )

        # Pipeline populates graph with passes + injection points
        if getattr(self.pipeline, "shadows_enabled", False):
            graph._shadow_lights_present = self._shadow_lights_present = self._scene_has_shadow_casting_lights()
        self.pipeline._defining_graph = graph
        try:
            owner = self._pipeline_owner
            with owner.enter() if owner is not None else nullcontext():
                self.pipeline.define_topology(graph)
        finally:
            self.pipeline._defining_graph = None
        from infernux.renderstack.render_effect_compiler import (
            RenderEffectArtifactRegistry,
        )

        # Ensure before/after_post_process injection points exist WHILE the
        # callback is still active. graph.build() also auto-injects these,
        # but that happens after the callback is detached — effects targeting
        # these points would never be injected.  Calling injection_point()
        # here triggers the callback so mounted effects are properly inserted.
        ensure_standard_post_process_points(graph)

        # Screen UI is a mandatory RenderStack output contract. Finalize it
        # while the EffectStage callback is active so custom pipelines receive
        # display encoding, overlay rendering, after_screen_ui effects, and the
        # terminal source-scoped semantic buffers as one atomic tail.
        ensure_standard_screen_ui_tail(graph)

        # Validate: no injection point before first pass
        graph.validate_no_ip_before_first_pass()

        # Every mounted effect is committed back to the image owned by its
        # stage. The pipeline therefore remains the sole authority for the
        # final scene output; a route-local bus must never override it.
        if graph._output is None:
            # Only override if the pipeline didn't call set_output() itself.
            # Pipelines that use non-standard output names (e.g. "final")
            # will have already set _output inside define_topology().
            graph.set_output(COLOR_TEXTURE)

        description = graph.build()
        # Publish bindings only after the complete current topology built.
        self._graph_state.artifact_generation = RenderEffectArtifactRegistry.topology_generation()
        self._graph_state.bindings = compiled_effects
        self._graph_state.errors = tuple(effect_errors)
        self._graph_state.upload_revisions = {}

        screen_ui_passes = tuple(
            render_pass.name
            for render_pass in description.passes
            if "ScreenUI" in render_pass.name
        )
        Debug.log_debug(
            "INFERNUX_RENDER_GRAPH_READY "
            f"pipeline={self.pipeline.name!r} passes={len(description.passes)} "
            f"screen_ui={','.join(screen_ui_passes) or 'none'}"
        )
        return description

    def render(self, context, view) -> None:
        """Per-frame render entry point invoked by RenderStackPipeline.

        Lazy-builds the graph on first call or after invalidation,
        then applies the compiled graph and submits culling results.

        Args:
            context: The render context provided by the engine.
            view: The view to render from.
        """
        self._render(context, view)

    def _render(self, context, view, *, prepare_screen_ui=None) -> None:
        view_pipeline = self._pipeline.get_view_pipeline(view) if self._pipeline is not None else None
        if view_pipeline is not None:
            render = view_pipeline.render
            if prepare_screen_ui is not None:
                if (
                    getattr(render, "__func__", None) is RenderPipeline.render
                    and getattr(view_pipeline.render_view, "__func__", None) is RenderPipeline.render_view
                ):
                    view_pipeline._render_standalone(context, view, prepare_screen_ui=prepare_screen_ui)
                    return
                if not prepare_screen_ui(context, view):
                    return
            render(context, view)
            return
        if prepare_screen_ui is not None and not prepare_screen_ui(context, view):
            return
        self._select_graph_state(context.output_samples)
        state = self._graph_state
        updates = []

        if state.description is not None or state.build_failed:
            if (
                RenderEffectArtifactRegistry.topology_generation()
                != (state.attempted_artifact_generation if state.build_failed else state.artifact_generation)
            ):
                self._clear_graph_cache()

        if state.description is not None:
            if not state.description._render_texture_layouts_current():
                self._clear_graph_cache()
            elif state.bindings:
                requires_rebuild, updates = self._collect_effect_parameter_updates(
                    context, force=not context.is_graph_revision_current(state.description.source_revision),
                )
                if requires_rebuild:
                    state, updates = self._switch_effect_graph_variant(context)
        elif (
            state.rejected_shader_revision is not None
            and state.rejected_shader_revision != Shader._runtime_revision
        ) or any(texture.revision != revision for texture, revision in state.rejected_texture_inputs):
            self._clear_graph_cache()

        # Lazy build graph topology (skip if last build failed)
        if state.description is None and not state.build_failed:
            # Graph construction can import materials or build effects. While
            # the catalog is publishing, retain the last image without issuing
            # a new view submission with the invalidated graph.
            from infernux.core.assets import AssetManager

            if AssetManager.refresh_pending():
                return
            culling = context.cull()
            try:
                state.description = self.build_graph(output_samples=self._output_samples)
            except Exception as exc:
                state.attempted_artifact_generation = RenderEffectArtifactRegistry.topology_generation()
                state.pipeline_error = f"Pipeline graph build rejected: {type(exc).__name__}: {exc}."
                from infernux.rendergraph.graph import _rejected_render_texture_inputs

                state.rejected_texture_inputs = _rejected_render_texture_inputs(exc, None)
                state.build_failed = True
                state.description = None
                state.bindings = []
                state.upload_revisions = {}
                self._publish_pipeline_diagnostic()
                return

            if not context.apply_graph(state.description):
                self._reject_graph_publication(state.description, context._graph_rejection)
                return
            if not state.build_failed:
                state.lighting_signature = self._lighting_graph_signature(self.pipeline)
                state.pipeline_error = ""
                self._publish_pipeline_diagnostic()

            context.submit_culling(culling)
        elif state.description is not None:
            if not context.render_with_graph(state.description, updates):
                self._reject_graph_publication(state.description, context._graph_rejection)
                return

    def _switch_effect_graph_variant(self, context):
        samples = self._output_samples
        previous = self._graph_state
        variants = self._effect_graph_variants
        if variants is None:
            variants = self._effect_graph_variants = {}
        pool = variants.setdefault(samples, [])
        current_gen = RenderEffectArtifactRegistry.topology_generation()
        for candidate in list(pool):
            if (
                candidate.description is None
                or candidate.build_failed
                or candidate.artifact_generation != current_gen
                or not candidate.description._render_texture_layouts_current()
            ):
                continue
            self._graph_states[samples] = self._active_graph_state = candidate
            cand_rebuild, cand_updates = self._collect_effect_parameter_updates(
                context,
                force=not context.is_graph_revision_current(candidate.description.source_revision),
            )
            if not cand_rebuild:
                pool.remove(candidate)
                if previous.description is not None and not previous.build_failed:
                    pool.append(previous)
                    if len(pool) > 6:
                        del pool[0]
                return candidate, cand_updates
        if previous.description is not None and not previous.build_failed:
            pool.append(previous)
            if len(pool) > 6:
                del pool[0]
        fresh = _ViewGraphState()
        self._graph_states[samples] = self._active_graph_state = fresh
        self._pipeline_console_message = ""
        return fresh, []

    def _collect_effect_parameter_updates(self, context, *, force=False):
        state = self._graph_state
        bindings = state.bindings or ()
        if not bindings:
            return False, []
        graph_id = context.graph_instance_id
        updates = []
        for binding in bindings:
            revision_key = (graph_id, binding.binding_id)
            revision = binding.source.revision
            if not force and state.upload_revisions.get(revision_key) == revision:
                continue
            try:
                requires_rebuild, binding_updates = binding.collect_updates()
            except (TypeError, ValueError) as exc:
                diagnostic = f"{binding.binding_id}: {exc}"
                state.errors = tuple(
                    dict.fromkeys((*state.errors, diagnostic))
                )
                state.upload_revisions[revision_key] = revision
                continue
            if requires_rebuild:
                return True, []
            updates.extend(binding_updates)
            state.upload_revisions[revision_key] = revision
            diagnostic_prefix = f"{binding.binding_id}: "
            state.errors = tuple(
                error
                for error in state.errors
                if not error.startswith(diagnostic_prefix)
            )
        return False, updates

    # ==================================================================
    # Private helpers
    # ==================================================================

    def _create_pipeline(self):  # -> RenderPipeline
        """Instantiate the pipeline selected by ``pipeline_class_name``.

        The explicit default name resolves to ``DefaultForwardPipeline``.
        Unknown names are rejected so authored selection is never rewritten.
        The pipeline source file is also registered for hot-reload callbacks.
        """
        import inspect
        from infernux.renderstack.default_forward_pipeline import (
            DefaultForwardPipeline,
        )

        from infernux.renderstack.discovery import discovery_name_conflicts

        conflicts = discovery_name_conflicts().get(self.pipeline_class_name)
        if conflicts:
            raise RuntimeError(
                f"RenderStack pipeline name is ambiguous: '{self.pipeline_class_name}'. "
                f"Declarations: {'; '.join(conflicts)}. Give each provider a unique name."
            )

        if self.pipeline_class_name == self.DEFAULT_PIPELINE_NAME:
            self._unregister_pipeline_reload()
            self._pipeline_source_file = inspect.getsourcefile(DefaultForwardPipeline)
            return DefaultForwardPipeline()

        pipelines = self.discover_pipelines()
        cls = pipelines.get(self.pipeline_class_name)
        if cls is None:
            from infernux.renderstack.discovery import discovery_import_failures

            failures = discovery_import_failures()
            details = "; ".join(
                f"{path}: {message}" for path, message in sorted(failures.items())[:8]
            )
            suffix = f" Import failures: {details}" if details else ""
            raise RuntimeError(
                f"RenderStack pipeline '{self.pipeline_class_name}' is unavailable. "
                f"Available: {sorted(pipelines)}.{suffix}"
            )

        self._pipeline_source_file = inspect.getsourcefile(cls)
        from infernux.engine.reload.owners import owner_for
        owner = owner_for(cls)
        with owner.enter() if owner is not None else nullcontext():
            pipeline = cls()
        # Register watchdog callback for hot-reload
        self._register_pipeline_reload(cls)
        return pipeline

    def _pipeline_key(self, pipeline_name: str) -> str:
        return (
            "__default__"
            if not pipeline_name or pipeline_name == self.DEFAULT_PIPELINE_NAME
            else pipeline_name
        )

    def _save_current_pipeline_params(self) -> None:
        if self._pipeline_param_store is None:
            self._pipeline_param_store = {}
        if self._pipeline is None:
            return
        key = self._pipeline_key(self.pipeline_class_name)
        self._pipeline_param_store[key] = self._encode_pipeline_params(self._pipeline)

    @staticmethod
    def _encode_pipeline_params(pipeline, overrides=None) -> dict:
        from infernux.components.fields import get_raw_field_value, get_serialized_fields
        from infernux.components.value_codec import VALUE_CODECS

        overrides = {} if overrides is None else overrides
        params = {}
        for name, meta in get_serialized_fields(type(pipeline)).items():
            value = overrides[name] if name in overrides else get_raw_field_value(pipeline, name)
            path = f"{pipeline.name}.{name}"
            encoded = VALUE_CODECS.encode(value, path)
            VALUE_CODECS.validate(encoded, meta, path)
            params[name] = encoded
        return params

    def _restore_pipeline_params(self, pipeline) -> None:
        if self._pipeline_param_store is None:
            self._pipeline_param_store = {}
        from infernux.components.fields import get_serialized_fields
        from infernux.components.value_codec import VALUE_CODECS

        key = self._pipeline_key(self.pipeline_class_name)
        saved = self._pipeline_param_store.get(key)
        if not isinstance(saved, dict):
            return

        decoded = {
            name: VALUE_CODECS.decode(
                saved[name],
                meta, f"{pipeline.name}.{name}",
            )
            for name, meta in get_serialized_fields(type(pipeline)).items() if name in saved
        }
        previous_deserializing = getattr(pipeline, "_inf_deserializing", False)
        pipeline._inf_deserializing = True
        try:
            for name, value in decoded.items():
                setattr(pipeline, name, value)
        finally:
            pipeline._inf_deserializing = previous_deserializing
