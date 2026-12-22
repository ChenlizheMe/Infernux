"""Inspector, workspace, and node creation mixin for ParticleGraphEditorPanel."""

from __future__ import annotations

import copy
import os
import uuid
from dataclasses import replace

from infernux.core.asset_reference_types import (
    AssetReferenceCodec,
    asset_type_registry,
    resolve_asset_reference_path,
)
from infernux.core.node_graph import GraphLink
from infernux.debug import Debug
from infernux.engine.i18n import t
from infernux.engine.interaction import (
    GraphElementKind,
    GraphElementRef,
    GraphMutation,
    GraphMutationKind,
)
from infernux.graph.parameters import (
    GraphParameterAuthoringPolicy,
    GraphParameterCollection,
)
from infernux.graph.ramp import AnimationCurve, Gradient
from infernux.graph.registry import PortDirection, PortKind
from infernux.graph.types import (
    AssetReference,
    BUILTIN_MESH_NAMES,
    CoordinateSpace,
    TypeRef,
    ValueType,
    builtin_mesh_name,
    builtin_mesh_reference,
)
from infernux.lib import InxGUIContext
from infernux.particle.asset import (
    EmitterSettings,
    EmitterShapeKind,
    MeshEmissionMode,
    ParticleBurst,
    ParticleEmitterAsset,
    ParticleGraphSchemaError,
    ParticleParameter,
    SdfEmissionMode,
    SimulationSpace,
)
from infernux.particle.data_interface import SdfVolume

from ._inspector_references import (
    _asset_guid_from_path,
    _portable_asset_path_hint,
    _resolve_project_asset_path,
    render_asset_reference_field,
)
from .floating_workspace_panel import (
    render_compact_tab_bar,
    render_workspace_add_header,
)
from .graph_details import GraphDetailContributor
from .inspector_utils import preserve_ui_float_precision, render_color_value_bar
from .node_graph_editor_panel import (
    GraphParameterDetailConfig,
    GraphWorkspaceAddAction,
    GraphWorkspaceDrag,
    GraphWorkspaceEntry,
    GraphWorkspaceSection,
)
from .node_graph_view import NodeCreationEntry
from .theme import ImGuiCol, Theme

_STAGES = (
    "init",
    "update",
    "collision_enter",
    "collision_stay",
    "collision_exit",
    "rendering",
)
_EVENT_VALUE_TYPES = (
    ValueType.BOOL,
    ValueType.I32,
    ValueType.U32,
    ValueType.F32,
    ValueType.VEC2,
    ValueType.VEC3,
    ValueType.VEC4,
    ValueType.COLOR,
)
_PARAMETER_VALUE_TYPES = (
    *_EVENT_VALUE_TYPES,
    ValueType.CURVE,
    ValueType.GRADIENT,
    ValueType.TEXTURE2D,
    ValueType.MESH,
)
_PARAMETER_CREATE_TYPES = (
    ValueType.F32,
    ValueType.VEC2,
    ValueType.VEC3,
    ValueType.VEC4,
    ValueType.COLOR,
    ValueType.BOOL,
    ValueType.I32,
    ValueType.U32,
    ValueType.CURVE,
    ValueType.GRADIENT,
    ValueType.TEXTURE2D,
    ValueType.MESH,
)
_PARAMETER_DRAG_PAYLOAD = "PARTICLE_PARAMETER"
_EVENT_DRAG_PAYLOAD = "PARTICLE_EVENT"


def _mesh_reference_display(reference: AssetReference) -> str:
    builtin = builtin_mesh_name(reference)
    if builtin:
        return f"Built-in {builtin}"
    return os.path.basename(reference.path_hint) if reference.path_hint else t("igui.none")


def _builtin_mesh_picker_items(query: str) -> list[tuple[str, dict[str, str]]]:
    filter_text = str(query).strip().lower()
    return [
        (
            f"Built-in/{name}",
            {
                "asset_type": "Mesh",
                "builtin": name,
                "guid": "",
                "path_hint": "",
            },
        )
        for name in BUILTIN_MESH_NAMES
        if not filter_text or filter_text in name.lower() or filter_text in "built-in"
    ]


def _particle_reference_value(
    asset_type: str,
    reference: AssetReference,
) -> dict[str, str]:
    builtin = builtin_mesh_name(reference) if asset_type == "Mesh" else ""
    return {
        "asset_type": asset_type,
        "builtin": builtin,
        "guid": "" if builtin else reference.guid,
        "path_hint": "" if builtin else reference.path_hint,
    }


def _particle_asset_reference(asset_type: str, value) -> AssetReference:
    """Convert the shared editor reference into the particle AOT ABI value."""

    descriptor = asset_type_registry.require(asset_type)
    error = descriptor.incompatibility(value)
    if error:
        raise ValueError(error)
    payload = AssetReferenceCodec.normalize(descriptor.type_id, value)
    if payload["builtin"]:
        if descriptor.type_id != "Mesh":
            raise ValueError(f"{descriptor.display_name} does not support built-in values")
        return builtin_mesh_reference(payload["builtin"])
    path = resolve_asset_reference_path(descriptor.type_id, payload)
    guid = payload["guid"] or _asset_guid_from_path(path)
    if not guid:
        raise ValueError(
            f"{descriptor.display_name} must be a registered project asset"
        )
    return AssetReference(guid, _portable_asset_path_hint(path))


def _event_field_default(value_type: ValueType):
    if value_type is ValueType.CURVE:
        return AnimationCurve.ease_in_out(0.0, 0.0, 1.0, 1.0).to_dict()
    if value_type is ValueType.GRADIENT:
        return Gradient().to_dict()
    if value_type in {ValueType.TEXTURE2D, ValueType.MESH}:
        return AssetReference().to_dict()
    if value_type is ValueType.BOOL:
        return False
    if value_type in {ValueType.I32, ValueType.U32}:
        return 0
    if value_type is ValueType.F32:
        return 0.0
    size = {
        ValueType.VEC2: 2,
        ValueType.VEC3: 3,
        ValueType.VEC4: 4,
        ValueType.COLOR: 4,
        ValueType.MAT3: 9,
        ValueType.MAT4: 16,
    }[value_type]
    return [0.0] * size


_PARTICLE_PARAMETER_POLICY = GraphParameterAuthoringPolicy(
    ParticleParameter,
    _PARAMETER_VALUE_TYPES,
    _event_field_default,
    writable_types=frozenset(_EVENT_VALUE_TYPES),
    allowed_spaces={
        ValueType.VEC3: (CoordinateSpace.NONE, CoordinateSpace.WORLD),
    },
)


def _record_scalar_node_property_semantics(
    ctx: InxGUIContext,
    *,
    node_uid: str,
    key: str,
    label: str,
    value_type: ValueType,
    value,
) -> None:
    if not bool(getattr(ctx, "semantic_capture_enabled", True)):
        return
    semantic_id = f"particle_graph.node.{node_uid}.property.{key}"
    if value_type is ValueType.BOOL:
        ctx.record_semantic_item(
            "checkbox", label, True, semantic_id, bool_value=bool(value)
        )
    elif value_type in {ValueType.I32, ValueType.U32, ValueType.F32}:
        kind = "drag_float" if value_type is ValueType.F32 else "int_input"
        ctx.record_semantic_item(
            kind, label, True, semantic_id, numeric_value=float(value)
        )
    elif value_type is ValueType.STRING:
        kind = "combo" if key in {"sort", "uv_mode", "alignment"} else "text_input"
        ctx.record_semantic_item(
            kind, label, True, semantic_id, string_value=str(value)
        )


def _node_property_is_visible(node, key: str) -> bool:
    if key == "alignment_axis":
        return str(node.data.get("alignment", "camera_plane")) == "axis"
    return True



class ParticleGraphEditorInspectorMixin:
    def _on_node_graph_selection_accepted(
        self,
        node_ids: tuple[str, ...],
        _link_id: str,
    ) -> None:
        node_uid = node_ids[-1] if node_ids else ""
        if self._model is not None and node_uid:
            stage = self._model.stage_for_uid(node_uid)
            if stage:
                self._select_stage(stage)

    def _on_canvas_drop(self, payload_type, payload, x: float, y: float) -> None:
        payload_type = str(payload_type)
        if not isinstance(payload, str):
            return
        try:
            if payload_type == _PARAMETER_DRAG_PAYLOAD:
                self.add_authoring_parameter_node(payload, float(x), float(y))
            elif payload_type == _EVENT_DRAG_PAYLOAD:
                self.add_authoring_event_flow(payload, float(x), float(y))
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            Debug.log_warning(f"Particle workspace drop rejected: {exc}")

    def _on_node_creation_requested(self, request: dict) -> None:
        if self._model is None:
            return
        stage = self._model.stage_for_uid(str(request.get("source_node", "")))
        if not stage:
            stage = self._model.stage_nearest_y(float(request.get("gy", 0.0)))
        self._stage = stage
        self._model.set_authoring_stage(stage)
        self._model.prepare_node_creation(stage)

    def _node_creation_entries(self, request: dict):
        if self._model is None:
            return ()
        entries = []
        collision_roots = {
            "particle.root.collision_enter",
            "particle.root.collision_stay",
            "particle.root.collision_exit",
        }
        for definition in self._model.registered_types():
            if definition.type_id in self._HIDDEN_INTERNAL_RESOURCE_NODE_TYPES:
                continue
            if request.get("source_node") and self._view._compatible_pin_for_type(
                definition, request
            ) is None:
                continue
            enabled, reason = self._model.node_creation_state(definition.type_id)
            label = definition.label
            if not enabled and definition.type_id in collision_roots:
                label = f"{label} ({t('particle_graph_editor.unavailable')})"
            entries.append(
                NodeCreationEntry(
                    key=definition.type_id,
                    label=label,
                    category=(
                        t("particle_graph_editor.collision_lifecycle")
                        if definition.type_id in collision_roots
                        else definition.category_label
                        or definition.type_id.split(".", 1)[0].upper()
                    ),
                    type_id=definition.type_id,
                    enabled=enabled,
                    disabled_reason=reason,
                )
            )
        return entries

    def _on_node_add(self, type_id: str, x: float, y: float):
        if self._model is None or self._model.get_type(type_id) is None:
            return
        before = self._model.capture_authoring_state()
        try:
            node = self._model.add_node(type_id, x, y)
        except ValueError as exc:
            Debug.log_warning(f"Particle Graph node creation rejected: {exc}")
            return
        self._stage = self._model.stage_for_uid(node.uid) or self._stage
        node_uid = node.uid
        selected = self._graph_element_from_view(GraphElementKind.NODE, node_uid)
        if not self._commit_node_graph_change(
            "Add Particle Graph node",
            before,
            selection_after=(selected,),
        ):
            return None
        return self._model.find_node(node_uid) if self._model is not None else None

    def _on_node_data_changed(self, node_uid: str, key: str, old_value, new_value) -> None:
        if self._model is None:
            return
        node = self._model.find_node(node_uid)
        if node is None or old_value == new_value:
            return
        rebuilt = self._model.rebuild_node(node.uid, {key: new_value})
        selected = self._graph_element_from_view(GraphElementKind.NODE, node.uid)
        self._commit_node_graph_change(
            f"Edit Particle Graph {key}",
            rebuilt.before,
            merge_key=f"particle_node:{selected.stable_id}:{key}",
            selection_after=(selected,),
        )
        if rebuilt.removed_link_ids:
            Debug.log_warning(
                "Particle Graph disconnected "
                f"{len(rebuilt.removed_link_ids)} incompatible link(s) "
                "after the node definition changed"
            )

    def _on_nodes_deleted(self, node_uids) -> None:
        if self._model is None:
            return
        before = self._model.capture_authoring_state()
        changed = False
        for uid in node_uids:
            changed = self._model.remove_node(uid) or changed
        if changed:
            selected = set(self._graph_selection.selected_ids(GraphElementKind.NODE))
            deleted = {
                self._particle_element_id(self._selected_emitter().stable_id, str(uid))
                for uid in node_uids
            }
            self._commit_node_graph_change(
                "Delete Particle Graph node" if len(node_uids) == 1 else "Delete Particle Graph nodes",
                before,
                selection_after=() if selected & deleted else None,
            )

    def _on_link_created(self, src_node, src_pin, dst_node, dst_pin) -> GraphLink | None:
        if self._model is None:
            return
        before = self._model.capture_authoring_state()
        created = self._model.add_link(src_node, src_pin, dst_node, dst_pin)
        if created is not None:
            if self._commit_node_graph_change(
                "Connect Particle Graph nodes",
                before,
            ):
                return self._model.find_link(created.uid)
        return None

    def _on_link_deleted(self, link_uid: str) -> None:
        if self._model is None:
            return
        before = self._model.capture_authoring_state()
        if self._model.remove_link(link_uid):
            self._commit_node_graph_change(
                "Disconnect Particle Graph nodes",
                before,
            )

    def _on_link_replaced(
        self, link_uid: str, src_node: str, src_pin: str, dst_node: str, dst_pin: str
    ) -> GraphLink | None:
        if self._model is None:
            return
        before = self._model.capture_authoring_state()
        created = self._model.replace_link(
            link_uid, src_node, src_pin, dst_node, dst_pin
        )
        if created is not None:
            if self._commit_node_graph_change(
                "Replace Particle Graph connection",
                before,
            ):
                return self._model.find_link(created.uid)
        return None

    def _node_graph_drag_description(self, _stable_id: str) -> str:
        return "Move Particle Graph node"

    def _node_graph_drag_merge_key(self, _stable_id: str) -> str:
        return "particle_node:selection:position"

    def _add_emitter(self) -> None:
        names = {emitter.name for emitter in self._asset.emitters}
        index = len(self._asset.emitters) + 1
        name = f"Emitter {index}"
        while name in names:
            index += 1
            name = f"Emitter {index}"
        self.add_authoring_emitter(name)

    def _remove_selected_emitter(self) -> None:
        if len(self._asset.emitters) <= 1:
            return
        self.remove_authoring_emitter(self._selected_emitter().stable_id)

    def _update_emitter(self, emitter: ParticleEmitterAsset, description: str) -> None:
        current = self._selected_emitter()
        if emitter == current:
            return
        if emitter.stable_id != current.stable_id:
            raise ValueError("Particle emitter update cannot change stable identity")
        if emitter == replace(current, name=emitter.name):
            before_payload = {"name": current.name}
            after_payload = {"name": emitter.name}
        elif emitter == replace(current, settings=emitter.settings):
            before_payload = {"settings": current.settings.to_dict()}
            after_payload = {"settings": emitter.settings.to_dict()}
        else:
            raise RuntimeError("Particle emitter update must target one authoring field group")
        self._execute_graph_mutations(
            description,
            (
                GraphMutation(
                    GraphMutationKind.UPDATE,
                    GraphElementRef(GraphElementKind.EMITTER, emitter.stable_id),
                    before=before_payload,
                    after=after_payload,
                ),
            ),
            merge_key=f"particle_emitter:{emitter.stable_id}:{next(iter(after_payload))}",
        )

    def _update_settings(self, settings: EmitterSettings) -> None:
        emitter = self._selected_emitter()
        self._update_emitter(replace(emitter, settings=settings), "Edit emitter settings")
        if self._model is not None:
            self._model.set_collision_enabled(settings.collision_enabled)

    def _initial_size(self):
        return (1120, 700)

    def _empty_state_drop_types(self):
        return ["PARTICLE_GRAPH_FILE"]

    def _on_empty_state_drop(self, payload_type, payload):
        if payload_type == "PARTICLE_GRAPH_FILE" and payload:
            from infernux.engine.interaction import DocumentKind

            self.request_document_resource_open(DocumentKind.PARTICLE_GRAPH, payload)

    def save_state(self) -> dict:
        return super().save_state()

    def load_state(self, data: dict) -> None:
        super().load_state(data)
        self._emitter_index = min(
            max(0, self._emitter_index), len(self._asset.emitters) - 1
        )
        valid_stages = set(_STAGES) | {
            f"event.{flow.stable_id}" for flow in self._selected_emitter().event_flows
        }
        if self._stage not in valid_stages:
            raise ValueError(f"invalid Particle Graph stage View State: {self._stage}")
        self._workspace_tab_index = max(0, min(self._workspace_tab_index, 3))
        self._bind_stage()
        self._graph_selection.refresh()

    def _record_document_semantics(self, ctx: InxGUIContext) -> None:
        if not bool(getattr(ctx, "semantic_capture_enabled", True)):
            return
        document = self._particle_document()
        document_title = document.title if document is not None else self._asset.name
        ctx.record_semantic_item(
            "status", document_title, False, "particle_graph.document.name",
            string_value=document_title,
        )
        ctx.record_semantic_item(
            "status", "Particle Graph Asset Path", False, "particle_graph.document.path",
            string_value=self._file_path,
        )
        ctx.record_semantic_item(
            "status", "Unsaved Changes", False, "particle_graph.document.dirty",
            bool_value=self._document_is_dirty(),
        )
        ctx.record_semantic_item(
            "status",
            "Draft Compile Error",
            False,
            "particle_graph.document.compile_error",
            string_value=self._draft_compile_error,
        )

    @staticmethod
    def _render_event_field_default(
        ctx: InxGUIContext, field_index: int, value_type: ValueType, value
    ):
        label = t("particle_graph_editor.event_default")
        suffix = f"##particle_event_field_{field_index}_default"
        if value_type is ValueType.BOOL:
            return bool(ctx.checkbox(f"{label}{suffix}", bool(value)))
        if value_type is ValueType.I32:
            return int(ctx.input_int(f"{label}{suffix}", int(value)))
        if value_type is ValueType.U32:
            return max(0, int(ctx.input_uint(f"{label}{suffix}", int(value))))
        if value_type is ValueType.F32:
            return float(ctx.drag_float(f"{label}{suffix}", float(value), 0.05, -1.0e7, 1.0e7))
        if value_type is ValueType.COLOR:
            ctx.label(label)
            return render_color_value_bar(
                ctx,
                suffix,
                value,
                allow_hdr=True,
                default_hdr_enabled=True,
            )
        return [
            float(
                ctx.drag_float(
                    f"{label} {axis}##particle_event_field_{field_index}_default_{axis}",
                    float(component),
                    0.05,
                    -1.0e7,
                    1.0e7,
                )
            )
            for axis, component in zip("XYZW", value)
        ]

    def _add_default_event_type(self) -> None:
        existing = {item.name for item in self._asset.event_types}
        index = len(existing) + 1
        name = "Event" if "Event" not in existing else f"Event {index}"
        while name in existing:
            index += 1
            name = f"Event {index}"
        created = self.add_event_type(name, 32, [])
        self._select_event_type(created["stable_id"], focus_name=True)

    def _node_graph_workspace_add(
        self, section_id: str, action_id: str
    ) -> bool:
        if section_id == "particle_emitter" and action_id == "default":
            self._add_emitter()
            return True
        if section_id == "particle_event_type" and action_id == "default":
            self._add_default_event_type()
            return True
        if section_id == "particle_parameter":
            value_type = ValueType(action_id)
            if value_type not in _PARAMETER_CREATE_TYPES:
                raise ValueError(
                    f"Unsupported Particle parameter type: {action_id!r}"
                )
            self.add_authoring_parameter(
                self._next_parameter_name(value_type), value_type.value
            )
            return True
        return super()._node_graph_workspace_add(section_id, action_id)

    def _node_graph_workspace_rename(
        self, element: GraphElementRef, name: str
    ) -> bool:
        name = str(name).strip()
        if not name:
            return False
        if element.kind is GraphElementKind.PARAMETER:
            self.update_authoring_parameter(element.stable_id, {"name": name})
            return True
        if element.kind is GraphElementKind.EVENT_TYPE:
            event_type = next(
                (
                    item
                    for item in self._asset.event_types
                    if item.stable_id == element.stable_id
                ),
                None,
            )
            if event_type is None:
                raise KeyError(f"Particle event type not found: {element.stable_id!r}")
            self.update_event_type(
                element.stable_id,
                name,
                event_type.queue_capacity,
                [field.to_dict() for field in event_type.fields],
            )
            return True
        if element.kind is GraphElementKind.EMITTER:
            index = self._emitter_index_for_id(element.stable_id)
            if index != self._emitter_index:
                self._select_emitter(index)
            self._update_emitter(
                replace(self._selected_emitter(), name=name),
                "Rename particle emitter",
            )
            return True
        return super()._node_graph_workspace_rename(element, name)

    def _node_graph_workspace_delete(self, element: GraphElementRef) -> bool:
        if element.kind is GraphElementKind.PARAMETER:
            self.remove_authoring_parameter(element.stable_id)
            return True
        if element.kind is GraphElementKind.EVENT_TYPE:
            self.remove_event_type(element.stable_id)
            return True
        if element.kind is GraphElementKind.EMITTER:
            self.remove_authoring_emitter(element.stable_id)
            return True
        return super()._node_graph_workspace_delete(element)

    def _render_event_page(self, ctx: InxGUIContext) -> None:
        entries = tuple(
            GraphWorkspaceEntry(
                GraphElementRef(GraphElementKind.EVENT_TYPE, event_type.stable_id),
                event_type.name,
                str(event_type.queue_capacity),
                Theme.GRAPH_EVENT_DOT,
                semantic_kind="particle_event_type",
                semantic_id=(
                    f"particle_graph.event_type.{event_type.stable_id}"
                ),
                semantic_numeric_value=float(event_type.queue_capacity),
                can_rename=True,
                can_delete=True,
                drag=GraphWorkspaceDrag(
                    _EVENT_DRAG_PAYLOAD,
                    event_type.stable_id,
                    event_type.name,
                ),
            )
            for event_type in self._asset.event_types
        )
        self._render_graph_workspace_section(
            ctx,
            GraphWorkspaceSection(
                t("particle_graph_editor.event_types"),
                "particle_event_type",
                entries,
                add_actions=(GraphWorkspaceAddAction("default", "Event"),),
                add_semantic_id="particle_graph.workspace.events.add",
                rename_label=t("particle_graph_editor.rename"),
                delete_label=t("particle_graph_editor.delete"),
            ),
        )

    def _next_parameter_name(self, value_type: ValueType) -> str:
        base = t(f"particle_graph_editor.type_{value_type.value}")
        existing = {parameter.name for parameter in self._asset.parameters}
        if base not in existing:
            return base
        index = 2
        while f"{base} {index}" in existing:
            index += 1
        return f"{base} {index}"

    def _render_parameter_page(self, ctx: InxGUIContext) -> None:
        entries = tuple(
            GraphWorkspaceEntry(
                GraphElementRef(GraphElementKind.PARAMETER, parameter.stable_id),
                parameter.name,
                t(
                    f"particle_graph_editor.type_{parameter.value_type.value_type.value}"
                ),
                Theme.pin_color(parameter.value_type.value_type),
                semantic_kind="particle_parameter",
                semantic_id=f"particle_graph.parameter.{parameter.stable_id}",
                semantic_string_value=parameter.value_type.value_type.value,
                can_rename=True,
                can_delete=True,
                drag=GraphWorkspaceDrag(
                    _PARAMETER_DRAG_PAYLOAD,
                    parameter.stable_id,
                    parameter.name,
                ),
            )
            for parameter in self._asset.parameters
        )
        self._render_graph_workspace_section(
            ctx,
            GraphWorkspaceSection(
                t("particle_graph_editor.parameters"),
                "particle_parameter",
                entries,
                add_actions=tuple(
                    GraphWorkspaceAddAction(
                        value_type.value,
                        t(f"particle_graph_editor.type_{value_type.value}"),
                    )
                    for value_type in _PARAMETER_CREATE_TYPES
                ),
                add_semantic_id="particle_graph.workspace.parameters.add",
                rename_label=t("particle_graph_editor.rename_parameter"),
                delete_label=t("particle_graph_editor.remove_parameter"),
            ),
        )

    def _render_emitter_page(self, ctx: InxGUIContext) -> None:
        entries = tuple(
            GraphWorkspaceEntry(
                GraphElementRef(GraphElementKind.EMITTER, emitter.stable_id),
                emitter.name,
                dot_color=Theme.SUCCESS_TEXT,
                semantic_kind="particle_emitter",
                semantic_id=f"particle_graph.emitter.{index}",
                selected=index == self._emitter_index,
                can_rename=True,
                can_delete=len(self._asset.emitters) > 1,
            )
            for index, emitter in enumerate(self._asset.emitters)
        )
        self._render_graph_workspace_section(
            ctx,
            GraphWorkspaceSection(
                t("particle_graph_editor.emitters"),
                "particle_emitter",
                entries,
                add_actions=(GraphWorkspaceAddAction("default", "Emitter"),),
                add_semantic_id="particle_graph.workspace.emitters.add",
                rename_label=t("particle_graph_editor.rename"),
                delete_label=t("particle_graph_editor.delete"),
            ),
        )

    def _render_emitter_list(self, ctx: InxGUIContext) -> None:
        tabs = (
            (t("particle_graph_editor.emitters"), "emitters"),
            (t("particle_graph_editor.parameters"), "parameters"),
            (t("particle_graph_editor.events"), "events"),
        )
        previous_tab = self._workspace_tab_index
        self._workspace_tab_index = render_compact_tab_bar(
            ctx,
            "particle_graph_workspace",
            tabs,
            self._workspace_tab_index,
            semantic_prefix="particle_graph.workspace",
        )
        if self._workspace_tab_index != previous_tab:
            self.publish_child_context(
                self.current_child_context_id(),
                reason="particle_graph_workspace_tab",
                record_history=True,
            )
        if self._workspace_tab_index == 0:
            self._render_emitter_page(ctx)
        elif self._workspace_tab_index == 1:
            self._render_parameter_page(ctx)
        else:
            self._render_event_page(ctx)

    def current_child_context_id(self) -> str:
        pages = ("emitters", "parameters", "events")
        index = max(0, min(int(self._workspace_tab_index), len(pages) - 1))
        return f"particle_graph.workspace.{pages[index]}"

    def restore_child_context(self, context_id: str) -> bool:
        context_id = str(context_id or "")
        if not context_id:
            return True
        pages = {
            "particle_graph.workspace.emitters": 0,
            "particle_graph.workspace.parameters": 1,
            "particle_graph.workspace.events": 2,
        }
        index = pages.get(context_id)
        if index is None:
            return False
        self._workspace_tab_index = index
        return True

    def _node_graph_parameter_policy(self):
        return _PARTICLE_PARAMETER_POLICY

    def _node_graph_parameter_collection(self):
        return GraphParameterCollection(self._asset.parameters)

    def _node_graph_parameter_detail_config(self) -> GraphParameterDetailConfig:
        return GraphParameterDetailConfig(
            title=t("particle_graph_editor.parameter_settings"),
            name_label=t("particle_graph_editor.name"),
            type_label=t("particle_graph_editor.parameter_type"),
            space_label=t("particle_graph_editor.parameter_space"),
            default_label=t("particle_graph_editor.parameter_default"),
            exposed_label=t("particle_graph_editor.parameter_exposed"),
            writable_label=t("particle_graph_editor.parameter_writable"),
            tooltip_label=t("particle_graph_editor.parameter_tooltip"),
            hdr_label=t("particle_graph_editor.parameter_hdr"),
            semantic_prefix="particle_graph.parameter",
            value_type_label=lambda kind: t(
                f"particle_graph_editor.type_{kind.value}"
            ),
            coordinate_space_label=lambda space: t(
                "particle_graph_editor.space_world"
                if space is CoordinateSpace.WORLD
                else "particle_graph_editor.space_none"
            ),
        )

    def _node_graph_commit_parameter_changes(
        self,
        stable_id: str,
        changes: dict,
    ) -> bool:
        self.update_authoring_parameter(stable_id, changes)
        return True

    def _render_node_graph_parameter_default(
        self,
        ctx: InxGUIContext,
        parameter: ParticleParameter,
        value_type: ValueType,
        value,
        *,
        label: str,
        semantic_prefix: str,
        allow_hdr: bool | None = None,
    ):
        if value_type in {ValueType.TEXTURE2D, ValueType.MESH}:
            default = value
            kind = value_type
            reference = AssetReference.from_dict(default)
            selected_references: list[AssetReference] = []
            is_mesh = kind is ValueType.MESH
            asset_type = "Mesh" if is_mesh else "Texture"
            descriptor = asset_type_registry.require(asset_type)

            def _select_resource(value):
                try:
                    selected_references.append(
                        _particle_asset_reference(asset_type, value)
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    Debug.log_error(
                        f"Particle {kind.value} parameter assignment rejected: {exc}"
                    )

            ping_path = str(reference.path_hint or "").strip()
            if ping_path:
                ping_path = _resolve_project_asset_path(ping_path)
            render_asset_reference_field(
                ctx,
                f"particle_parameter_default_{kind.value}",
                _mesh_reference_display(reference)
                if is_mesh
                else os.path.basename(reference.path_hint)
                if reference.path_hint
                else t("igui.none"),
                descriptor.display_name,
                asset_type=descriptor.type_id,
                accept_drag_type=descriptor.drag_types,
                on_assign=_select_resource,
                additional_asset_items=_builtin_mesh_picker_items if is_mesh else None,
                on_clear=lambda: selected_references.append(AssetReference()),
                ping_path=ping_path or None,
                has_value=bool(reference.guid or reference.path_hint or builtin_mesh_name(reference)),
                reference_value=_particle_reference_value(asset_type, reference),
                semantic_id=semantic_prefix,
            )
            return (
                selected_references[-1].to_dict()
                if selected_references
                else reference.to_dict()
            )
        if value_type is ValueType.CURVE:
            return self._render_curve_property(
                ctx,
                f"parameter_{parameter.stable_id}",
                "default",
                value,
                semantic_prefix=semantic_prefix,
            )
        if value_type is ValueType.GRADIENT:
            return self._render_gradient_property(
                ctx,
                f"parameter_{parameter.stable_id}",
                "default",
                value,
                semantic_prefix=semantic_prefix,
            )
        return super()._render_node_graph_parameter_default(
            ctx,
            parameter,
            value_type,
            value,
            label=label,
            semantic_prefix=semantic_prefix,
            allow_hdr=allow_hdr,
        )

    def _render_event_type_properties(self, ctx: InxGUIContext) -> None:
        event_type = next(
            (
                item
                for item in self._asset.event_types
                if item.stable_id == self._selected_event_type_id
            ),
            None,
        )
        if event_type is None:
            self._graph_selection.clear(
                reason="particle_graph_drop_missing_event_type",
                record_history=False,
            )
            return

        ctx.label(t("particle_graph_editor.edit_event_type_title"))
        ctx.separator()
        if self._focus_detail_name == "event_type":
            ctx.set_keyboard_focus_here()
            self._focus_detail_name = ""
        name = ctx.text_input(
            f"{t('particle_graph_editor.event_name')}##particle_event_detail_name",
            event_type.name,
            128,
        ).strip()
        capacity = min(
            64,
            max(
                1,
            int(
                ctx.input_uint(
                    f"{t('particle_graph_editor.event_capacity')}##particle_event_detail_capacity",
                    event_type.queue_capacity,
                )
            ),
            ),
        )
        fields = [
            {
                "stable_id": field.stable_id,
                "name": field.name,
                "value_type": field.value_type.value_type,
                "default": copy.deepcopy(field.default),
            }
            for field in event_type.fields
        ]

        def _add_field() -> None:
            fields.append(
                {
                    "stable_id": uuid.uuid4().hex,
                    "name": f"Value {len(fields) + 1}",
                    "value_type": ValueType.F32,
                    "default": 0.0,
                }
            )

        render_workspace_add_header(
            ctx,
            t("particle_graph_editor.event_payload"),
            "##particle_event_detail_field_add",
            on_add=_add_field,
        )
        remove_index = -1
        for index, field in enumerate(fields):
            ctx.label(f"{t('particle_graph_editor.event_field')} {index + 1}")
            field["name"] = ctx.text_input(
                f"{t('particle_graph_editor.event_field_name')}##particle_event_detail_field_{index}_name",
                str(field["name"]),
                128,
            ).strip()
            current_type = field["value_type"]
            type_index = ctx.combo(
                f"{t('particle_graph_editor.event_field_type')}##particle_event_detail_field_{index}_type",
                _EVENT_VALUE_TYPES.index(current_type),
                [
                    t(f"particle_graph_editor.event_type_{value.value}")
                    for value in _EVENT_VALUE_TYPES
                ],
                -1,
            )
            selected_type = _EVENT_VALUE_TYPES[
                max(0, min(type_index, len(_EVENT_VALUE_TYPES) - 1))
            ]
            if selected_type is not current_type:
                field["value_type"] = selected_type
                field["default"] = _event_field_default(selected_type)
            field["default"] = self._render_event_field_default(
                ctx, index, selected_type, field["default"]
            )
            if ctx.button(
                f"{t('particle_graph_editor.remove_event_field')}##particle_event_detail_field_{index}_remove"
            ):
                remove_index = index
            ctx.separator()
        if remove_index >= 0:
            del fields[remove_index]

        encoded_fields = [
            {
                "stable_id": str(field["stable_id"]),
                "name": str(field["name"]),
                "type": TypeRef(field["value_type"]).to_dict(),
                "default": copy.deepcopy(field["default"]),
            }
            for field in fields
        ]
        current_fields = [field.to_dict() for field in event_type.fields]
        if (
            name
            and (
                name != event_type.name
                or capacity != event_type.queue_capacity
                or encoded_fields != current_fields
            )
        ):
            try:
                self.update_event_type(
                    event_type.stable_id, name, capacity, encoded_fields
                )
            except (ParticleGraphSchemaError, TypeError, ValueError) as exc:
                Debug.log_warning(f"Particle event edit rejected: {exc}")

    def _render_emitter_settings(self, ctx: InxGUIContext) -> None:
        ctx.label(t("particle_graph_editor.emitter_settings"))
        ctx.separator()
        emitter = self._selected_emitter()
        if self._focus_detail_name == "emitter":
            ctx.set_keyboard_focus_here()
            self._focus_detail_name = ""
        name = ctx.text_input(
            f"{t('particle_graph_editor.name')}##particle_emitter_name", emitter.name, 128
        ).strip()
        if name and name != emitter.name:
            self._update_emitter(replace(emitter, name=name), "Rename particle emitter")
            emitter = self._selected_emitter()

        settings = emitter.settings
        values = {}
        values["capacity"] = max(
            1,
            int(
                ctx.input_int(
                    f"{t('particle_graph_editor.capacity')}##particle_capacity",
                    settings.capacity,
                )
            ),
        )
        spaces = list(SimulationSpace)
        space_index = spaces.index(settings.simulation_space)
        space_index = ctx.combo(
            f"{t('particle_graph_editor.simulation_space')}##particle_space",
            space_index,
            [t(f"particle_graph_editor.space_{item.value}") for item in spaces],
            -1,
        )
        values["simulation_space"] = spaces[max(0, min(space_index, len(spaces) - 1))]
        values["seed"] = max(
            0,
            int(
                ctx.input_uint(
                    f"{t('particle_graph_editor.seed')}##particle_seed", settings.seed
                )
            ),
        )
        values["spawn_rate"] = max(
            0.0,
            float(
                ctx.drag_float(
                    f"{t('particle_graph_editor.spawn_rate')}##particle_spawn_rate",
                    settings.spawn_rate,
                    0.1,
                    0.0,
                    1.0e7,
                )
            ),
        )
        values["spawn_rate_over_distance"] = max(
            0.0,
            float(
                ctx.drag_float(
                    f"{t('particle_graph_editor.spawn_rate_over_distance')}##particle_spawn_rate_over_distance",
                    settings.spawn_rate_over_distance,
                    0.1,
                    0.0,
                    1.0e7,
                )
            ),
        )
        values["duration"] = max(
            0.001,
            float(
                ctx.drag_float(
                    f"{t('particle_graph_editor.duration')}##particle_duration",
                    settings.duration,
                    0.05,
                    0.001,
                    1.0e7,
                )
            ),
        )
        values["loop"] = bool(
            ctx.checkbox(
                f"{t('particle_graph_editor.loop')}##particle_loop",
                settings.loop,
            )
        )
        values["start_delay"] = max(
            0.0,
            float(
                ctx.drag_float(
                    f"{t('particle_graph_editor.start_delay')}##particle_start_delay",
                    settings.start_delay,
                    0.05,
                    0.0,
                    1.0e7,
                )
            ),
        )
        values["collision_enabled"] = bool(
            ctx.checkbox(
                f"{t('particle_graph_editor.collision')}##particle_collision_enabled",
                settings.collision_enabled,
            )
        )
        if values["collision_enabled"]:
            values["collision_layer_mask"] = self._render_collision_layer_mask(
                ctx, settings.collision_layer_mask
            )
            values["collision_include_triggers"] = bool(
                ctx.checkbox(
                    f"{t('particle_graph_editor.include_triggers')}##particle_collision_include_triggers",
                    settings.collision_include_triggers,
                )
            )
            values["collision_bounce_scale"] = max(
                0.0,
                float(
                    ctx.drag_float(
                        f"{t('particle_graph_editor.bounce_scale')}##particle_collision_bounce_scale",
                        settings.collision_bounce_scale,
                        0.01,
                        0.0,
                        100.0,
                    )
                ),
            )
            values["collision_friction_scale"] = max(
                0.0,
                float(
                    ctx.drag_float(
                        f"{t('particle_graph_editor.friction_scale')}##particle_collision_friction_scale",
                        settings.collision_friction_scale,
                        0.01,
                        0.0,
                        100.0,
                    )
                ),
            )

        ctx.separator()
        ctx.label(t("particle_graph_editor.emission_shape"))
        shape = settings.shape
        shape_kinds = [
            item
            for item in EmitterShapeKind
            if item is not EmitterShapeKind.SDF
            or shape.kind is EmitterShapeKind.SDF
        ]
        kind_index = ctx.combo(
            f"{t('particle_graph_editor.shape')}##particle_shape",
            shape_kinds.index(shape.kind),
            [t(f"particle_graph_editor.shape_{item.value}") for item in shape_kinds],
            -1,
        )
        requested_kind = shape_kinds[max(0, min(kind_index, len(shape_kinds) - 1))]
        sdf_interfaces = tuple(
            interface
            for interface in self._selected_emitter().data_interfaces
            if isinstance(interface, SdfVolume)
        )
        kind = requested_kind
        if requested_kind is EmitterShapeKind.SDF and not sdf_interfaces:
            ctx.label(t("particle_graph_editor.sdf_shape_requires_interface"))
            kind = shape.kind
        shape_spaces = [CoordinateSpace.EMITTER_LOCAL, CoordinateSpace.WORLD]
        shape_space = shape.space
        if kind is not EmitterShapeKind.SDF:
            shape_space_index = ctx.combo(
                f"{t('particle_graph_editor.shape_space')}##particle_shape_space",
                shape_spaces.index(shape.space),
                [t(f"particle_graph_editor.shape_space_{item.value}") for item in shape_spaces],
                -1,
            )
            shape_space = shape_spaces[max(0, min(shape_space_index, len(shape_spaces) - 1))]
        radius = shape.radius
        angle = shape.angle_degrees
        dimensions = shape.dimensions
        mesh = shape.mesh if kind is EmitterShapeKind.MESH else AssetReference()
        mesh_mode = shape.mesh_mode
        sdf_interface = shape.sdf_interface if kind is EmitterShapeKind.SDF else ""
        sdf_mode = shape.sdf_mode
        if kind in {EmitterShapeKind.SPHERE, EmitterShapeKind.CONE}:
            radius = max(
                0.0,
                float(ctx.drag_float(f"{t('particle_graph_editor.radius')}##particle_shape_radius", shape.radius, 0.05, 0.0, 1.0e7)),
            )
        if kind is EmitterShapeKind.CONE:
            angle = min(
                180.0,
                max(0.0, float(ctx.drag_float(f"{t('particle_graph_editor.angle')}##particle_shape_angle", shape.angle_degrees, 0.2, 0.0, 180.0))),
            )
        if kind is EmitterShapeKind.BOX:
            dimensions = tuple(
                max(0.0, float(ctx.drag_float(f"{t('particle_graph_editor.size')} {axis}##particle_shape_{axis}", value, 0.05, 0.0, 1.0e7)))
                for axis, value in zip("XYZ", shape.dimensions)
            )
        if kind is EmitterShapeKind.MESH:
            selected_meshes: list[AssetReference] = []
            descriptor = asset_type_registry.require("Mesh")

            def _select_mesh(value):
                try:
                    selected_meshes.append(_particle_asset_reference("Mesh", value))
                except (KeyError, TypeError, ValueError) as exc:
                    Debug.log_error(f"Particle emitter shape assignment rejected: {exc}")

            _mesh_ping = str(mesh.path_hint or "").strip()
            if _mesh_ping:
                _mesh_ping = _resolve_project_asset_path(_mesh_ping)
            render_asset_reference_field(
                ctx,
                "particle_emitter_shape_mesh",
                _mesh_reference_display(mesh),
                descriptor.display_name,
                asset_type=descriptor.type_id,
                accept_drag_type=descriptor.drag_types,
                on_assign=_select_mesh,
                additional_asset_items=_builtin_mesh_picker_items,
                on_clear=lambda: selected_meshes.append(AssetReference()),
                ping_path=_mesh_ping or None,
                has_value=bool(mesh.guid or mesh.path_hint or builtin_mesh_name(mesh)),
                reference_value=_particle_reference_value("Mesh", mesh),
                semantic_id="particle_graph.emitter.shape.mesh",
            )
            if selected_meshes:
                mesh = selected_meshes[-1]
            mesh_modes = list(MeshEmissionMode)
            mesh_mode_index = ctx.combo(
                f"{t('particle_graph_editor.mesh_sampling')}##particle_shape_mesh_mode",
                mesh_modes.index(mesh_mode),
                [t(f"particle_graph_editor.mesh_sampling_{item.value}") for item in mesh_modes],
                -1,
            )
            mesh_mode = mesh_modes[
                max(0, min(mesh_mode_index, len(mesh_modes) - 1))
            ]
        if kind is EmitterShapeKind.SDF:
            sdf_ids = [interface.stable_id for interface in sdf_interfaces]
            if sdf_interface not in sdf_ids:
                sdf_interface = sdf_ids[0]
            sdf_index = ctx.combo(
                f"{t('particle_graph_editor.sdf_volume')}##particle_shape_sdf_interface",
                sdf_ids.index(sdf_interface),
                [interface.name for interface in sdf_interfaces],
                -1,
            )
            sdf_interface = sdf_ids[max(0, min(sdf_index, len(sdf_ids) - 1))]
            sdf_modes = list(SdfEmissionMode)
            sdf_mode_index = ctx.combo(
                f"{t('particle_graph_editor.sdf_emission')}##particle_shape_sdf_mode",
                sdf_modes.index(sdf_mode),
                [
                    t(f"particle_graph_editor.sdf_emission_{item.value}")
                    for item in sdf_modes
                ],
                -1,
            )
            sdf_mode = sdf_modes[max(0, min(sdf_mode_index, len(sdf_modes) - 1))]
        values["shape"] = replace(
            shape,
            kind=kind,
            space=shape_space,
            radius=radius,
            angle_degrees=angle,
            dimensions=dimensions,
            mesh=mesh,
            mesh_mode=mesh_mode,
            sdf_interface=sdf_interface,
            sdf_mode=sdf_mode,
        )

        new_settings = preserve_ui_float_precision(
            replace(settings, **values), settings
        )
        if new_settings != settings:
            self._update_settings(new_settings)

        ctx.separator()
        ctx.label(t("particle_graph_editor.bursts"))
        bursts = list(self._selected_emitter().settings.bursts)
        changed = False
        remove_index = -1
        for index, burst in enumerate(bursts):
            ctx.label(f"{t('particle_graph_editor.burst')} {index + 1}")
            time_value = max(0.0, float(ctx.drag_float(f"{t('particle_graph_editor.burst_time')}##burst_time_{index}", burst.time, 0.05, 0.0, 1.0e7)))
            count = max(0, int(ctx.input_int(f"{t('particle_graph_editor.burst_count')}##burst_count_{index}", burst.count)))
            cycles = max(1, int(ctx.input_int(f"{t('particle_graph_editor.burst_cycles')}##burst_cycles_{index}", burst.cycles)))
            interval = max(0.0, float(ctx.drag_float(f"{t('particle_graph_editor.burst_interval')}##burst_interval_{index}", burst.interval, 0.05, 0.0, 1.0e7)))
            probability = min(
                1.0,
                max(
                    0.0,
                    float(
                        ctx.drag_float(
                            f"{t('particle_graph_editor.burst_probability')}##burst_probability_{index}",
                            burst.probability,
                            0.01,
                            0.0,
                            1.0,
                        )
                    ),
                ),
            )
            updated = preserve_ui_float_precision(
                ParticleBurst(time_value, count, cycles, interval, probability), burst
            )
            if updated != burst:
                bursts[index] = updated
                changed = True
            if ctx.button(f"{t('particle_graph_editor.remove_burst')}##particle_burst_remove_{index}"):
                remove_index = index
        if remove_index >= 0:
            del bursts[remove_index]
            changed = True
        if ctx.button(t("particle_graph_editor.add_burst")):
            bursts.append(ParticleBurst(0.0, 10))
            changed = True
        if changed:
            self._update_settings(
                replace(self._selected_emitter().settings, bursts=tuple(bursts))
            )

    @staticmethod
    def _render_collision_layer_mask(ctx: InxGUIContext, value: int) -> int:
        mask = int(value) & 0xFFFFFFFF
        if mask == 0xFFFFFFFF:
            summary = t("particle_graph_editor.layers_everything")
        elif mask == 0:
            summary = t("particle_graph_editor.layers_nothing")
        else:
            summary = f"{mask.bit_count()}/32"

        popup_id = "particle_collision_layers_popup"
        if ctx.button(
            f"{t('particle_graph_editor.collision_layers')}: {summary}##particle_collision_layers"
        ):
            ctx.open_popup(popup_id)
        if not ctx.begin_popup(popup_id):
            return mask

        if ctx.button(
            f"{t('particle_graph_editor.layers_everything')}##particle_collision_layers_all"
        ):
            mask = 0xFFFFFFFF
        if ctx.button(
            f"{t('particle_graph_editor.layers_nothing')}##particle_collision_layers_none"
        ):
            mask = 0
        ctx.separator()

        try:
            from infernux.lib import TagLayerManager

            layer_names = list(TagLayerManager.instance().get_all_layers())
        except (AttributeError, ReferenceError, RuntimeError):
            layer_names = []
        for index, name in enumerate(layer_names[:32]):
            if not name:
                continue
            bit = 1 << index
            selected = bool(mask & bit)
            next_selected = bool(
                ctx.checkbox(f"{name}##particle_collision_layer_{index}", selected)
            )
            if next_selected != selected:
                mask = (mask | bit) if next_selected else (mask & ~bit)

        ctx.end_popup()
        return mask & 0xFFFFFFFF

    def _render_node_properties(self, ctx: InxGUIContext) -> None:
        if self._model is None or not self._selected_node_uid:
            return
        node = self._model.find_node(self._selected_node_uid)
        definition = self._definition_for_node(node)
        if node is None or definition is None:
            return
        ctx.label(t("particle_graph_editor.node_settings"))
        ctx.separator()
        canvas_definition = self._model.get_node_type(node)
        ctx.label(
            canvas_definition.label
            if canvas_definition is not None
            else definition.display_name
        )
        property_ids = {item.id for item in definition.properties}
        editable_fields = [
            (item.id, item.value_type.value_type, item.default)
            for item in definition.properties
        ]
        editable_fields.extend(
            (port.id, port.value_type.value_type, port.default)
            for port in definition.ports
            if port.direction is PortDirection.INPUT
            and port.kind is PortKind.VALUE
            and not port.required
            and port.value_type is not None
            and port.id not in property_ids
            and not any(
                link.target_node == node.uid and link.target_pin == port.id
                for link in self._model.links
            )
        )
        deferred_change = None
        for key, value_type, default in editable_fields:
            if not _node_property_is_visible(node, key):
                continue
            value = copy.deepcopy(node.data.get(key, default))
            label_key = f"particle_graph_editor.property_{key}"
            label = t(label_key)
            if label == label_key:
                label = (
                    key.removeprefix("shader.")
                    if key.startswith("shader.")
                    else key.replace("_", " ").title()
                )
            new_value = value
            semantic_id = f"particle_graph.node.{node.uid}.property.{key}"
            semantic_recorded_by_widget = False
            if value_type is ValueType.BOOL:
                new_value = bool(ctx.checkbox(f"{label}##particle_node_{key}", bool(value)))
            elif value_type in {ValueType.I32, ValueType.U32}:
                semantic_method = getattr(
                    ctx,
                    "input_uint_semantic"
                    if value_type is ValueType.U32
                    else "input_int_semantic",
                    None,
                )
                if callable(semantic_method):
                    new_value = int(
                        semantic_method(
                            f"{label}##particle_node_{key}",
                            int(value),
                            semantic_id,
                        )
                    )
                    semantic_recorded_by_widget = True
                else:
                    input_method = (
                        ctx.input_uint
                        if value_type is ValueType.U32
                        else ctx.input_int
                    )
                    new_value = int(
                        input_method(f"{label}##particle_node_{key}", int(value))
                    )
            elif value_type is ValueType.F32:
                semantic_drag = getattr(ctx, "drag_float_semantic", None)
                if callable(semantic_drag):
                    new_value = float(
                        semantic_drag(
                            f"{label}##particle_node_{key}",
                            float(value),
                            0.05,
                            -1.0e7,
                            1.0e7,
                            semantic_id,
                        )
                    )
                    semantic_recorded_by_widget = True
                else:
                    new_value = float(
                        ctx.drag_float(
                            f"{label}##particle_node_{key}",
                            float(value),
                            0.05,
                            -1.0e7,
                            1.0e7,
                        )
                    )
            elif value_type is ValueType.COLOR:
                ctx.label(label)
                new_value = render_color_value_bar(
                    ctx,
                    f"##particle_node_{node.uid}_{key}",
                    value,
                    allow_hdr=True,
                    default_hdr_enabled=True,
                )
            elif value_type in {ValueType.VEC2, ValueType.VEC3, ValueType.VEC4}:
                new_value = [
                    float(ctx.drag_float(f"{label} {axis}##particle_node_{key}_{axis}", float(component), 0.05, -1.0e7, 1.0e7))
                    for axis, component in zip("XYZW", value)
                ]
            elif value_type is ValueType.TEXTURE2D:
                reference = AssetReference.from_dict(value)
                descriptor = asset_type_registry.require("Texture")
                reference_committed = False

                def _select_texture(candidate):
                    nonlocal reference_committed
                    try:
                        self.set_node_asset_reference(node.uid, key, candidate)
                        reference_committed = True
                    except (KeyError, TypeError, ValueError) as exc:
                        Debug.log_error(
                            f"Particle Output texture assignment rejected: {exc}"
                        )

                def _clear_texture():
                    _select_texture(None)

                ping_path = str(reference.path_hint or "").strip()
                if ping_path:
                    ping_path = _resolve_project_asset_path(ping_path)
                render_asset_reference_field(
                    ctx,
                    f"particle_node_{node.uid}_{key}",
                    os.path.basename(reference.path_hint)
                    if reference.path_hint
                    else (reference.guid or t("igui.none")),
                    descriptor.display_name,
                    asset_type=descriptor.type_id,
                    accept_drag_type=descriptor.drag_types,
                    on_assign=_select_texture,
                    on_clear=_clear_texture,
                    ping_path=ping_path or None,
                    has_value=bool(reference.guid or reference.path_hint),
                    reference_value=_particle_reference_value("Texture", reference),
                    semantic_id=semantic_id,
                )
                if reference_committed:
                    continue
            elif value_type in {ValueType.ASSET_REF, ValueType.MESH}:
                reference = dict(value)
                mesh_reference = (
                    AssetReference.from_dict(reference)
                    if value_type is ValueType.MESH or key == "mesh"
                    else None
                )
                path_hint = str(reference.get("path_hint", "") or "")
                reference_committed = False

                is_mesh = value_type is ValueType.MESH or key == "mesh"
                display = (
                    _mesh_reference_display(mesh_reference)
                    if is_mesh
                    else os.path.basename(path_hint) if path_hint else t("igui.none")
                )
                asset_kind = "Mesh" if is_mesh else "Material"
                descriptor = asset_type_registry.require(asset_kind)

                def _select_asset(candidate):
                    nonlocal reference_committed
                    try:
                        self.set_node_asset_reference(node.uid, key, candidate)
                        reference_committed = True
                    except (KeyError, TypeError, ValueError) as exc:
                        Debug.log_error(
                            f"Particle node {asset_kind} assignment rejected: {exc}"
                        )

                def _clear_asset():
                    _select_asset(None)

                _node_ping = str(path_hint or "").strip()
                if _node_ping:
                    _node_ping = _resolve_project_asset_path(_node_ping)
                render_asset_reference_field(
                    ctx,
                    f"particle_node_{node.uid}_{key}",
                    display,
                    descriptor.display_name,
                    asset_type=descriptor.type_id,
                    accept_drag_type=descriptor.drag_types,
                    on_assign=_select_asset,
                    additional_asset_items=(
                        _builtin_mesh_picker_items if is_mesh else None
                    ),
                    on_clear=_clear_asset,
                    ping_path=_node_ping or None,
                    has_value=bool(reference.get("guid") or path_hint),
                    reference_value=(
                        _particle_reference_value(asset_kind, mesh_reference)
                        if mesh_reference is not None
                        else AssetReferenceCodec.normalize(asset_kind, reference)
                    ),
                    semantic_id=f"particle_graph.node.{node.uid}.property.{key}",
                )
                if reference_committed:
                    continue
            elif value_type is ValueType.STRING and key == "interface":
                expected = self._data_interface_type_for_node(node.type_id)
                matching = [
                    interface
                    for interface in self._selected_emitter().data_interfaces
                    if expected is None or isinstance(interface, expected)
                ]
                values = [""] + [interface.stable_id for interface in matching]
                labels = [t("igui.none")] + [interface.name for interface in matching]
                current = values.index(str(value)) if str(value) in values else 0
                current = ctx.combo(
                    f"{label}##particle_node_{key}",
                    current,
                    labels,
                    -1,
                )
                new_value = values[max(0, min(current, len(values) - 1))]
            elif value_type is ValueType.STRING and key == "attribute":
                entries = self._model.attribute_entries()
                labels = [entry[0] for entry in entries]
                values = [entry[1] for entry in entries]
                if values:
                    current = values.index(str(value)) if str(value) in values else 0
                    current = ctx.combo(
                        f"{label}##particle_node_{key}",
                        current,
                        labels,
                        -1,
                    )
                    new_value = values[max(0, min(current, len(values) - 1))]
            elif value_type is ValueType.STRING and key == "parameter":
                entries = self._model.parameter_entries()
                labels = [entry[0] for entry in entries]
                values = [entry[1] for entry in entries]
                if values:
                    current = values.index(str(value)) if str(value) in values else 0
                    current = ctx.combo(
                        f"{label}##particle_node_{key}",
                        current,
                        labels,
                        -1,
                    )
                    new_value = values[max(0, min(current, len(values) - 1))]
            elif value_type is ValueType.STRING and (
                property_def := definition.property(key)
            ) is not None and property_def.choices:
                choices = property_def.choices
                labels = [label for label, _value in choices]
                values = [value for _label, value in choices]
                current = values.index(value) if value in values else 0
                current = ctx.combo(
                    f"{label}##particle_node_{key}",
                    current,
                    labels,
                    -1,
                )
                new_value = values[max(0, min(current, len(values) - 1))]
            elif value_type is ValueType.STRING and key == "sort":
                options = (
                    ["none"]
                    if node.type_id == "particle.output.ribbon"
                    else ["none", "back_to_front", "front_to_back"]
                )
                current = options.index(value) if value in options else 0
                current = ctx.combo(
                    f"{label}##particle_node_{key}",
                    current,
                    [t(f"particle_graph_editor.sort_{option}") for option in options],
                    -1,
                )
                new_value = options[max(0, min(current, len(options) - 1))]
            elif value_type is ValueType.STRING and key == "uv_mode":
                options = ["stretch", "repeat"]
                current = options.index(value) if value in options else 0
                current = ctx.combo(
                    f"{label}##particle_node_{key}",
                    current,
                    [t(f"particle_graph_editor.uv_{option}") for option in options],
                    -1,
                )
                new_value = options[max(0, min(current, len(options) - 1))]
            elif value_type is ValueType.STRING and key == "alignment":
                options = ["camera_plane", "camera_position", "axis", "velocity"]
                current = options.index(value) if value in options else 0
                current = ctx.combo(
                    f"{label}##particle_node_{key}",
                    current,
                    [t(f"particle_graph_editor.alignment_{option}") for option in options],
                    -1,
                )
                new_value = options[max(0, min(current, len(options) - 1))]
            elif value_type is ValueType.STRING:
                new_value = ctx.text_input(f"{label}##particle_node_{key}", str(value), 512)
            elif value_type is ValueType.CURVE:
                new_value = self._render_curve_property(ctx, node.uid, key, value)
            elif value_type is ValueType.GRADIENT:
                new_value = self._render_gradient_property(ctx, node.uid, key, value)
            if not semantic_recorded_by_widget and value_type in {
                ValueType.BOOL,
                ValueType.I32,
                ValueType.U32,
                ValueType.F32,
                ValueType.STRING,
            }:
                _record_scalar_node_property_semantics(
                    ctx,
                    node_uid=node.uid,
                    key=key,
                    label=label,
                    value_type=value_type,
                    value=new_value,
                )
            new_value = preserve_ui_float_precision(new_value, value)
            if new_value != value and deferred_change is None:
                deferred_change = (node.uid, key, value, new_value)
        if deferred_change is not None:
            self._on_node_data_changed(*deferred_change)

    @staticmethod
    def _render_curve_property(
        ctx: InxGUIContext,
        node_uid: str,
        key: str,
        value,
        *,
        semantic_prefix: str = "",
    ):
        from .curve_editor import render_curve_property

        return render_curve_property(
            ctx,
            f"{node_uid}_{key}",
            value,
            semantic_prefix=(
                semantic_prefix
                or f"particle_graph.node.{node_uid}.property.{key}"
            ),
            non_negative=str(key).casefold() == "width_curve",
        )

    @staticmethod
    def _render_gradient_property(
        ctx: InxGUIContext,
        node_uid: str,
        key: str,
        value,
        *,
        semantic_prefix: str = "",
    ):
        from .gradient_editor import render_gradient_property

        return render_gradient_property(
            ctx,
            f"{node_uid}_{key}",
            value,
            semantic_prefix=(
                semantic_prefix
                or f"particle_graph.node.{node_uid}.property.{key}"
            ),
            hdr=True,
        )

    def _before_node_graph_render(self, ctx: InxGUIContext) -> None:
        del ctx
        self._refresh_shader_definitions_if_needed()
        tick = getattr(self, "tick_live_preview_compile", None)
        if callable(tick):
            tick()

    def _render_node_graph_toolbar(self, ctx: InxGUIContext) -> None:
        from .asset_toolbar import render_asset_toolbar
        from infernux.engine.interaction import CommandSource

        def command(name):
            return self._execute_node_graph_command(name, source=CommandSource.TOOLBAR)

        render_asset_toolbar(
            ctx, self, icon="particle_graph", name=self._asset.name,
            path=self._file_path, dirty=self._document_is_dirty(),
            on_save=lambda: command("file.save"),
            semantic_prefix="particle_graph.toolbar", actions=(
                ("save_as", t("asset_toolbar.save_as"), True, lambda: command("file.save_as")),
            ),
        )
        if self._draft_compile_error:
            ctx.push_style_color(ImGuiCol.Text, *Theme.ERROR_TEXT)
            ctx.label(t("particle_graph_editor.save_failed"))
            ctx.pop_style_color()
            if ctx.is_item_hovered():
                ctx.set_tooltip(self._draft_compile_error)
            ctx.same_line(0, 8)
            preview = " ".join(self._draft_compile_error.split())
            if len(preview) > 140:
                preview = preview[:139] + "…"
            ctx.push_style_color(ImGuiCol.Text, *Theme.ERROR_TEXT)
            ctx.label(preview)
            ctx.pop_style_color()
            if ctx.is_item_hovered():
                ctx.set_tooltip(self._draft_compile_error)
        self._record_document_semantics(ctx)

    def _render_node_graph_left_panel(self, ctx: InxGUIContext) -> None:
        self._render_emitter_list(ctx)

    def _node_graph_detail_contributors(
        self,
    ) -> tuple[GraphDetailContributor, ...]:
        return (
            GraphDetailContributor(
                "particle.node",
                400,
                lambda: bool(self._selected_node_uid),
                self._render_node_properties,
            ),
            GraphDetailContributor(
                "parameter",
                300,
                self._is_node_graph_parameter_detail_active,
                lambda ctx: self._render_node_graph_parameter_detail(ctx),
            ),
            GraphDetailContributor(
                "particle.event",
                200,
                lambda: bool(self._selected_event_type_id),
                self._render_event_type_properties,
            ),
            GraphDetailContributor(
                "particle.emitter",
                0,
                lambda: True,
                self._render_emitter_settings,
            ),
        )

    def _node_graph_defer_canvas_drop_target(self) -> bool:
        return True
