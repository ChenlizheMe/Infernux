"""Editor for strict ``.particlegraph`` assets and their AOT lifecycles."""

from __future__ import annotations

import copy
import json
import math
import os
import uuid
from dataclasses import replace
from typing import Optional

from infernux.core.node_graph import (
    GraphLink,
    NodeGraph,
    NodeGraphAuthoringState,
    NodeGraphElementKind,
    NodeGraphMutation,
    NodeGraphMutationKind,
)
from infernux.core.asset_reference_types import (
    AssetReferenceCodec,
    asset_type_registry,
    resolve_asset_reference_path,
)
from infernux.debug import Debug
from infernux.engine.i18n import t
from infernux.engine.path_utils import resolved_path
from infernux.engine.interaction import (
    GraphActionDiff,
    GraphElementKind,
    GraphElementRef,
    GraphMutation,
    GraphMutationKind,
    PanelViewStateField,
    PanelViewStateSchema,
)
from infernux.graph.registry import (
    COMMON_NODE_REGISTRY,
    PortDirection,
    PortKind,
)
from infernux.graph.parameters import (
    GraphParameterAuthoringPolicy,
    GraphParameterCollection,
)
from infernux.graph.parameter_transactions import GraphParameterTransaction
from infernux.graph.ramp import AnimationCurve, Gradient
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
    SdfEmissionMode,
    ParticleBurst,
    ParticleEmitterAsset,
    ParticleEventField,
    ParticleEventFlow,
    ParticleEventType,
    ParticleGraphAsset,
    ParticleGraphSchemaError,
    ParticleParameter,
    SimulationSpace,
    default_event_graph,
)
from infernux.particle.artifact import (
    ParticleArtifactRegistry,
    PreparedParticleGraphArtifact,
)
from infernux.particle.data_interface import (
    ExternalTensorInterface,
    SdfVolume,
    VectorField,
    particle_data_interface_from_dict,
)
from infernux.particle.nodes import (
    PARTICLE_EVENT_ACTIVE_TYPE_ID,
    PARTICLE_EVENT_TRIGGER_TYPE_ID,
    particle_graph_node_definitions,
)

from .asset_save_dialog import AssetSaveAsDialog
from .graph_document_authoring import ParticleEmitterGraphAuthoringModel
from .graph_details import GraphDetailContributor
from .floating_workspace_panel import (
    render_compact_tab_bar,
    render_workspace_add_header,
)
from .inspector_utils import preserve_ui_float_precision, render_color_value_bar
from .inspector_shader_utils import get_shader_property_generation
from .node_graph_editor_panel import (
    GraphParameterDetailConfig,
    GraphWorkspaceAddAction,
    GraphWorkspaceDrag,
    GraphWorkspaceEntry,
    GraphWorkspaceSection,
    NODE_GRAPH_PANEL_INTERACTION,
    NodeGraphEditorPanel,
)
from .node_graph_view import NodeCreationEntry
from .panel_registry import editor_panel
from .theme import ImGuiCol, Theme
from ._inspector_references import (
    _asset_guid_from_path,
    _portable_asset_path_hint,
    _resolve_project_asset_path,
    render_asset_reference_field,
)

from ._particle_graph_editor_inspector import (
    ParticleGraphEditorInspectorMixin,
    _EVENT_DRAG_PAYLOAD,
    _EVENT_VALUE_TYPES,
    _PARAMETER_CREATE_TYPES,
    _PARAMETER_DRAG_PAYLOAD,
    _PARAMETER_VALUE_TYPES,
    _PARTICLE_PARAMETER_POLICY,
    _STAGES,
    _builtin_mesh_picker_items,
    _event_field_default,
    _mesh_reference_display,
    _node_property_is_visible,
    _particle_asset_reference,
    _particle_reference_value,
    _record_scalar_node_property_semantics,
)


@editor_panel(
    "Particle Graph Editor",
    type_id="particle_graph_editor",
    title_key="panel.particle_graph_editor",
    menu_path="Rendering",
    menu_path_keys=("menu.rendering",),
    interaction=NODE_GRAPH_PANEL_INTERACTION,
)
class ParticleGraphEditorPanel(ParticleGraphEditorInspectorMixin, NodeGraphEditorPanel):
    window_id = "particle_graph_editor"
    VIEW_STATE_SCHEMA = PanelViewStateSchema(
        "particle_graph_editor.view",
        (
            PanelViewStateField("emitter_index", "_emitter_index", int),
            PanelViewStateField("stage", "_stage", str),
            PanelViewStateField("workspace_tab", "_workspace_tab_index", int),
            PanelViewStateField("pan_x", "_view.pan_x", float),
            PanelViewStateField("pan_y", "_view.pan_y", float),
            PanelViewStateField("zoom", "_view.zoom", float),
        ),
    )
    _HIDDEN_INTERNAL_RESOURCE_NODE_TYPES: frozenset[str] = frozenset()

    def __init__(self):
        super().__init__(
            title="Particle Graph Editor",
            window_id=self.window_id,
            semantic_namespace="particle_graph.canvas",
        )
        from infernux.engine.interaction import AuthoringDocumentController

        self._authoring_document_controller = AuthoringDocumentController(self)
        self._asset = ParticleGraphAsset()
        self._file_path = ""
        self._emitter_index = 0
        self._stage = "init"
        self._focus_detail_name = ""
        self._workspace_tab_index = 0
        # Save-as ticket state lives in _authoring_document_controller; this
        # panel has no local ticket field or projection.
        self._draft_compile_error = ""
        self._live_preview_dirty_at: float | None = None
        self._live_preview_debounce_s: float = 0.15
        self._live_preview_hir = None
        self._live_preview_kernel = None
        self._live_preview_program = None
        self._save_as_dialog = AssetSaveAsDialog(
            "particle_graph.save_as",
            "particle graph",
            owner_id=self._window_id,
        )
        self._shader_definition_generation = get_shader_property_generation()
        self._model: ParticleEmitterGraphAuthoringModel | None = None
        self._install_graph_selection_controller(
            contains=self._contains_graph_element,
            element_from_view=self._graph_element_from_view,
            element_to_view=self._graph_element_to_view,
            on_changed=self._on_graph_selection_projected,
        )
        self._bind_stage()
        # Merely opening an authoring window is not an edit. The blank model
        # becomes dirty only after the first authored mutation (or an explicit
        # New command), so closing an untouched panel never prompts to save.
        self._replace_particle_document(resource_path="", dirty=False)

    @property
    def asset(self) -> ParticleGraphAsset:
        self._sync_model_to_asset()
        return self._asset

    @property
    def _selected_node_uid(self) -> str:
        selection = getattr(self, "_graph_selection", None)
        primary = selection.primary if selection is not None else None
        if primary is None or primary.kind is not GraphElementKind.NODE:
            return ""
        return self._graph_element_to_view(primary)

    @_selected_node_uid.setter
    def _selected_node_uid(self, node_uid: str) -> None:
        # Kept as a projection setter for existing editor integrations. The
        # controller remains the only stored selection state.
        selection = getattr(self, "_graph_selection", None)
        if selection is None:
            return
        self._select_canvas_node(str(node_uid), record_history=False)

    @property
    def _selected_parameter_id(self) -> str:
        selection = getattr(self, "_graph_selection", None)
        return (
            selection.primary_id(GraphElementKind.PARAMETER)
            if selection is not None
            else ""
        )

    @property
    def _selected_event_type_id(self) -> str:
        selection = getattr(self, "_graph_selection", None)
        return (
            selection.primary_id(GraphElementKind.EVENT_TYPE)
            if selection is not None
            else ""
        )

    @staticmethod
    def _particle_document_key(path: str):
        from infernux.engine.interaction import DocumentKey, DocumentKind

        normalized = resolved_path(path)
        try:
            from infernux.core.asset_types import read_meta_guid

            guid = read_meta_guid(normalized)
        except Exception:
            guid = ""
        if guid:
            return DocumentKey.asset(DocumentKind.PARTICLE_GRAPH, guid)
        return DocumentKey.session(DocumentKind.PARTICLE_GRAPH)

    def _replace_particle_document(self, *, resource_path: str, dirty: bool) -> None:
        from infernux.engine.interaction import (
            DocumentCapability,
            DocumentKey,
            DocumentKind,
            DocumentRegistry,
        )

        path = resolved_path(resource_path) if resource_path else ""
        title = os.path.splitext(os.path.basename(path))[0] if path else self._asset.name
        registry = DocumentRegistry.instance()
        key = self._particle_document_key(path) if path else DocumentKey.session(
            DocumentKind.PARTICLE_GRAPH
        )
        document, _created = registry.open_or_create(
            key,
            title,
            resource_path=path,
            revision=1 if dirty else 0,
            saved_revision=0,
            capabilities=(
                DocumentCapability.SAVE
                | DocumentCapability.SAVE_AS
                | DocumentCapability.DISCARD
            ),
            controller=self._authoring_document_controller,
        )
        self._bind_replaced_document(document.document_id, dirty=dirty)
        self._graph_selection.refresh()

    def _particle_document(self):
        from infernux.engine.interaction import DocumentRegistry

        return DocumentRegistry.instance().get(self.document_id)

    def capture_document_restore_state(self, document_id: str) -> dict:
        if document_id != self.document_id:
            raise ValueError("Particle Graph restore capture targeted another document")
        self._sync_model_to_asset()
        return {"asset": self._asset.to_dict()}

    def restore_document_restore_state(self, state: dict) -> None:
        if not isinstance(state, dict) or set(state) != {"asset"}:
            raise ValueError("Particle Graph document restore state is invalid")
        self._asset = ParticleGraphAsset.from_dict(copy.deepcopy(state["asset"]))
        document = self._particle_document()
        self._file_path = resolved_path(document.resource_path) if document else ""
        self._emitter_index = min(
            max(0, self._emitter_index), len(self._asset.emitters) - 1
        )
        self._bind_stage()
        self._graph_selection.clear(record_history=False)

    def recover_incompatible_document_restore_state(
        self,
        state,
        error: Exception,
    ) -> bool:
        del state, error
        self._asset = ParticleGraphAsset()
        self._file_path = ""
        self._emitter_index = 0
        self._stage = "init"
        self._bind_stage()
        self._replace_particle_document(resource_path="", dirty=True)
        return True

    def capture_graph_diff_checkpoint(self):
        """Capture an exception-only checkpoint for atomic diff replay."""
        self._sync_model_to_asset()
        return (self._asset, self._emitter_index, self._stage)

    def restore_graph_diff_checkpoint(self, checkpoint) -> None:
        self._asset, self._emitter_index, self._stage = checkpoint
        self._bind_stage()
        self._graph_selection.refresh()

    @staticmethod
    def _particle_element_id(emitter_id: str, canvas_id: str) -> str:
        return f"{emitter_id}/{canvas_id}"

    @staticmethod
    def _split_particle_element_id(stable_id: str) -> tuple[str, str]:
        emitter_id, separator, canvas_id = str(stable_id).partition("/")
        return (emitter_id, canvas_id) if separator else ("", "")

    def _graph_element_from_view(
        self, kind: GraphElementKind, view_id: str
    ) -> GraphElementRef:
        return GraphElementRef(
            kind,
            self._particle_element_id(self._selected_emitter().stable_id, view_id),
        )

    def _graph_element_to_view(self, element: GraphElementRef) -> str:
        if element.kind not in {GraphElementKind.NODE, GraphElementKind.LINK}:
            return element.stable_id
        emitter_id, canvas_id = self._split_particle_element_id(element.stable_id)
        return canvas_id if emitter_id == self._selected_emitter().stable_id else ""

    def _node_graph_authoring_identity(
        self, _kind: NodeGraphElementKind, stable_id: str
    ) -> str:
        return self._particle_element_id(
            self._selected_emitter().stable_id,
            stable_id,
        )

    def _node_graph_clipboard_node_identity(
        self, _old_id: str, payload: dict
    ) -> str:
        stage = str(payload.get("stage", ""))
        if not stage:
            raise ValueError("Particle Graph clipboard node has no lifecycle stage")
        return ParticleEmitterGraphAuthoringModel._canvas_uid(
            stage, uuid.uuid4().hex[:8]
        )

    def _node_graph_clipboard_link_identity(
        self, _old_id: str, payload: dict
    ) -> str:
        stage = ParticleEmitterGraphAuthoringModel.stage_for_uid(
            str(payload.get("source_node", ""))
        )
        if not stage:
            raise ValueError("Particle Graph clipboard link has no lifecycle stage")
        return ParticleEmitterGraphAuthoringModel._canvas_uid(
            stage, uuid.uuid4().hex[:8]
        )

    def _node_graph_remap_clipboard_node(
        self,
        _old_id: str,
        _new_id: str,
        payload: dict,
        node_id_map,
    ) -> dict:
        """Remap derived Attribute Cache/Capture IDs inside copied node data."""
        from infernux.particle.asset import (
            particle_attribute_cache_id,
            particle_attribute_capture_id,
        )

        derived: dict[str, str] = {}
        for old_node_id, new_node_id in node_id_map.items():
            old_stage = ParticleEmitterGraphAuthoringModel.stage_for_uid(old_node_id)
            new_stage = ParticleEmitterGraphAuthoringModel.stage_for_uid(new_node_id)
            if not old_stage or not new_stage:
                continue
            old_raw = ParticleEmitterGraphAuthoringModel._document_uid(old_node_id)
            new_raw = ParticleEmitterGraphAuthoringModel._document_uid(new_node_id)
            derived[
                particle_attribute_cache_id(old_stage, old_raw)
            ] = particle_attribute_cache_id(new_stage, new_raw)
            derived[
                particle_attribute_capture_id(old_stage, old_raw)
            ] = particle_attribute_capture_id(new_stage, new_raw)

        def remap(value):
            if isinstance(value, str):
                return derived.get(value, value)
            if isinstance(value, list):
                return [remap(item) for item in value]
            if isinstance(value, tuple):
                return tuple(remap(item) for item in value)
            if isinstance(value, dict):
                return {key: remap(item) for key, item in value.items()}
            return value

        return remap(payload)

    def _contains_graph_element(self, element: GraphElementRef) -> bool:
        if element.kind is GraphElementKind.GRAPH:
            return element.stable_id == self._asset.stable_id
        if element.kind is GraphElementKind.PARAMETER:
            return any(item.stable_id == element.stable_id for item in self._asset.parameters)
        if element.kind is GraphElementKind.EVENT_TYPE:
            return any(item.stable_id == element.stable_id for item in self._asset.event_types)
        if element.kind is GraphElementKind.EMITTER:
            return any(item.stable_id == element.stable_id for item in self._asset.emitters)
        if element.kind is GraphElementKind.EVENT_FLOW:
            emitter_id, flow_id = self._split_particle_element_id(element.stable_id)
            return any(
                emitter.stable_id == emitter_id
                and any(flow.stable_id == flow_id for flow in emitter.event_flows)
                for emitter in self._asset.emitters
            )
        if element.kind is GraphElementKind.DATA_INTERFACE:
            emitter_id, interface_id = self._split_particle_element_id(
                element.stable_id
            )
            return any(
                emitter.stable_id == emitter_id
                and any(
                    interface.stable_id == interface_id
                    for interface in emitter.data_interfaces
                )
                for emitter in self._asset.emitters
            )
        if element.kind in {GraphElementKind.NODE, GraphElementKind.LINK}:
            emitter_id, canvas_id = self._split_particle_element_id(element.stable_id)
            if not emitter_id or not canvas_id:
                return False
            emitter = next(
                (item for item in self._asset.emitters if item.stable_id == emitter_id),
                None,
            )
            if emitter is None:
                return False
            model = (
                self._model
                if emitter_id == self._selected_emitter().stable_id
                else ParticleEmitterGraphAuthoringModel(
                    emitter,
                    definition_set=particle_graph_node_definitions(self._asset),
                )
            )
            finder = model.find_node if element.kind is GraphElementKind.NODE else model.find_link
            return finder(canvas_id) is not None
        return False

    def _on_graph_selection_projected(
        self, elements: tuple[GraphElementRef, ...]
    ) -> None:
        primary = elements[-1] if elements else None
        if primary is None:
            return
        emitter_id = ""
        if primary.kind is GraphElementKind.EMITTER:
            emitter_id = primary.stable_id
        elif primary.kind in {
            GraphElementKind.NODE,
            GraphElementKind.LINK,
            GraphElementKind.EVENT_FLOW,
            GraphElementKind.DATA_INTERFACE,
        }:
            emitter_id, _local_id = self._split_particle_element_id(
                primary.stable_id
            )
        if not emitter_id:
            return
        index = next(
            (
                index
                for index, emitter in enumerate(self._asset.emitters)
                if emitter.stable_id == emitter_id
            ),
            -1,
        )
        if index >= 0 and index != self._emitter_index:
            self._cancel_node_graph_drag()
            self._sync_model_to_asset()
            self._emitter_index = index
            self._bind_stage()

    def _select_canvas_node(
        self,
        node_uid: str,
        *,
        reason: str = "particle_graph_node_selection",
        record_history: bool = False,
    ) -> bool:
        node_uid = str(node_uid or "")
        if not node_uid:
            return self._graph_selection.clear(
                reason=reason,
                record_history=record_history,
            )
        return self._graph_selection.select(
            (self._graph_element_from_view(GraphElementKind.NODE, node_uid),),
            reason=reason,
            record_history=record_history,
        )

    def _select_particle_element(
        self,
        kind: GraphElementKind,
        stable_id: str,
        *,
        reason: str,
        record_history: bool = False,
    ) -> bool:
        stable_id = str(stable_id or "")
        if not stable_id:
            return self._graph_selection.clear(
                reason=reason,
                record_history=record_history,
            )
        return self._graph_selection.select_one(
            kind,
            stable_id,
            reason=reason,
            record_history=record_history,
        )

    def _emitter_index_by_id(self, stable_id: str) -> int:
        return next(
            (
                index
                for index, emitter in enumerate(self._asset.emitters)
                if emitter.stable_id == stable_id
            ),
            -1,
        )

    def _replace_emitter_from_model(
        self,
        emitter_index: int,
        model: ParticleEmitterGraphAuthoringModel,
    ) -> None:
        emitter = self._asset.emitters[emitter_index]
        replacement = self._emitter_with_model_documents(emitter, model)
        if replacement == emitter:
            return
        emitters = list(self._asset.emitters)
        emitters[emitter_index] = replacement
        self._asset = replace(self._asset, emitters=tuple(emitters))

    @staticmethod
    def _emitter_with_model_documents(
        emitter: ParticleEmitterAsset,
        model: ParticleEmitterGraphAuthoringModel,
    ) -> ParticleEmitterAsset:
        documents = model.to_documents()
        updates = {
            stage: documents[stage]
            for stage in _STAGES
            if stage in documents and getattr(emitter, stage) != documents[stage]
        }
        event_flows = tuple(
            replace(flow, graph=documents.get(f"event.{flow.stable_id}", flow.graph))
            for flow in emitter.event_flows
        )
        if event_flows != emitter.event_flows:
            updates["event_flows"] = event_flows
        return replace(emitter, **updates) if updates else emitter

    def _resolve_dynamic_particle_definitions(self, model, _node):
        emitter = self._emitter_with_model_documents(
            self._selected_emitter(), model
        )
        emitters = list(self._asset.emitters)
        emitters[self._emitter_index] = emitter
        return particle_graph_node_definitions(
            replace(self._asset, emitters=tuple(emitters))
        )

    def _graph_state(self, asset: ParticleGraphAsset) -> NodeGraphAuthoringState:
        states: list[NodeGraphAuthoringState] = []
        definitions = particle_graph_node_definitions(asset)
        for emitter in asset.emitters:
            model = ParticleEmitterGraphAuthoringModel(
                emitter,
                definition_set=definitions,
            )
            emitter_id = emitter.stable_id
            states.append(
                model.capture_authoring_state(
                    identity=lambda _kind, canvas_id, emitter_id=emitter_id: (
                        self._particle_element_id(emitter_id, canvas_id)
                    )
                )
            )
        return NodeGraph.merge_authoring_states(states)

    def _graph_mutations_between(
        self,
        before_asset: ParticleGraphAsset,
        after_asset: ParticleGraphAsset,
    ) -> tuple[GraphMutation, ...]:
        core_mutations = NodeGraph.diff_authoring_states(
            self._graph_state(before_asset),
            self._graph_state(after_asset),
        )
        return tuple(
            GraphMutation(
                GraphMutationKind(mutation.kind.value),
                GraphElementRef(
                    GraphElementKind(mutation.element_kind.value),
                    mutation.stable_id,
                ),
                before=mutation.before,
                after=mutation.after,
                before_index=mutation.before_index,
                after_index=mutation.after_index,
            )
            for mutation in core_mutations
        )

    def apply_diff(self, diff: GraphActionDiff) -> None:
        """Apply one stable-identity Particle Graph authoring diff."""
        if diff.document_id != self.document_id:
            raise RuntimeError("graph diff targets a different Particle Graph document")
        rebind = False
        emitter_models: dict[int, ParticleEmitterGraphAuthoringModel] = {}

        def emitter_model(emitter_index: int) -> ParticleEmitterGraphAuthoringModel:
            model = emitter_models.get(emitter_index)
            if model is not None:
                return model
            model = (
                self._model
                if emitter_index == self._emitter_index and self._model is not None
                else ParticleEmitterGraphAuthoringModel(
                    self._asset.emitters[emitter_index],
                    definition_set=particle_graph_node_definitions(self._asset),
                )
            )
            emitter_models[emitter_index] = model
            return model

        def flush_emitter_models() -> None:
            for emitter_index, model in tuple(emitter_models.items()):
                self._replace_emitter_from_model(emitter_index, model)
            emitter_models.clear()

        for mutation in diff.mutations:
            element = mutation.element
            if element.kind is GraphElementKind.EVENT_TYPE:
                flush_emitter_models()
                index = next(
                    (
                        index
                        for index, event_type in enumerate(self._asset.event_types)
                        if event_type.stable_id == element.stable_id
                    ),
                    -1,
                )
                if mutation.kind is GraphMutationKind.INSERT:
                    if index >= 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot insert Particle Graph event type {element.stable_id}"
                        )
                    event_type = ParticleEventType.from_dict(
                        mutation.after, "$.event_types[diff]"
                    )
                    event_types = list(self._asset.event_types)
                    event_types.insert(
                        max(0, min(int(mutation.after_index), len(event_types))),
                        event_type,
                    )
                elif mutation.kind is GraphMutationKind.UPDATE:
                    if index < 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot update Particle Graph event type {element.stable_id}"
                        )
                    event_type = ParticleEventType.from_dict(
                        mutation.after, "$.event_types[diff]"
                    )
                    event_types = list(self._asset.event_types)
                    event_types[index] = event_type
                elif mutation.kind is GraphMutationKind.REMOVE:
                    if index < 0:
                        raise RuntimeError(
                            f"Particle Graph event type no longer exists: {element.stable_id}"
                        )
                    if any(
                        flow.event_id == element.stable_id
                        for emitter in self._asset.emitters
                        for flow in emitter.event_flows
                    ):
                        raise RuntimeError(
                            "Particle event type removal must remove or clear its flows "
                            "in the same diff"
                        )
                    event_type = self._asset.event_types[index]
                    event_types = list(self._asset.event_types)
                    event_types.pop(index)
                else:
                    raise RuntimeError(
                        f"unsupported Particle event mutation: {mutation.kind.value}"
                    )
                if event_type.stable_id != element.stable_id:
                    raise RuntimeError("Particle event mutation changed stable identity")
                self._asset = replace(self._asset, event_types=tuple(event_types))
                self._bind_stage()
                continue

            if element.kind is GraphElementKind.EVENT_FLOW:
                flush_emitter_models()
                emitter_id, flow_id = self._split_particle_element_id(
                    element.stable_id
                )
                emitter_index = self._emitter_index_by_id(emitter_id)
                if emitter_index < 0:
                    raise RuntimeError(
                        f"Particle Graph emitter no longer exists: {emitter_id}"
                    )
                emitter = self._asset.emitters[emitter_index]
                flow_index = next(
                    (
                        index
                        for index, flow in enumerate(emitter.event_flows)
                        if flow.stable_id == flow_id
                    ),
                    -1,
                )
                if mutation.kind is GraphMutationKind.INSERT:
                    if flow_index >= 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot insert Particle Graph event flow {element.stable_id}"
                        )
                    flow = ParticleEventFlow.from_dict(
                        mutation.after, "$.emitters[diff].events[diff]"
                    )
                    flows = list(emitter.event_flows)
                    flows.insert(
                        max(0, min(int(mutation.after_index), len(flows))), flow
                    )
                elif mutation.kind is GraphMutationKind.UPDATE:
                    if flow_index < 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot update Particle Graph event flow {element.stable_id}"
                        )
                    flow = ParticleEventFlow.from_dict(
                        mutation.after, "$.emitters[diff].events[diff]"
                    )
                    flows = list(emitter.event_flows)
                    flows[flow_index] = flow
                elif mutation.kind is GraphMutationKind.REMOVE:
                    if flow_index < 0:
                        raise RuntimeError(
                            f"Particle Graph event flow no longer exists: {element.stable_id}"
                        )
                    flow = emitter.event_flows[flow_index]
                    flows = list(emitter.event_flows)
                    flows.pop(flow_index)
                else:
                    raise RuntimeError(
                        f"unsupported Particle event flow mutation: {mutation.kind.value}"
                    )
                if flow.stable_id != flow_id:
                    raise RuntimeError("Particle event flow mutation changed stable identity")
                emitters = list(self._asset.emitters)
                emitters[emitter_index] = replace(
                    emitter, event_flows=tuple(flows)
                )
                self._asset = replace(self._asset, emitters=tuple(emitters))
                self._emitter_index = emitter_index
                if mutation.kind is GraphMutationKind.INSERT:
                    self._stage = f"event.{flow_id}"
                valid_stages = set(_STAGES) | {
                    f"event.{item.stable_id}" for item in flows
                }
                if self._stage not in valid_stages:
                    self._stage = "init"
                self._bind_stage()
                continue

            if element.kind is GraphElementKind.EMITTER:
                flush_emitter_models()
                index = self._emitter_index_by_id(element.stable_id)
                requested_index: Optional[int] = None
                if mutation.kind is GraphMutationKind.INSERT:
                    if index >= 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot insert Particle Graph emitter {element.stable_id}"
                        )
                    emitter = ParticleEmitterAsset.from_dict(
                        mutation.after,
                        "$.emitters[diff]",
                    )
                    if emitter.stable_id != element.stable_id:
                        raise RuntimeError("Particle emitter insertion changed stable identity")
                    emitters = list(self._asset.emitters)
                    target_index = max(
                        0,
                        min(int(mutation.after_index), len(emitters)),
                    )
                    emitters.insert(target_index, emitter)
                    requested_index = target_index
                elif mutation.kind is GraphMutationKind.REMOVE:
                    if index < 0 or len(self._asset.emitters) <= 1:
                        raise RuntimeError(
                            f"cannot remove Particle Graph emitter {element.stable_id}"
                        )
                    emitters = list(self._asset.emitters)
                    emitters.pop(index)
                elif mutation.kind is GraphMutationKind.UPDATE:
                    if index < 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot update Particle Graph emitter {element.stable_id}"
                        )
                    current = self._asset.emitters[index]
                    if set(mutation.after) == {"name"}:
                        emitter = replace(current, name=str(mutation.after["name"]))
                    elif set(mutation.after) == {"settings"}:
                        emitter = replace(
                            current,
                            settings=EmitterSettings.from_dict(
                                mutation.after["settings"],
                                "$.emitters[diff].settings",
                            ),
                        )
                    else:
                        emitter = ParticleEmitterAsset.from_dict(
                            mutation.after,
                            "$.emitters[diff]",
                        )
                    if emitter.stable_id != element.stable_id:
                        raise RuntimeError("Particle emitter update changed stable identity")
                    emitters = list(self._asset.emitters)
                    emitters[index] = emitter
                else:
                    raise RuntimeError(
                        f"unsupported Particle emitter mutation: {mutation.kind.value}"
                    )
                active_id = self._selected_emitter().stable_id
                self._asset = replace(self._asset, emitters=tuple(emitters))
                active_index = self._emitter_index_by_id(active_id)
                self._emitter_index = (
                    requested_index
                    if requested_index is not None
                    else active_index
                    if active_index >= 0
                    else min(self._emitter_index, len(self._asset.emitters) - 1)
                )
                self._bind_stage()
                continue

            if element.kind is GraphElementKind.DATA_INTERFACE:
                flush_emitter_models()
                emitter_id, interface_id = self._split_particle_element_id(
                    element.stable_id
                )
                emitter_index = self._emitter_index_by_id(emitter_id)
                if emitter_index < 0:
                    raise RuntimeError(
                        f"Particle Graph emitter no longer exists: {emitter_id}"
                    )
                emitter = self._asset.emitters[emitter_index]
                interface_index = next(
                    (
                        index
                        for index, interface in enumerate(emitter.data_interfaces)
                        if interface.stable_id == interface_id
                    ),
                    -1,
                )
                interfaces = list(emitter.data_interfaces)
                if mutation.kind is GraphMutationKind.INSERT:
                    if interface_index >= 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot insert Particle Data Interface {interface_id}"
                        )
                    interface = particle_data_interface_from_dict(mutation.after)
                    interfaces.insert(
                        max(0, min(int(mutation.after_index), len(interfaces))),
                        interface,
                    )
                elif mutation.kind is GraphMutationKind.UPDATE:
                    if interface_index < 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot update Particle Data Interface {interface_id}"
                        )
                    interface = particle_data_interface_from_dict(mutation.after)
                    interfaces[interface_index] = interface
                elif mutation.kind is GraphMutationKind.REMOVE:
                    if interface_index < 0:
                        raise RuntimeError(
                            f"Particle Data Interface no longer exists: {interface_id}"
                        )
                    interface = interfaces.pop(interface_index)
                else:
                    raise RuntimeError(
                        "unsupported Particle Data Interface mutation: "
                        f"{mutation.kind.value}"
                    )
                if interface.stable_id != interface_id:
                    raise RuntimeError(
                        "Particle Data Interface mutation changed stable identity"
                    )
                emitters = list(self._asset.emitters)
                emitters[emitter_index] = replace(
                    emitter,
                    data_interfaces=tuple(interfaces),
                )
                self._asset = replace(self._asset, emitters=tuple(emitters))
                self._emitter_index = emitter_index
                self._bind_stage()
                continue

            if element.kind is GraphElementKind.PARAMETER:
                flush_emitter_models()
                index = next(
                    (
                        index
                        for index, parameter in enumerate(self._asset.parameters)
                        if parameter.stable_id == element.stable_id
                    ),
                    -1,
                )
                if mutation.kind is GraphMutationKind.INSERT:
                    if index >= 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot insert Particle Graph parameter {element.stable_id}"
                        )
                    parameter = ParticleParameter.from_dict(
                        mutation.after,
                        "$.parameters[diff]",
                    )
                    if parameter.stable_id != element.stable_id:
                        raise RuntimeError("Particle parameter insertion changed stable identity")
                    parameters = list(self._asset.parameters)
                    target_index = max(
                        0,
                        min(int(mutation.after_index), len(parameters)),
                    )
                    parameters.insert(target_index, parameter)
                elif mutation.kind is GraphMutationKind.UPDATE:
                    if index < 0 or not isinstance(mutation.after, dict):
                        raise RuntimeError(
                            f"cannot update Particle Graph parameter {element.stable_id}"
                        )
                    parameter = ParticleParameter.from_dict(
                        mutation.after,
                        "$.parameters[diff]",
                    )
                    if parameter.stable_id != element.stable_id:
                        raise RuntimeError("Particle parameter update changed stable identity")
                    parameters = list(self._asset.parameters)
                    parameters[index] = parameter
                elif mutation.kind is GraphMutationKind.REMOVE:
                    if index < 0:
                        raise RuntimeError(
                            f"Particle Graph parameter no longer exists: {element.stable_id}"
                        )
                    if any(
                        node.properties.get("parameter") == element.stable_id
                        for emitter in self._asset.emitters
                        for document in (
                            emitter.init,
                            emitter.update,
                            emitter.collision_enter,
                            emitter.collision_stay,
                            emitter.collision_exit,
                            emitter.rendering,
                            *(flow.graph for flow in emitter.event_flows),
                        )
                        if document is not None
                        for node in document.nodes
                    ):
                        raise RuntimeError(
                            "Particle parameter removal must include its referencing nodes "
                            "in the same diff"
                        )
                    parameters = list(self._asset.parameters)
                    parameters.pop(index)
                elif mutation.kind is GraphMutationKind.MOVE:
                    if index < 0:
                        raise RuntimeError(
                            f"Particle Graph parameter no longer exists: "
                            f"{element.stable_id}"
                        )
                    target_index = int(mutation.after_index)
                    if target_index < 0 or target_index >= len(self._asset.parameters):
                        raise RuntimeError(
                            f"Particle Graph parameter move target is invalid: "
                            f"{target_index}"
                        )
                    parameters = list(self._asset.parameters)
                    parameter = parameters.pop(index)
                    parameters.insert(target_index, parameter)
                else:
                    raise RuntimeError(
                        f"unsupported Particle parameter mutation: {mutation.kind.value}"
                    )
                self._asset = replace(self._asset, parameters=tuple(parameters))
                self._bind_stage()
                continue

            if element.kind in {GraphElementKind.NODE, GraphElementKind.LINK}:
                emitter_id, canvas_id = self._split_particle_element_id(
                    element.stable_id
                )
                emitter_index = self._emitter_index_by_id(emitter_id)
                if emitter_index < 0:
                    raise RuntimeError(
                        f"Particle Graph emitter no longer exists: {emitter_id}"
                    )
                model = emitter_model(emitter_index)
                payload = mutation.after if isinstance(mutation.after, dict) else {}
                output_type = str(payload.get("type_id", ""))
                if not output_type and isinstance(mutation.before, dict):
                    output_type = str(mutation.before.get("type_id", ""))
                model.apply_authoring_mutation(
                    NodeGraphMutation(
                        NodeGraphMutationKind(mutation.kind.value),
                        NodeGraphElementKind(element.kind.value),
                        canvas_id,
                        before=mutation.before,
                        after=mutation.after,
                        before_index=mutation.before_index,
                        after_index=mutation.after_index,
                    )
                )
                if output_type.startswith("particle.output."):
                    rebind = True
                continue

            raise RuntimeError(
                "unsupported Particle Graph mutation: "
                f"{element.kind.value}/{mutation.kind.value}"
            )
        flush_emitter_models()
        if rebind:
            self._bind_stage()

    def on_graph_diff_applied(self, _diff: GraphActionDiff) -> None:
        self._graph_selection.refresh()
        self.request_live_preview_compile()

    def request_live_preview_compile(self, *, now_s: float | None = None) -> None:
        """Schedule a 150ms debounced in-memory live preview compilation without saving to disk."""
        import time

        self._live_preview_dirty_at = (
            float(time.monotonic()) if now_s is None else float(now_s)
        )

    def tick_live_preview_compile(
        self,
        *,
        now_s: float | None = None,
        force: bool = False,
    ) -> bool:
        """Run debounced save-free HIR/Kernel/GPU compilation and map node errors onto canvas borders."""
        import re
        import time
        from infernux.particle.gpu_backend import (
            GpuParticleCompileError,
            GpuParticleLowerer,
        )
        from infernux.particle.hir import ParticleCompileError, ParticleGraphCompiler
        from infernux.particle.kernel_ir import KernelCompileError, ParticleKernelLowerer

        if not force and self._live_preview_dirty_at is None:
            return False
        current_time = float(time.monotonic()) if now_s is None else float(now_s)
        if (
            not force
            and self._live_preview_dirty_at is not None
            and (current_time - self._live_preview_dirty_at) < self._live_preview_debounce_s
        ):
            return False
        self._live_preview_dirty_at = None

        try:
            draft_asset = self._asset
            if self._model is not None:
                emitter = self._emitter_with_model_documents(
                    self._selected_emitter(), self._model
                )
                emitters = list(draft_asset.emitters)
                emitters[self._emitter_index] = emitter
                draft_asset = replace(draft_asset, emitters=tuple(emitters))
            hir = ParticleGraphCompiler().compile(draft_asset)
            kernel = ParticleKernelLowerer().lower(hir)
            program = GpuParticleLowerer().lower(kernel)
            self._live_preview_hir = hir
            self._live_preview_kernel = kernel
            self._live_preview_program = program
            self._draft_compile_error = ""
            self._view.error_nodes.clear()
            if self._file_path:
                try:
                    from infernux.components.particle_system import ParticleSystem

                    self._live_preview_artifact = ParticleArtifactRegistry.publish_live_preview_asset(
                        draft_asset,
                        self._file_path,
                    )
                    ParticleSystem._refresh_idle_gpu_publications()
                except Exception as exc:
                    from infernux.debug import Debug

                    Debug.log_suppressed("ParticleGraphEditorPanel.live_preview", exc)
            return True
        except (
            ParticleCompileError,
            KernelCompileError,
            GpuParticleCompileError,
            ParticleGraphSchemaError,
            ValueError,
            TypeError,
        ) as exc:
            msg = str(exc)
            self._draft_compile_error = msg
            self._live_preview_program = None
            error_map: dict[str, str] = {}
            if self._model is not None:
                quoted_tokens = set(re.findall(r"'([^']*)'", msg))
                exc_uid = getattr(exc, "node_uid", None)
                for node in self._model.nodes:
                    raw_uid = self._model._document_uid(node.uid)
                    if (
                        (exc_uid and (node.uid == exc_uid or raw_uid == exc_uid))
                        or (node.uid in quoted_tokens)
                        or (raw_uid in quoted_tokens)
                    ):
                        error_map[node.uid] = msg
                if not error_map:
                    defs = getattr(self._model, "_definitions", None)
                    for node in self._model.nodes:
                        ndef = defs.get(node.type_id) if defs is not None else None
                        ntype = self._model.get_node_type(node)
                        label = (
                            getattr(ndef, "display_name", "")
                            or getattr(ndef, "title", "")
                            or getattr(ntype, "label", "")
                            or getattr(ntype, "display_name", "")
                        )
                        if label and label in msg:
                            iface = node.data.get("interface")
                            if iface is None or str(iface) in quoted_tokens:
                                error_map[node.uid] = msg
            self._view.error_nodes = error_map
            return False

    def _on_node_asset_reference(
        self, node_uid: str, field_id: str, asset_type: str, reference
    ) -> None:
        """View callback for asset-valued node inputs (tuned for the model)."""
        del asset_type
        try:
            self.set_node_asset_reference(node_uid, field_id, reference)
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            Debug.log_error(f"Particle Graph asset input edit failed: {exc}")

    @staticmethod
    def _node_asset_reference_items(
        _node_uid: str,
        _field_id: str,
        asset_type: str,
        query: str,
    ):
        return _builtin_mesh_picker_items(query) if asset_type == "Mesh" else ()

    def set_node_asset_reference(
        self, node_uid: str, property_name: str, file_path
    ) -> dict:
        """Edit an asset-valued node input through the live authoring model."""
        if self._model is None:
            raise RuntimeError("Particle Graph editor has no active authoring model")
        node = self._model.find_node(str(node_uid))
        if node is None:
            raise KeyError(f"Particle Graph node not found: {node_uid!r}")
        definition = self._definition_for_node(node)
        if definition is None:
            raise RuntimeError(
                f"Particle Graph node type is not registered: {node.type_id!r}"
            )
        key = str(property_name)
        field = next((item for item in definition.properties if item.id == key), None)
        asset_port = next(
            (
                item
                for item in definition.ports
                if item.id == key
                and item.direction is PortDirection.INPUT
                and item.kind is PortKind.VALUE
                and item.value_type is not None
                and item.value_type.value_type
                in {ValueType.TEXTURE2D, ValueType.MESH}
            ),
            None,
        )
        is_asset_reference = (
            field is not None
            and field.value_type.value_type is ValueType.ASSET_REF
        )
        if not is_asset_reference and asset_port is None:
            valid = [
                item.id
                for item in definition.properties
                if item.value_type.value_type is ValueType.ASSET_REF
            ]
            valid.extend(
                item.id
                for item in definition.ports
                if item.direction is PortDirection.INPUT
                and item.kind is PortKind.VALUE
                and item.value_type is not None
                and item.value_type.value_type
                in {ValueType.TEXTURE2D, ValueType.MESH}
            )
            raise KeyError(
                f"Particle Graph node {node_uid!r} has no asset property {key!r}; "
                f"valid properties: {valid}"
            )

        asset_type = (
            "Mesh"
            if key == "mesh"
            or (
                asset_port is not None
                and asset_port.value_type.value_type is ValueType.MESH
            )
            else "Texture"
            if asset_port is not None
            and asset_port.value_type.value_type is ValueType.TEXTURE2D
            else "Material"
        )
        candidate = file_path
        if candidate is None or (
            isinstance(candidate, dict)
            and not any(
                str(candidate.get(name) or "").strip()
                for name in ("guid", "path_hint", "builtin")
            )
        ):
            reference = AssetReference().to_dict()
            if node.data.get(key) == reference:
                return copy.deepcopy(reference)
            previous = copy.deepcopy(node.data.get(key))
            self._on_node_data_changed(node.uid, key, previous, reference)
            self._select_canvas_node(node.uid)
            stage = self._model.stage_for_uid(node.uid)
            if stage:
                self._select_stage(stage)
            return copy.deepcopy(reference)
        if asset_type == "Mesh":
            token = str(file_path).strip() if isinstance(file_path, str) else ""
            if token.startswith("builtin-mesh:"):
                candidate = {
                    "asset_type": "Mesh",
                    "builtin": token.removeprefix("builtin-mesh:"),
                }
            elif token in BUILTIN_MESH_NAMES:
                candidate = {"asset_type": "Mesh", "builtin": token}
        reference = _particle_asset_reference(asset_type, candidate).to_dict()
        if node.data.get(key) == reference:
            return copy.deepcopy(reference)

        previous = copy.deepcopy(node.data.get(key))
        self._on_node_data_changed(node.uid, key, previous, reference)
        self._select_canvas_node(node.uid)
        stage = self._model.stage_for_uid(node.uid)
        if stage:
            self._select_stage(stage)
        return copy.deepcopy(reference)

    @staticmethod
    def _data_interface_type_for_node(type_id: str):
        if type_id in {
            "particle.collision.sdf",
            "particle.sdf.sample_distance",
            "particle.sdf.sample_gradient",
        }:
            return SdfVolume
        if type_id == "particle.vector_field.sample":
            return VectorField
        if type_id == "particle.buffer.load":
            return ExternalTensorInterface
        return None

    def _emitter_index_for_id(self, emitter_id: str) -> int:
        emitter_id = str(emitter_id)
        index = next(
            (
                index
                for index, emitter in enumerate(self._asset.emitters)
                if emitter.stable_id == emitter_id
            ),
            -1,
        )
        if index < 0:
            raise KeyError(f"Particle emitter not found: {emitter_id!r}")
        return index

    @staticmethod
    def _new_data_interface(kind: str, name: str, **kwargs):
        clean_name = str(name or "").strip() or "Data Interface"
        norm = str(kind or "").strip().lower()
        if norm in {"vector_field", "vectorfield"}:
            return VectorField(stable_id=uuid.uuid4().hex, name=clean_name, **kwargs)
        if norm in {"sdf", "sdf_volume", "sdfvolume"}:
            return SdfVolume(stable_id=uuid.uuid4().hex, name=clean_name, **kwargs)
        if norm in {"external_tensor", "externaltensor", "externaltensorinterface"}:
            return ExternalTensorInterface(
                stable_id=uuid.uuid4().hex,
                name=clean_name,
                **kwargs,
            )
        raise ValueError(f"Unsupported Particle Data Interface kind: {kind!r}")

    def add_authoring_data_interface(self, kind: str, name: str, **kwargs) -> dict:
        """Add a VectorField, SdfVolume, or ExternalTensorInterface via Undo-backed graph diff."""
        self._sync_model_to_asset()
        emitter = self._selected_emitter()
        interface = self._new_data_interface(kind, name, **kwargs)
        element = GraphElementRef(
            GraphElementKind.DATA_INTERFACE,
            self._particle_element_id(emitter.stable_id, interface.stable_id),
        )
        if not self._execute_graph_mutations(
            f"Add Particle Data Interface ({interface.kind})",
            (
                GraphMutation(
                    GraphMutationKind.INSERT,
                    element,
                    after=interface.to_dict(),
                    after_index=len(emitter.data_interfaces),
                ),
            ),
            selection_after=(element,),
        ):
            raise RuntimeError("Particle Data Interface could not be created")
        return interface.to_dict()

    @staticmethod
    def _data_interface_reference(interface):
        return getattr(interface, "texture", None)

    @staticmethod
    def _data_interface_asset_contract(interface) -> str:
        if isinstance(interface, SdfVolume):
            return "Texture.SDF"
        if isinstance(interface, VectorField):
            return "Texture.VectorField"
        if isinstance(interface, ExternalTensorInterface):
            return "TensorBuffer.External"
        raise TypeError("unsupported Particle Data Interface")

    def add_authoring_emitter(self, name: str) -> dict:
        """Add an emitter through one undoable live-document transaction."""
        name = str(name).strip()
        if not name:
            raise ValueError("Particle emitter name cannot be empty")
        if any(emitter.name == name for emitter in self._asset.emitters):
            raise ValueError(f"Particle emitter name already exists: {name!r}")
        emitter = ParticleEmitterAsset(name=name)
        selected = GraphElementRef(GraphElementKind.EMITTER, emitter.stable_id)
        if not self._execute_graph_mutations(
            "Add particle emitter",
            (
                GraphMutation(
                    GraphMutationKind.INSERT,
                    selected,
                    after=emitter.to_dict(),
                    after_index=len(self._asset.emitters),
                ),
            ),
            selection_after=(selected,),
        ):
            raise RuntimeError("Particle emitter could not be created")
        self._stage = "init"
        return {
            "stable_id": emitter.stable_id,
            "name": emitter.name,
            "settings": emitter.settings.to_dict(),
        }

    def remove_authoring_emitter(self, emitter_id: str) -> dict:
        """Remove one emitter and its private lifecycle/event implementations."""
        if len(self._asset.emitters) <= 1:
            raise ValueError("Particle Graph must keep at least one emitter")
        emitter_id = str(emitter_id)
        emitter_index = next(
            (
                index
                for index, emitter in enumerate(self._asset.emitters)
                if emitter.stable_id == emitter_id
            ),
            -1,
        )
        if emitter_index < 0:
            raise KeyError(f"Particle emitter not found: {emitter_id!r}")

        self._sync_model_to_asset()
        removed_emitter = self._asset.emitters[emitter_index]
        if not self._execute_graph_mutations(
            "Remove particle emitter",
            (
                GraphMutation(
                    GraphMutationKind.REMOVE,
                    GraphElementRef(GraphElementKind.EMITTER, emitter_id),
                    before=removed_emitter.to_dict(),
                    before_index=emitter_index,
                ),
            ),
            selection_after=(),
        ):
            raise RuntimeError("Particle emitter could not be removed")
        return {
            "emitter": removed_emitter.to_dict(),
            "changed": True,
        }

    def add_authoring_parameter(
        self,
        name: str,
        value_type: str = "f32",
        default=None,
        *,
        exposed: bool = True,
        space: str = CoordinateSpace.NONE.value,
    ) -> dict:
        """Add one graph-level Blackboard parameter through the Undo path."""
        name = str(name).strip()
        if not name:
            raise ValueError("Particle parameter name cannot be empty")
        kind = ValueType(str(value_type))
        if kind not in _PARAMETER_VALUE_TYPES:
            raise ValueError(f"Unsupported Particle parameter type: {kind.value!r}")
        if default is None:
            default = _event_field_default(kind)
        edit = _PARTICLE_PARAMETER_POLICY.create(
            GraphParameterCollection(self._asset.parameters),
            name=name,
            value_type=TypeRef(kind, CoordinateSpace(str(space))),
            default=default,
            exposed=bool(exposed),
            writable=False,
        )
        parameter = edit.after
        if not isinstance(parameter, ParticleParameter):
            raise RuntimeError("Particle parameter policy returned an invalid value")
        selected = GraphElementRef(GraphElementKind.PARAMETER, parameter.stable_id)
        transaction = GraphParameterTransaction.begin(
            GraphParameterCollection(self._asset.parameters)
        ).create(parameter)
        if not self._execute_graph_parameter_transaction(
            "Add Particle Graph parameter",
            transaction,
            selection_after=(selected,),
        ):
            raise RuntimeError("Particle Graph parameter could not be created")
        return parameter.to_dict()

    def add_authoring_parameter_node(
        self,
        parameter_id: str,
        x: float,
        y: float,
        *,
        stage: str = "",
    ) -> dict:
        """Create a typed parameter node at a canvas position in one transaction."""
        if self._model is None:
            raise RuntimeError("Particle Graph editor has no active authoring model")
        parameter_id = str(parameter_id)
        parameter = GraphParameterCollection(self._asset.parameters).find(parameter_id)
        if parameter is None:
            raise KeyError(f"Particle parameter not found: {parameter_id!r}")
        if not math.isfinite(float(x)) or not math.isfinite(float(y)):
            raise ValueError("Particle Graph node position must be finite")
        if stage:
            target_stage = str(stage)
        else:
            # Use the same lane picker as add_node. stage_nearest_y used to
            # include inactive collision bands, so a drop on empty canvas
            # requested collision_enter and then failed the stage check.
            self._model.prepare_node_creation("")
            target_stage = self._model.stage_for_new_node(
                "particle.parameter", float(y)
            )
        valid_stages = set(_STAGES) | {
            f"event.{flow.stable_id}" for flow in self._selected_emitter().event_flows
        }
        if target_stage not in valid_stages:
            raise ValueError(f"Unknown Particle Graph stage: {target_stage!r}")

        before = self._model.capture_authoring_state()
        self._stage = target_stage
        self._model.set_authoring_stage(target_stage)
        self._model.prepare_node_creation(target_stage)
        node = self._model.add_node(
            "particle.parameter",
            float(x),
            float(y),
            parameter=parameter_id,
        )
        if self._model.stage_for_uid(node.uid) != target_stage:
            self._model.remove_node(node.uid)
            raise RuntimeError("Particle Graph created the parameter node in the wrong stage")
        selected = self._graph_element_from_view(GraphElementKind.NODE, node.uid)
        if not self._commit_node_graph_change(
            "Add Particle Graph parameter node",
            before,
            selection_after=(selected,),
        ):
            raise RuntimeError("Particle Graph parameter node could not be created")
        return {
            "uid": str(node.uid),
            "type_id": str(node.type_id),
            "stage": target_stage,
            "properties": copy.deepcopy(node.data),
        }

    def update_authoring_parameter(self, parameter_id: str, values: dict) -> dict:
        """Update a complete typed Blackboard field without changing its identity."""
        parameter_id = str(parameter_id)
        edit = _PARTICLE_PARAMETER_POLICY.update(
            GraphParameterCollection(self._asset.parameters),
            parameter_id,
            values,
        )
        current = edit.before
        updated = edit.after
        index = edit.index
        if not isinstance(current, ParticleParameter) or not isinstance(
            updated, ParticleParameter
        ):
            raise RuntimeError("Particle parameter policy returned an invalid value")
        if not edit.changed:
            return {**current.to_dict(), "changed": False}
        if (
            updated.value_type == current.value_type
            and not (current.writable and not updated.writable)
        ):
            selected = GraphElementRef(GraphElementKind.PARAMETER, parameter_id)
            transaction = GraphParameterTransaction.begin(
                GraphParameterCollection(self._asset.parameters)
            ).update(updated)
            if not self._execute_graph_parameter_transaction(
                "Edit Particle Graph parameter",
                transaction,
                merge_key=f"particle_parameter:{parameter_id}",
                selection_after=(selected,),
            ):
                raise RuntimeError("Particle Graph parameter could not be updated")
            return {**updated.to_dict(), "changed": True}
        parameters = list(self._asset.parameters)
        parameters[index] = updated
        parameter_asset = replace(self._asset, parameters=tuple(parameters))
        emitters = self._asset.emitters
        if updated.value_type != current.value_type:
            emitters = self._rebuild_parameter_dependencies(
                parameter_asset,
                parameter_id,
            )
        if current.writable and not updated.writable:
            emitters = tuple(
                self._remove_parameter_store_nodes(emitter, parameter_id)
                for emitter in emitters
            )
        before_asset = self._asset
        after_asset = replace(
            self._asset,
            parameters=tuple(parameters),
            emitters=emitters,
        )
        graph_mutations = self._graph_mutations_between(before_asset, after_asset)
        selected = GraphElementRef(GraphElementKind.PARAMETER, parameter_id)
        transaction = GraphParameterTransaction.begin(
            GraphParameterCollection(self._asset.parameters)
        ).update(updated)
        if not self._execute_graph_parameter_transaction(
            "Edit Particle Graph parameter",
            transaction,
            mutations_before=graph_mutations,
            selection_after=(selected,),
        ):
            raise RuntimeError("Particle Graph parameter could not be updated")
        return {**updated.to_dict(), "changed": True}

    def remove_authoring_parameter(self, parameter_id: str) -> dict:
        """Remove a Blackboard field and every node that references it."""
        parameter_id = str(parameter_id)
        parameters = GraphParameterCollection(self._asset.parameters)
        removed = parameters.require(parameter_id)
        if not isinstance(removed, ParticleParameter):
            raise RuntimeError("Particle parameter collection contains an invalid value")
        before_asset = self._asset
        emitters = tuple(
            self._remove_parameter_nodes(emitter, parameter_id)
            for emitter in self._asset.emitters
        )
        after_asset = replace(
            self._asset,
            parameters=tuple(
                parameter
                for parameter in self._asset.parameters
                if parameter.stable_id != parameter_id
            ),
            emitters=emitters,
        )
        graph_mutations = self._graph_mutations_between(before_asset, after_asset)
        transaction = GraphParameterTransaction.begin(parameters).delete(parameter_id)
        if not self._execute_graph_parameter_transaction(
            "Remove Particle Graph parameter",
            transaction,
            mutations_before=graph_mutations,
            selection_after=(),
        ):
            raise RuntimeError("Particle Graph parameter could not be removed")
        return {**removed.to_dict(), "changed": True}

    def _rebuild_parameter_dependencies(
        self,
        parameter_asset: ParticleGraphAsset,
        parameter_id: str,
    ) -> tuple[ParticleEmitterAsset, ...]:
        """Re-resolve every node whose schema depends on one parameter."""
        old_definitions = particle_graph_node_definitions(self._asset)
        new_definitions = particle_graph_node_definitions(parameter_asset)
        rebuilt_emitters = []
        for emitter in self._asset.emitters:
            model = ParticleEmitterGraphAuthoringModel(
                emitter,
                definition_set=old_definitions,
            )
            affected = [
                node.uid
                for node in model.nodes
                if node.type_id in {"particle.parameter", "particle.parameter.set"}
                and str(node.data.get("parameter", "")) == parameter_id
            ]
            if affected:
                model.set_definition_set_resolver(
                    lambda _model, _node, definitions=new_definitions: definitions
                )
                model.rebuild_nodes({}, affected_node_uids=affected)
                emitter = self._emitter_with_model_documents(emitter, model)
            rebuilt_emitters.append(emitter)
        return tuple(rebuilt_emitters)

    @staticmethod
    def _remove_parameter_nodes(
        emitter: ParticleEmitterAsset, parameter_id: str, *, stores_only: bool = False
    ) -> ParticleEmitterAsset:
        node_types = {"particle.parameter.set"} if stores_only else {
            "particle.parameter", "particle.parameter.set"
        }

        def remove_references(document):
            if document is None:
                return None
            node_ids = {
                node.uid
                for node in document.nodes
                if node.type_id in node_types
                and node.properties.get("parameter") == parameter_id
            }
            if node_ids:
                return replace(
                    document,
                    nodes=tuple(node for node in document.nodes if node.uid not in node_ids),
                    links=tuple(
                        link
                        for link in document.links
                        if link.source_node not in node_ids and link.target_node not in node_ids
                    ),
                )
            return document

        updates = {stage: remove_references(getattr(emitter, stage)) for stage in _STAGES}
        updates["event_flows"] = tuple(
            replace(flow, graph=remove_references(flow.graph))
            for flow in emitter.event_flows
        )
        return replace(emitter, **updates)

    @staticmethod
    def _remove_parameter_store_nodes(
        emitter: ParticleEmitterAsset, parameter_id: str
    ) -> ParticleEmitterAsset:
        return ParticleGraphEditorPanel._remove_parameter_nodes(
            emitter, parameter_id, stores_only=True
        )

    @staticmethod
    def _decode_event_fields(
        fields: list[dict], *, require_stable_ids: bool
    ) -> tuple[ParticleEventField, ...]:
        decoded_fields = []
        expected = {"stable_id", "name", "type", "default"} if require_stable_ids else {
            "name",
            "type",
            "default",
        }
        for index, field in enumerate(fields):
            if type(field) is not dict or set(field) != expected:
                required = ", ".join(sorted(expected))
                raise ValueError(f"event field {index} requires {required}")
            field_name = str(field["name"]).strip()
            if not field_name:
                raise ValueError(f"event field {index} name cannot be empty")
            stable_id = str(field.get("stable_id", "")).strip()
            if not stable_id:
                stable_id = uuid.uuid4().hex
            decoded_fields.append(
                ParticleEventField(
                    stable_id,
                    field_name,
                    TypeRef.from_dict(field["type"]),
                    copy.deepcopy(field["default"]),
                )
            )
        if len({field.stable_id for field in decoded_fields}) != len(decoded_fields):
            raise ValueError("event field stable IDs must be unique")
        return tuple(decoded_fields)

    def add_event_type(
        self,
        name: str,
        queue_capacity: int,
        fields: list[dict],
    ) -> dict:
        """Add one typed event schema through the live document and Undo stack."""
        self._sync_model_to_asset()
        decoded_fields = self._decode_event_fields(
            fields, require_stable_ids=False
        )
        event_type = ParticleEventType(
            uuid.uuid4().hex,
            str(name).strip(),
            int(queue_capacity),
            decoded_fields,
        )
        selected = GraphElementRef(
            GraphElementKind.EVENT_TYPE, event_type.stable_id
        )
        if not self._execute_graph_mutations(
            "Add Particle Graph event type",
            (
                GraphMutation(
                    GraphMutationKind.INSERT,
                    selected,
                    after=event_type.to_dict(),
                    after_index=len(self._asset.event_types),
                ),
            ),
            selection_after=(selected,),
        ):
            raise RuntimeError("Particle Graph event type could not be created")
        return event_type.to_dict()

    def add_authoring_event_flow(
        self,
        event_type_id: str,
        x: float | None = None,
        y: float | None = None,
    ) -> dict:
        """Create one empty Active Event flow on the active emitter."""
        self._sync_model_to_asset()
        event_type_id = str(event_type_id)
        if (x is None) != (y is None):
            raise ValueError("Particle event root position requires both x and y")
        if x is not None and (
            not math.isfinite(float(x)) or not math.isfinite(float(y))
        ):
            raise ValueError("Particle event root position must be finite")
        event_type = next(
            (
                value
                for value in self._asset.event_types
                if value.stable_id == event_type_id
            ),
            None,
        )
        if event_type is None:
            raise KeyError(f"Particle event not found: {event_type_id!r}")
        emitter = self._selected_emitter()
        flow_id = uuid.uuid4().hex
        stage = f"event.{flow_id}"
        graph = default_event_graph(event_type_id)
        if x is not None:
            event_origin_y = ParticleEmitterGraphAuthoringModel.event_stage_canvas_origin(
                len(emitter.event_flows)
            )
            graph = replace(
                graph,
                nodes=tuple(
                    replace(
                        node,
                        position=(float(x), float(y) - event_origin_y),
                    )
                    if node.uid == "root.event"
                    else node
                    for node in graph.nodes
                ),
            )
        flow = ParticleEventFlow(flow_id, graph)
        root_uid = f"{stage}::root.event"
        selected = GraphElementRef(
            GraphElementKind.NODE,
            self._particle_element_id(emitter.stable_id, root_uid),
        )
        flow_ref = GraphElementRef(
            GraphElementKind.EVENT_FLOW,
            self._particle_element_id(emitter.stable_id, flow_id),
        )
        self._stage = stage
        if not self._execute_graph_mutations(
            "Add Particle Graph Active Event",
            (
                GraphMutation(
                    GraphMutationKind.INSERT,
                    flow_ref,
                    after=flow.to_dict(),
                    after_index=len(emitter.event_flows),
                ),
            ),
            selection_after=(selected,),
        ):
            self._stage = "init"
            raise RuntimeError("Particle Graph Active Event flow could not be created")
        return {"event_id": event_type_id, "flow_id": flow_id, "created": True}

    def _rebuild_event_dependencies(
        self,
        event_asset: ParticleGraphAsset,
        event_id: str,
        *,
        clear_event: bool = False,
    ) -> tuple[ParticleEmitterAsset, ...]:
        """Re-resolve every Active/Trigger node that uses one event schema."""
        old_definitions = particle_graph_node_definitions(self._asset)
        new_definitions = particle_graph_node_definitions(event_asset)
        rebuilt_emitters = []
        for emitter in self._asset.emitters:
            model = ParticleEmitterGraphAuthoringModel(
                emitter,
                definition_set=old_definitions,
            )
            affected = [
                node.uid
                for node in model.nodes
                if node.type_id in {
                    PARTICLE_EVENT_ACTIVE_TYPE_ID,
                    PARTICLE_EVENT_TRIGGER_TYPE_ID,
                }
                and str(node.data.get("event", "")) == event_id
            ]
            if affected:
                model.set_definition_set_resolver(
                    lambda _model, _node, definitions=new_definitions: definitions
                )
                model.rebuild_nodes(
                    (
                        {node_uid: {"event": ""} for node_uid in affected}
                        if clear_event
                        else {}
                    ),
                    affected_node_uids=affected,
                )
                emitter = self._emitter_with_model_documents(emitter, model)
            rebuilt_emitters.append(emitter)
        return tuple(rebuilt_emitters)

    def update_event_type(
        self,
        event_type_id: str,
        name: str,
        queue_capacity: int,
        fields: list[dict],
    ) -> dict:
        """Update one event schema without changing its stable identity."""
        self._sync_model_to_asset()
        event_type_id = str(event_type_id)
        index = next(
            (
                index
                for index, value in enumerate(self._asset.event_types)
                if value.stable_id == event_type_id
            ),
            -1,
        )
        if index < 0:
            raise KeyError(f"Particle event type not found: {event_type_id!r}")
        previous = self._asset.event_types[index]
        decoded_fields = self._decode_event_fields(fields, require_stable_ids=True)
        updated = ParticleEventType(
            previous.stable_id,
            str(name).strip(),
            int(queue_capacity),
            decoded_fields,
        )
        if updated == previous:
            return {**updated.to_dict(), "changed": False}

        event_types = list(self._asset.event_types)
        event_types[index] = updated
        event_asset = replace(
            self._asset,
            event_types=tuple(event_types),
        )
        emitters = self._rebuild_event_dependencies(
            event_asset,
            previous.stable_id,
        )
        before_asset = self._asset
        after_asset = replace(
            self._asset, event_types=tuple(event_types), emitters=emitters
        )
        graph_mutations = self._graph_mutations_between(before_asset, after_asset)
        selected = GraphElementRef(GraphElementKind.EVENT_TYPE, event_type_id)
        if not self._execute_graph_mutations(
            "Edit Particle Graph event type",
            (
                *graph_mutations,
                GraphMutation(
                    GraphMutationKind.UPDATE,
                    selected,
                    before=previous.to_dict(),
                    after=updated.to_dict(),
                    before_index=index,
                    after_index=index,
                ),
            ),
            selection_after=(selected,),
        ):
            raise RuntimeError("Particle Graph event type could not be updated")
        return {**updated.to_dict(), "changed": True}

    def remove_event_type(self, event_type_id: str) -> dict:
        """Remove an event schema while preserving every reusable event node."""
        self._sync_model_to_asset()
        event_type = next(
            (
                value
                for value in self._asset.event_types
                if value.stable_id == str(event_type_id)
            ),
            None,
        )
        if event_type is None:
            raise KeyError(f"Particle event type not found: {event_type_id!r}")
        before_asset = self._asset
        remaining_event_types = tuple(
            value
            for value in self._asset.event_types
            if value.stable_id != event_type.stable_id
        )
        # Keep a field-less schema only while rebuilding nodes. The strict
        # asset cannot temporarily reference a removed event from an Active
        # Event flow, so nodes are first migrated to event="" and the event is
        # removed from the final asset immediately afterwards.
        rebuild_event_types = tuple(
            ParticleEventType(
                value.stable_id,
                value.name,
                value.queue_capacity,
                (),
            )
            if value.stable_id == event_type.stable_id
            else value
            for value in self._asset.event_types
        )
        event_asset = replace(self._asset, event_types=rebuild_event_types)
        emitters = self._rebuild_event_dependencies(
            event_asset,
            event_type.stable_id,
            clear_event=True,
        )
        after_asset = replace(
            self._asset,
            emitters=tuple(emitters),
            event_types=remaining_event_types,
        )
        graph_mutations = self._graph_mutations_between(before_asset, after_asset)
        if not self._execute_graph_mutations(
            "Remove Particle Graph event type",
            (
                *graph_mutations,
                GraphMutation(
                    GraphMutationKind.REMOVE,
                    GraphElementRef(
                        GraphElementKind.EVENT_TYPE, event_type.stable_id
                    ),
                    before=event_type.to_dict(),
                    before_index=self._asset.event_types.index(event_type),
                ),
            ),
            selection_after=(),
        ):
            raise RuntimeError("Particle Graph event type could not be removed")
        return event_type.to_dict()

    def reload_from_disk(self) -> bool:
        """Reload the document after a successful save."""
        document = self._particle_document()
        if document is not None and document.is_dirty:
            raise RuntimeError("Particle Graph must be saved before it can be reloaded")
        if not self._file_path:
            raise RuntimeError("Particle Graph has no source file to reload")
        reloaded = self.open_document_resource_immediate(self._file_path)
        if reloaded:
            self._persist_panel_state()
        return reloaded

    def _selected_emitter(self) -> ParticleEmitterAsset:
        return self._asset.emitters[self._emitter_index]

    def _definition_for_node(self, node):
        if self._model is not None:
            return self._model.definition_for_node(node)
        return COMMON_NODE_REGISTRY.get(node.type_id) if node is not None else None

    def _replace_emitter(self, emitter: ParticleEmitterAsset) -> None:
        emitters = list(self._asset.emitters)
        emitters[self._emitter_index] = emitter
        self._asset = replace(self._asset, emitters=tuple(emitters))

    def _bind_stage(self) -> None:
        self._model = ParticleEmitterGraphAuthoringModel(
            self._selected_emitter(),
            definition_set=particle_graph_node_definitions(self._asset),
        )
        self._model.set_definition_set_resolver(
            self._resolve_dynamic_particle_definitions
        )
        self._model.set_authoring_stage(self._stage)
        self._bind_node_graph_model(self._model)

    def _sync_model_to_asset(self) -> None:
        if self._model is None:
            return
        emitter = self._selected_emitter()
        documents = self._model.to_documents()
        updates = {
            stage: documents[stage]
            for stage in _STAGES
            if stage in documents and getattr(emitter, stage) != documents[stage]
        }
        event_flows = tuple(
            replace(flow, graph=documents.get(f"event.{flow.stable_id}", flow.graph))
            for flow in emitter.event_flows
        )
        if event_flows != emitter.event_flows:
            updates["event_flows"] = event_flows
        if updates:
            self._replace_emitter(replace(emitter, **updates))

    def _select_stage(self, stage: str) -> None:
        valid = set(_STAGES) | {
            f"event.{flow.stable_id}" for flow in self._selected_emitter().event_flows
        }
        if stage not in valid or stage == self._stage:
            return
        self._stage = stage
        if self._model is not None:
            self._model.set_authoring_stage(stage)

    def _select_emitter(self, index: int) -> None:
        if not 0 <= index < len(self._asset.emitters):
            return
        target_id = self._asset.emitters[index].stable_id
        if index != self._emitter_index:
            self._cancel_node_graph_drag()
            self._sync_model_to_asset()
        self._select_particle_element(
            GraphElementKind.EMITTER,
            target_id,
            reason="particle_graph_emitter_selected",
            record_history=True,
        )
        # SelectionService is authoritative. Its projection normally performs
        # the rebind synchronously; retain this fallback for an already-current
        # global selection projected into a newly opened panel.
        if index != self._emitter_index:
            self._emitter_index = index
            self._bind_stage()

    def _select_event_type(self, event_type_id: str, *, focus_name: bool = False) -> None:
        if not any(
            item.stable_id == str(event_type_id) for item in self._asset.event_types
        ):
            return
        self._select_particle_element(
            GraphElementKind.EVENT_TYPE,
            str(event_type_id),
            reason="particle_graph_event_type_selected",
            record_history=True,
        )
        if focus_name:
            self._focus_detail_name = "event_type"

    def _refresh_shader_definitions_if_needed(self) -> None:
        generation = get_shader_property_generation()
        if generation == self._shader_definition_generation:
            return
        self._cancel_node_graph_drag()
        self._sync_model_to_asset()
        self._shader_definition_generation = generation
        self._bind_stage()

    def on_render_content(self, ctx) -> None:
        self._refresh_shader_definitions_if_needed()
        self.tick_live_preview_compile()
        super().on_render_content(ctx)

    def open_document_resource_immediate(self, file_path: str) -> bool:
        try:
            asset = ParticleGraphAsset.load(file_path)
        except (OSError, json.JSONDecodeError, ParticleGraphSchemaError, ValueError) as exc:
            Debug.log_error(f"Failed to open Particle Graph '{file_path}': {exc}")
            return False
        self._asset = asset
        self._file_path = resolved_path(file_path)
        self._emitter_index = 0
        self._stage = "init"
        self._draft_compile_error = ""
        self._bind_stage()
        self._replace_particle_document(resource_path=self._file_path, dirty=False)
        self._graph_selection.clear(record_history=False)
        return True

    def resource_moved(
        self,
        *,
        document_id: str,
        source_path: str,
        destination_path: str,
        guid: str,
    ) -> None:
        del source_path, guid
        if document_id != self.document_id:
            return
        self._file_path = resolved_path(destination_path)
        self._persist_panel_state()

    def _save_to(self, file_path: str) -> bool:
        result = self._authoring_document_controller.confirm_save_as(file_path)
        if result.accepted:
            self._draft_compile_error = ""
        elif result.message:
            self._report_save_failure(result.message)
        return result.accepted

    def _show_save_as_dialog(self) -> bool:
        safe_name = (self._asset.name or "ParticleGraph").replace(" ", "_")
        if not self._save_as_dialog.request(
            title="Save Particle Graph",
            extension="particlegraph",
            default_name=safe_name,
            current_path=self._file_path,
            save_callback=self._save_to,
            cancel_callback=self._cancel_pending_save,
        ):
            Debug.log_warning(
                "[ParticleGraphEditor] No project root set - cannot save Particle Graph."
            )
            return False
        return True

    def _do_save(self) -> bool:
        return self._request_document_save(save_as=False)

    def _request_document_save(self, *, save_as: bool) -> bool:
        from infernux.engine.interaction import DocumentRegistry

        document = self._particle_document()
        if document is None:
            return False
        result = DocumentRegistry.instance().request_save(
            document.document_id,
            save_as=save_as,
        )
        if not result.accepted and result.message:
            self._report_save_failure(result.message)
        return result.accepted

    def request_authoring_save_as(self, ticket):
        return self._authoring_document_controller.begin_save_as(ticket, self._show_save_as_dialog)

    def capture_authoring_save_snapshot(self, target: str):
        from functools import partial
        from infernux.engine.interaction import (
            AuthoringAssetSnapshot,
            document_content_token,
        )

        self._sync_model_to_asset()
        normalized = resolved_path(target)
        if not normalized:
            raise ValueError("Particle Graph save target is invalid")
        title = os.path.splitext(os.path.basename(normalized))[0]
        document = copy.deepcopy(self._asset.to_dict())
        document["name"] = title
        asset = ParticleGraphAsset.from_dict(document)
        from infernux.core.asset_types import read_meta_guid

        try:
            prepared = ParticleArtifactRegistry.prepare_graph_asset(
                asset, normalized, guid=read_meta_guid(normalized)
            )
        except Exception as exc:
            self._report_save_failure(str(exc))
            raise
        self._draft_compile_error = ""
        return AuthoringAssetSnapshot(
            normalized,
            prepared.source_text,
            document_content_token(asset.to_dict()),
            title,
            prepared,
            submit_write=partial(ParticleArtifactRegistry.submit_prepared_graph, prepared),
        )

    def publish_authoring_save_snapshot(self, snapshot) -> str:
        prepared = snapshot.payload
        if not isinstance(prepared, PreparedParticleGraphArtifact):
            raise TypeError("Particle Graph save snapshot has no prepared AOT artifact")

        ParticleArtifactRegistry.require_current_graph_publication(prepared)
        self._asset = replace(self._asset, name=snapshot.title)
        self._file_path = snapshot.target_path
        self._draft_compile_error = ""
        self._persist_panel_state()

        publication_error = ""
        try:
            from infernux.core.assets import AssetManager

            result = AssetManager.reimport_asset(snapshot.target_path)
            if not result:
                result = AssetManager.import_asset(snapshot.target_path)
            if not result:
                publication_error = str(
                    getattr(result, "error", "")
                    or f"Particle Graph publication failed: {snapshot.target_path}"
                )
        except Exception as exc:
            publication_error = str(exc)
        if publication_error:
            self._report_save_failure(publication_error)
        return publication_error

    def _report_save_failure(self, message: str) -> None:
        text = str(message or "").strip() or "Particle Graph save failed"
        self._draft_compile_error = text
        Debug.log_error(f"[ParticleGraphEditor] {text}")

    def current_authoring_content_token(self) -> str:
        from infernux.engine.interaction import document_content_token

        self._sync_model_to_asset()
        return document_content_token(self._asset.to_dict())

    def discard(self, *, document_id: str) -> bool:
        if document_id != self.document_id:
            return False
        return self._discard_unsaved_changes()

    def _cancel_pending_save(self) -> None:
        self._authoring_document_controller.cancel_pending_save()

    def _discard_unsaved_changes(self) -> bool:
        if self._file_path:
            try:
                asset = ParticleGraphAsset.load(self._file_path)
            except (
                OSError,
                json.JSONDecodeError,
                ParticleGraphSchemaError,
                ValueError,
            ) as exc:
                Debug.log_error(
                    f"Failed to discard Particle Graph '{self._file_path}': {exc}"
                )
                return False
            self._asset = asset
            self._emitter_index = 0
            self._stage = "init"
            self._draft_compile_error = ""
            self._bind_stage()
            self._graph_selection.clear(record_history=False)
            self._persist_panel_state()
            return True
        self._asset = ParticleGraphAsset()
        self._emitter_index = 0
        self._stage = "init"
        self._draft_compile_error = ""
        self._bind_stage()
        # The registry commits revision rollback after this model restore.
        self._graph_selection.clear(record_history=False)
        self._persist_panel_state()
        return True

    def _snapshot(self) -> dict:
        self._sync_model_to_asset()
        return {
            "asset": copy.deepcopy(self._asset.to_dict()),
            "emitter_index": self._emitter_index,
            "stage": self._stage,
            "selected_parameter_id": self._selected_parameter_id,
            "document_revision": (
                self._particle_document().revision
                if self._particle_document() is not None
                else 0
            ),
        }



__all__ = ["ParticleGraphEditorPanel"]
