"""Undo/Redo system for Infernux editor.

All public symbols are re-exported here.
"""

from __future__ import annotations

# -- Base --
from infernux.engine.undo._base import (
    UndoCommand,
    CompoundCommand,
    LambdaCommand,
    _snapshot_value,
    capture_write_barrier_value,
    safe_values_equal,
)

# -- Helpers (private, but some are imported externally) --
from infernux.engine.undo._helpers import (
    _bump_inspector_structure,
    _bump_inspector_values,
    _destroy_game_object_immediately,
    _get_active_scene,
    _resolve_target,
    _resolve_live_ref,
)

# -- Property commands --
from infernux.engine.undo._property_commands import (
    SetPropertyCommand,
    BuiltinPropertyCommand,
    ComponentFieldDeltaCommand,
    MaterialParamDeltaCommand,
    try_apply_material_document_delta,
    GenericComponentCommand,
    PythonComponentDocumentCommand,
    MaterialDocumentCommand,
    ResourceDocumentCommand,
    SetMaterialSlotCommand,
    SceneEnvironmentCommand,
)

# -- Structural commands --
from infernux.engine.undo._structural_commands import (
    CreateGameObjectCommand,
    DeleteGameObjectCommand,
    DeleteGameObjectsCommand,
    ReparentCommand,
    MoveGameObjectCommand,
    SceneHierarchyLayoutCommand,
    CrossSceneHierarchyMoveCommand,
    AdditiveSceneResidencyCommand,
    GlobalContextCommand,
    GlobalFocusCommand,
    GlobalSelectionCommand,
    PrefabModeCommand,
    PrefabApplyOverridesCommand,
    PrefabUnpackCommand,
    PrefabRevertCommand,
)

from infernux.engine.undo._asset_commands import (
    ProjectAssetCreateCommand,
    ProjectPrefabCreateCommand,
    EditableDocumentDraftCommand,
    ImportSettingsDraftCommand,
    ProjectAssetCopyCommand,
    ProjectAssetDeleteCommand,
    ProjectAssetMoveCommand,
    ProjectAssetMoveBatchCommand,
    ProjectAssetPasteCommand,
    ProjectAssetRenameCommand,
    ProjectAssetTextCommand,
)

from infernux.engine.undo._timeline_commands import (
    TimelineInsertKeyframeCommand,
    TimelinePropertyCommand,
    TimelineRemoveKeyframeCommand,
)

from infernux.engine.undo._graph_commands import GraphDiffCommand
from infernux.engine.undo._document_commands import AuthoringDocumentSnapshotCommand

# -- Component commands --
from infernux.engine.undo._component_commands import (
    AddComponentTransactionCommand,
    AddNativeComponentCommand,
    RemoveNativeComponentCommand,
    AddPyComponentCommand,
    RemovePyComponentCommand,
    RemoveComponentsCommand,
    ReorderComponentsCommand,
)

# -- Manager --
from infernux.engine.undo._manager import UndoManager

# -- Snapshots --
from infernux.engine.undo._snapshots import (
    _SNAPSHOT_REGISTRY,
    _resolve_and_snap,
    _resolve_and_restore,
    snapshot_live_game_object,
    restore_live_game_object,
    snapshot_live_transform,
    restore_live_transform,
    snapshot_live_native_component,
    restore_live_native_component,
    snapshot_live_py_component,
    restore_live_py_component,
    snapshot_live_renderstack_component,
    restore_live_renderstack_component,
    _get_live_game_object,
    _get_live_transform,
    _get_nth_live_native_component,
    _get_nth_live_py_component,
)

# -- RenderStack --
from infernux.engine.undo._renderstack import (
    RenderStackFieldCommand,
    RenderStackEffectSlotsCommand,
    RenderStackSetPipelineCommand,
)

# -- Recreate --
from infernux.engine.undo._recreate import (
    _recreate_game_object_from_document,
)

__all__ = [
    "UndoCommand", "CompoundCommand", "LambdaCommand",
    "capture_write_barrier_value", "safe_values_equal",
    "SetPropertyCommand", "BuiltinPropertyCommand",
    "ComponentFieldDeltaCommand", "MaterialParamDeltaCommand", "try_apply_material_document_delta",
    "GenericComponentCommand", "PythonComponentDocumentCommand", "MaterialDocumentCommand", "ResourceDocumentCommand", "SetMaterialSlotCommand", "SceneEnvironmentCommand",
    "CreateGameObjectCommand", "DeleteGameObjectCommand", "DeleteGameObjectsCommand",
    "ReparentCommand", "MoveGameObjectCommand", "SceneHierarchyLayoutCommand", "CrossSceneHierarchyMoveCommand", "AdditiveSceneResidencyCommand",
    "GlobalContextCommand", "GlobalFocusCommand", "GlobalSelectionCommand", "PrefabModeCommand", "PrefabApplyOverridesCommand", "PrefabUnpackCommand",
    "PrefabRevertCommand",
    "ProjectAssetCreateCommand", "ProjectPrefabCreateCommand", "ProjectAssetRenameCommand",
    "ProjectAssetTextCommand",
    "ImportSettingsDraftCommand",
    "ProjectAssetDeleteCommand",
    "ProjectAssetCopyCommand",
    "ProjectAssetMoveCommand",
    "ProjectAssetMoveBatchCommand",
    "ProjectAssetPasteCommand",
    "TimelineInsertKeyframeCommand",
    "TimelinePropertyCommand",
    "TimelineRemoveKeyframeCommand",
    "GraphDiffCommand",
    "AuthoringDocumentSnapshotCommand",
    "AddComponentTransactionCommand",
    "AddNativeComponentCommand", "RemoveNativeComponentCommand",
    "AddPyComponentCommand", "RemovePyComponentCommand",
    "RemoveComponentsCommand",
    "ReorderComponentsCommand",
    "UndoManager",
    "RenderStackFieldCommand", "RenderStackEffectSlotsCommand", "RenderStackSetPipelineCommand",
]
