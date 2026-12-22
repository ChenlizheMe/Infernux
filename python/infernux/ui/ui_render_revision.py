"""Independent revisions for UI draw content and input eligibility."""

from __future__ import annotations

from enum import Enum

from infernux.components.fields import (
    FieldType, get_raw_field_value, get_serialized_fields, normalize_runtime_field_value,
)
from infernux.lib import _Infernux


_runtime_ui_revision = 1
_shared_visual_revision = 1
_resource_binding_revision = 1
_hit_policy_revision = 1


def _mark_hit_policy_dirty() -> None:
    """Eligibility/clipping changed; tint animations do not enter this domain."""
    global _hit_policy_revision
    _hit_policy_revision += 1


def _get_hit_policy_revision() -> int:
    return _hit_policy_revision


_RECT_VEC2_PROPERTIES = frozenset({
    "anchored_position", "size_delta", "anchor_min", "anchor_max", "offset_min", "offset_max",
})


def is_unchanged_ui_value(instance, name: str, value) -> bool:
    """Compare scalar and declared color/vector values before publishing UI edits."""
    if name.startswith("_"):
        return False
    layout = instance.__dict__.get("_native_rect_layout")
    if layout is not None:
        if name in _RECT_VEC2_PROPERTIES:
            current = getattr(layout, name)
            if hasattr(value, "x") and hasattr(value, "y"):
                return current.x == value.x and current.y == value.y
            if isinstance(value, (tuple, list)) and len(value) == 2:
                return current.x == float(value[0]) and current.y == float(value[1])
            return False
        if name == "anchored_position3d":
            current = layout.anchored_position3d
            if hasattr(value, "x") and hasattr(value, "y") and hasattr(value, "z"):
                return current.x == value.x and current.y == value.y and current.z == value.z
            if isinstance(value, (tuple, list)) and len(value) == 3:
                return current.x == float(value[0]) and current.y == float(value[1]) and current.z == float(value[2])
            return False
    try:
        previous = get_raw_field_value(instance, name)
    except (AttributeError, KeyError):
        return False
    if isinstance(value, (str, bytes, int, float, bool, type(None), Enum)):
        if type(previous) in (int, float) and type(value) in (int, float):
            return previous == value
        return type(previous) is type(value) and previous == value
    # An in-place edit may be written back through the same mutable object.
    if previous is value:
        return False
    metadata = get_serialized_fields(type(instance)).get(name)
    if metadata is None:
        return False
    if metadata.field_type == FieldType.COLOR:
        return previous == normalize_runtime_field_value(value, metadata)
    axes = {FieldType.VEC2: "xy", FieldType.VEC3: "xyz", FieldType.VEC4: "xyzw"}.get(metadata.field_type)
    if axes is None:
        return False
    normalized = normalize_runtime_field_value(value, metadata)
    return all(getattr(previous, axis) == getattr(normalized, axis) for axis in axes)


def mark_runtime_ui_dirty(element=None, *, binding: bool = False, subtree: bool = False,
                          alpha_only: bool = False) -> int:
    """Publish an element edit, or an inherited/global visual change.

    An element edit preserves other elements' extracted draw parameters.
    Callers without an element (Canvas, Group, resource/tool invalidation)
    invalidate shared parameters as well.
    """
    global _runtime_ui_revision, _shared_visual_revision, _resource_binding_revision
    _runtime_ui_revision += 1
    if element is None:
        _Infernux._notify_presentation_author_edit(None)
    else:
        owner = element._try_get_game_object()
        if owner is not None:
            _Infernux._notify_presentation_author_edit(owner)
    if binding or element is None:
        _resource_binding_revision += 1
    if element is None:
        _shared_visual_revision += 1
    else:
        _invalidate_ui_command_groups(element, subtree_owner=owner if subtree else None,
                                      alpha_only=alpha_only)
    return _runtime_ui_revision


def _invalidate_ui_command_groups(element, *, subtree_owner=None, alpha_only: bool = False) -> None:
    """Notify existing submission owners, without retaining an edit history."""
    for group in element.__dict__.get('_ui_command_groups', ()):
        if alpha_only:
            group.invalidate_alpha(element)
        else:
            group.invalidate(element)
    if subtree_owner is not None:
        from .ui_canvas import UICanvas

        pending = list(subtree_owner.get_children())
        while pending:
            owner = pending.pop()
            components = owner.get_py_components()
            if any(isinstance(component, UICanvas) for component in components):
                continue
            for component in components:
                _invalidate_ui_command_groups(component)
            pending.extend(owner.get_children())


def _get_shared_visual_revision() -> int:
    return _shared_visual_revision


def _get_resource_binding_revision() -> int:
    """Only resource assignments/global edits change binding membership."""
    return _resource_binding_revision


def get_runtime_ui_revision() -> int:
    """Return the current process-wide runtime UI revision."""
    return _runtime_ui_revision
