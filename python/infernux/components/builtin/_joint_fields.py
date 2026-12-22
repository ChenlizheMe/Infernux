"""Common native joint fields, retaining each concrete type's field metadata."""
from infernux.components.builtin_component import CppProperty
from infernux.components.fields import FieldType


def _to_native_rigidbody(value):
    if value is None:
        return None
    getter = getattr(value, "_require_cpp_component", None)
    return getter() if getter is not None else value


def _from_native_rigidbody(value):
    if value is None:
        return None
    from .rigidbody import Rigidbody
    return Rigidbody._get_or_create_wrapper(value, value.game_object)


def joint_fields(native_type):
    anchor = CppProperty.from_native(native_type, "anchor")
    connected = CppProperty.from_native(native_type, "connected_body",
        get_converter=_from_native_rigidbody, set_converter=_to_native_rigidbody)
    connected.metadata.component_type = "Rigidbody"
    return (anchor, connected, *(CppProperty.from_native(native_type, name) for name in (
        "enable_collision", "break_force", "break_torque", "report_reaction",
    )))


def joint_motion_field(name, tooltip):
    prop = CppProperty(name, FieldType.FLOAT, default=0.0, readonly=True, tooltip=tooltip)
    prop.metadata.hidden = True
    return prop


def render_joint_inspector(ctx, component, fields):
    from infernux.engine.i18n import t
    from infernux.engine.ui.inspector_components import render_builtin_via_setters
    from infernux.engine.ui.inspector_utils import field_label, record_inspector_component_item, serialized_field_label

    wrapper = type(component)
    render_builtin_via_setters(ctx, component, wrapper)
    motion = component._require_cpp_component()._read_inspector_motion()
    for field, value in zip(fields, (motion.x, motion.y) if motion is not None else (None, None)):
        metadata = getattr(wrapper, field).metadata
        label = serialized_field_label(field, metadata)
        field_label(ctx, label, ctx.inspector_label_width())
        ctx.readonly_field(f"##{field}", f"{value:.3f}" if value is not None else t("physics.joint.motion_unavailable"))
        record_inspector_component_item(ctx, component, field, "inspector_field", label, enabled=False)
        if metadata.tooltip and ctx.is_item_hovered():
            ctx.set_tooltip(t(metadata.tooltip))
