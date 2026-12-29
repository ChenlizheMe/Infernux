"""Dispatch UI elements through registered backend renderers.

The UI Editor records ImGui draw commands. Runtime UI uses the ScreenUI renderer.
"""

from __future__ import annotations

from math import cos, radians, sin
from typing import Callable, Dict, Optional

from infernux.lib import _Infernux
from infernux.ui import ui_font_asset
from infernux.ui.enums import TextAlignH, TextAlignV, TextOverflow
from infernux.ui.ui_render_revision import (
    get_runtime_ui_revision, mark_runtime_ui_dirty, _get_shared_visual_revision,
    _get_resource_binding_revision, _invalidate_ui_command_groups,
)


# ── Shared attribute helpers ─────────────────────────────────────────

def _pad_rgba(color, default=None) -> list:
    """Ensure *color* is a 4-element RGBA list, padding missing channels with 1.0."""
    if not color:
        if default is not None:
            return list(default)
        return [1.0, 1.0, 1.0, 1.0]
    color = list(color)
    while len(color) < 4:
        color.append(1.0)
    return color


def _multiply_rgba(left, right) -> list:
    return [float(left[index]) * float(right[index]) for index in range(4)]


def _visual_material(elem, slot):
    field = getattr(type(elem), slot, None)
    if field is not None and hasattr(field, "get_raw"):
        if field.get_raw(elem) is None:
            return None, None
    material = getattr(elem, slot, None)
    if material is None:
        return None, None
    native = getattr(material, "native", material)
    # Desktop resolves imported RenderTexture bindings through its Vulkan
    # owner. Web uploads GUID textures in WebScreenUIRenderer and has no
    # desktop Engine; its material revision must not enter that allocation path.
    runtime_texture = None
    if _Infernux.__runtime_profile__ == "desktop":
        if native._texture_assets_pending:
            from infernux.application import Application

            engine = Application._current_engine()
            if engine is not None:
                engine.get_native_engine()._prepare_material_texture_assets(native)
        runtime_texture = native._get_render_texture("albedo_map")
    return native, runtime_texture


_DEFAULT_MATERIAL_STATE = {
    "color": [1.0, 1.0, 1.0, 1.0],
    "texture_guid": "",
    "texture": None,
    "signature": (None, 0),
    "_native": None,
}


def _material_signature(native, runtime_texture):
    identity = str(getattr(native, "guid", "") or "") or id(native)
    return (identity, id(native), int(native.get_version()),
            runtime_texture.revision if runtime_texture is not None else 0)


def material_visual_revision(elem, slot: str = "material"):
    """Inspect dependencies without reading colors or resolving texture paths.

    Material references are still resolved here so a reimport replacing the
    native owner is observed in the same frame. Full draw data is read by
    command construction, not by this dependency check.
    """
    native, runtime_texture = _visual_material(elem, slot)
    if native is None:
        return None, 0
    return _material_signature(native, runtime_texture)


def material_visual_state(elem, slot: str = "material") -> dict:
    """Resolve the small, shared UI material contract from a normal .mat asset.

    UI geometry keeps using the dedicated screen/world vertex path. The
    material owns its visual parameters through the same asset/GUID system as
    every other renderer: ``base_color`` tints vertices and ``albedo_map`` may
    provide the sampled texture. An empty slot means the engine UI material
    (white tint and no authored texture).
    """
    native, runtime_texture = _visual_material(elem, slot)
    if native is None:
        return _DEFAULT_MATERIAL_STATE
    signature = _material_signature(native, runtime_texture)
    color = (
        list(native.get_color("base_color"))
        if native.has_property("base_color")
        else [1.0, 1.0, 1.0, 1.0]
    )
    texture_guid = (
        str(native.get_texture("albedo_map") or "")
        if native.has_property("albedo_map")
        else ""
    )
    texture = runtime_texture
    if texture is None and texture_guid:
        from infernux.core.asset_ref import TextureRef

        texture = TextureRef(guid=texture_guid)
    return {
        "color": _pad_rgba(color),
        "texture_guid": texture_guid,
        "texture": texture,
        "signature": signature,
        "_native": native,
    }


def _ui_material_pipeline_key(native, state) -> str:
    """Return a diagnostic key; native UI pipeline selection uses shader artifacts."""
    shader = str(getattr(native, "shader_name", "") or "")
    vert = str(getattr(native, "vert_shader_name", "") or "")
    frag = str(getattr(native, "frag_shader_name", "") or "")
    state_fields = (
        int(getattr(state, "blend_enable", False)),
        int(getattr(state, "src_color_blend_factor", 0)),
        int(getattr(state, "dst_color_blend_factor", 0)),
        int(getattr(state, "color_blend_op", 0)),
        int(getattr(state, "depth_test_enable", False)),
        int(getattr(state, "depth_write_enable", False)),
        int(getattr(state, "depth_compare_op", 7)),
        int(getattr(state, "alpha_clip_enabled", False)),
    )
    return "ui|shader=" + ":".join((shader, vert, frag)) + "|state=" + ",".join(
        str(value) for value in state_fields
    )


def _bind_runtime_material(renderer, ui_list, material_state: dict, *, clear_default=True) -> None:
    """Publish the GUID/generation contract before emitting UI geometry.

    A missing GUID denotes the engine-owned default UI material and therefore
    has no asset binding to publish. No path is consulted. A renderer that
    receives an authored material must expose the native binding ABI; silently
    dropping the contract would make the material appear supported while it is
    not consumed.
    """
    native = material_state.get("_native")
    if native is None:
        # A fresh element packet starts with the default binding.
        if clear_default:
            bind = getattr(renderer, "set_material_binding", None)
            if callable(bind):
                bind(ui_list, "", 0, "")
        return
    guid = str(getattr(native, "guid", "") or "").strip()
    if not guid:
        # Runtime-created or cloned Materials have no asset GUID on disk, but DO carry
        # a stable C++ runtime_key ("runtime-material:<id>").
        is_builtin = bool(getattr(native, "is_builtin", False))
        if is_builtin:
            return
        guid = str(getattr(native, "runtime_key", "") or f"runtime-material:{id(native)}").strip()
        if not guid:
            return
    generation = int(native.get_version())
    if generation <= 0:
        raise RuntimeError("UI material binding requires a positive material generation")
    bind = getattr(renderer, "set_material_binding", None)
    if not callable(bind):
        raise RuntimeError("UI material binding ABI is unavailable on this renderer")
    render_state = native.get_render_state()
    alpha_clip_enabled = bool(getattr(render_state, "alpha_clip_enabled", False))
    alpha_clip_threshold = float(getattr(render_state, "alpha_clip_threshold", 0.0))
    bind(
        ui_list,
        guid,
        generation,
        _ui_material_pipeline_key(native, render_state),
        tuple(_pad_rgba(material_state.get("color"))),
        alpha_clip_enabled,
        alpha_clip_threshold,
    )


def image_texture_source(elem, material_state):
    from .ui_button import UIButton
    from .ui_image import UIImage

    if isinstance(elem, UIImage):
        source = elem._image_texture_source()
    elif isinstance(elem, UIButton):
        source = elem._image_texture_source()
    else:
        raise TypeError(
            f"image texture source requires UIImage or UIButton, got {type(elem).__name__}"
        )
    # Missing GUIDs do not turn path hints into a second loading route.
    return source if source is not None else (material_state.get("texture") or "")


def _element_opacity(element) -> float:
    opacity = max(0.0, min(1.0, float(getattr(element, "opacity", 1.0))))
    group_state = getattr(element, "get_effective_group_state", None)
    return opacity * group_state()[0] if callable(group_state) else opacity


def extract_common(
    elem,
    *,
    world_transform_owned: bool = False,
    material_state: dict | None = None,
    material_in_shader: bool = False,
    defer_opacity: bool = False,
) -> dict:
    """Extract shared visual attributes from any InxUIScreenComponent."""
    material_state = material_state or material_visual_state(elem)
    color = _pad_rgba(getattr(elem, "color", None))
    if not material_in_shader:
        color = _multiply_rgba(color, material_state["color"])
    return {
        "color": color,
        "opacity": 1.0 if defer_opacity else _element_opacity(elem),
        # Canvas-free UI is submitted as ordinary scene geometry: its full
        # rotation is already present in the element's world matrix.
        "rotation": 0.0 if world_transform_owned else float(elem.get_layout_rotation()),
        "mirror_h": bool(getattr(elem, "mirror_x", False)),
        "mirror_v": bool(getattr(elem, "mirror_y", False)),
        "corner_radius": float(getattr(elem, "corner_radius", 0.0)),
        "material_texture_guid": material_state["texture_guid"],
        "material_signature": material_state["signature"],
    }


def _extract_text_attrs(elem, scale: float = 1.0) -> dict:
    """Extract text-rendering attributes from a text-bearing element.

    *scale* is applied to letter_spacing (zoom for editor, text_scale for
    runtime).  font_size is returned raw (caller applies own scaling).
    """
    ah = getattr(elem, "text_align_h", TextAlignH.Left)
    av = getattr(elem, "text_align_v", TextAlignV.Top)
    ax, ay = text_align_to_float(ah, av)
    font_path, fallback_font_paths = ui_font_asset.ui_font_paths(elem)
    return {
        "font_path": font_path,
        "fallback_font_paths": fallback_font_paths,
        "font_size": float(elem.font_size),
        "line_height": float(elem.line_height),
        "letter_spacing": float(elem.letter_spacing) * scale,
        "align_x": ax,
        "align_y": ay,
    }

def text_align_to_float(align_h, align_v) -> tuple[float, float]:
    """Convert TextAlignH/V enums to (0.0/0.5/1.0) floats."""
    ax = 0.0 if align_h == TextAlignH.Left else (0.5 if align_h == TextAlignH.Center else 1.0)
    ay = 0.0 if align_v == TextAlignV.Top else (0.5 if align_v == TextAlignV.Center else 1.0)
    return ax, ay


def resolve_text_layout(elem, measure_text, scale: float = 1.0) -> bool:
    """Resolve a text element's intrinsic box through the shared layout path."""
    resolver = getattr(elem, "resolve_text_layout", None)
    try:
        return bool(resolver(measure_text, scale)) if callable(resolver) else False
    except ui_font_asset.FontAssetUnavailable as error:
        # A stale or missing font identity disables only this text; the rest of
        # the UI keeps its own layout and the error stays visible to the Editor.
        ui_font_asset.report_font_asset_error(error)
        return False


def resolve_text_layout_for_context(ctx, text_comp) -> bool:
    """Resolve a text element's layout against one ImGui context's metrics.

    Shared by the inspector and the UI editor so both measure text through the
    same rules: wrapped measurement when a wrap width is given, intrinsic
    measurement otherwise.
    """

    def measure(text, font_size, wrap_width, font_path, line_height, letter_spacing, fallback_font_paths=()):
        if wrap_width > 0.0:
            return ctx.calc_text_size_wrapped(
                text, font_size, wrap_width, font_path, line_height, letter_spacing,
                fallback_font_paths,
            )
        return ctx.calc_text_size(
            text, font_size, font_path, line_height, letter_spacing,
            fallback_font_paths,
        )

    return resolve_text_layout(text_comp, measure, 1.0)


# ── Registry ─────────────────────────────────────────────────────────

# Keyed by (component class name, backend_name)
_RENDERERS: Dict[tuple[str, str], Callable] = {}
_RETAINED_COMPONENTS: set[str] = set()
_RESOLVED_RENDERERS: Dict[tuple[type, str], Optional[Callable]] = {}
_REVISION_MASK = (1 << 64) - 1


def canvas_elements(canvas):
    """Return a canvas' ordered screen elements across module generations."""
    get_elements = getattr(canvas, "_get_elements", None)
    if callable(get_elements):
        return tuple(get_elements() or ())
    iter_elements = getattr(canvas, "iter_ui_elements", None)
    if callable(iter_elements):
        return tuple(iter_elements() or ())
    owner = getattr(canvas, "game_object", None)
    if owner is None:
        return ()
    from .inx_ui_screen_component import is_ui_screen_component
    result = []

    def visit(node):
        if not node:
            return
        for component in node.get_py_components():
            if is_ui_screen_component(component):
                result.append(component)
        for child in node.get_children():
            if child:
                visit(child)

    visit(owner)
    return tuple(result)


class _UICommandDependencies:
    """Retain topology once; inspect poses natively and only bound resources.

    Visual setters already publish the shared UI revision. Native scene
    structure covers membership, activation and component enablement. Geometry
    observes native Transform storage, including parent motion and physics;
    no Python setter interception is needed for native-side edits.
    """

    def __init__(self, invalidate=_invalidate_ui_command_groups, *, retain_geometry=False):
        self.invalidate = invalidate
        self._retain_geometry = bool(retain_geometry)
        self._deferred_invalidations = set()
        self.key = None
        self.generation = 0
        self.geometry = None
        self.geometry_revision = None
        self.elements = ()
        self.screen_count = 0
        self.screen_node_count = 0
        self.bindings_revision = None
        self.materials = ()
        self.images = ()
        self.imported_textures = ()
        self.resource_states = None
        self.snapshot = None
        self.element_resources = {}

    @property
    def retain_geometry(self) -> bool:
        return self._retain_geometry

    @retain_geometry.setter
    def retain_geometry(self, value: bool) -> None:
        value = bool(value)
        self._retain_geometry = value
        if not value and self._deferred_invalidations:
            pending = tuple(self._deferred_invalidations)
            self._deferred_invalidations.clear()
            for element in pending:
                self.invalidate(element)

    def revision(self, key, canvases, world_elements):
        if key != self.key:
            from .ui_transform_dependencies import create_ui_transform_dependencies

            self._deferred_invalidations.clear()
            canvas_boundary_ids = {
                canvas.game_object.id for canvas in canvases if getattr(canvas, "game_object", None) is not None
            }
            screen = tuple(element for canvas in canvases for element in canvas_elements(canvas))
            screen_owners = {}
            owner_elements = {}
            for index, element in enumerate(screen):
                oid = element.game_object.id
                owner_elements.setdefault(oid, []).append(index)
                if oid not in screen_owners:
                    screen_owners[oid] = index
            bridge_objects = []
            bridge_indices = {}
            for element in screen:
                for parent in element._layout_ancestors():
                    pid = parent.id
                    if pid not in screen_owners and pid not in bridge_indices:
                        bridge_indices[pid] = len(screen) + len(bridge_objects)
                        bridge_objects.append(parent)
            screen_node_count = len(screen) + len(bridge_objects)
            self.geometry = create_ui_transform_dependencies(
                [element.game_object for element in screen] + bridge_objects,
                [element.game_object for element in world_elements],
            )
            self.elements = screen + world_elements
            self.screen_count = len(screen)
            self.screen_node_count = screen_node_count
            self.screen_children = [[] for _ in range(screen_node_count)]
            for indices in owner_elements.values():
                primary = indices[0]
                for extra in indices[1:]:
                    self.screen_children[primary].append(extra)
            # A screen rect is relative to its nearest UI ancestor, including
            # through ordinary scene nodes. This membership-only graph avoids
            # walking every hierarchy again when one Transform moves.
            for index, element in enumerate(screen):
                if owner_elements[element.game_object.id][0] != index:
                    continue
                for parent in element._layout_ancestors():
                    parent_index = screen_owners.get(parent.id)
                    if parent_index is None:
                        parent_index = bridge_indices.get(parent.id)
                    if parent_index is not None:
                        self.screen_children[parent_index].append(index)
                        break
            for bridge in bridge_objects:
                bridge_index = bridge_indices[bridge.id]
                current = bridge.get_parent()
                while current is not None and current.id not in canvas_boundary_ids:
                    parent_index = screen_owners.get(current.id)
                    if parent_index is None:
                        parent_index = bridge_indices.get(current.id)
                    if parent_index is not None:
                        self.screen_children[parent_index].append(bridge_index)
                        break
                    current = current.get_parent()
            self.key = key
            self.generation += 1
            self.geometry_revision = None
            self.bindings_revision = None
            if not self.elements:
                self.materials = self.images = self.imported_textures = ()
                self.element_resources.clear()
                self.resource_states = None
                self.snapshot = (self.generation, 0, (), ())
        if not self.elements:
            return self.snapshot
        geometry_revision = self.geometry.poll()
        if geometry_revision != self.geometry_revision:
            affected = set()
            # World packets retain local geometry and sample their native
            # Transform/layer when appended. Only screen poses change the
            # authored 2D geometry (including dependent child layout).
            pending = [index for index in self.geometry.changed_entries
                       if index < self.screen_node_count]
            while pending:
                index = pending.pop()
                if index in affected:
                    continue
                affected.add(index)
                if index < self.screen_node_count:
                    pending.extend(self.screen_children[index])
            if any(index < self.screen_count for index in affected):
                from .inx_ui_screen_component import clear_rect_cache

                # Child layout depends on ancestor poses, even when the
                # child's own local Transform signature is unchanged.
                clear_rect_cache((id(self), self.generation, geometry_revision))
            # A sealed source already owns its per-view geometry. Another
            # viewport's derived layout must not replay that source's draws;
            # buffer those invalidations until the next capture opens.
            if self.retain_geometry:
                for index in affected:
                    if index < self.screen_count:
                        self._deferred_invalidations.add(self.elements[index])
            else:
                for index in affected:
                    if index < self.screen_count:
                        self.invalidate(self.elements[index])
            self.geometry_revision = geometry_revision
        bindings_revision = _get_resource_binding_revision()
        if bindings_revision != self.bindings_revision:
            from infernux.core.asset_ref import RenderTextureRef, TextureRef
            from .ui_button import UIButton
            from .ui_image import UIImage

            materials = []
            images = []
            imported = {}
            for element in self.elements:
                for slot in ("material", "text_material"):
                    field = getattr(type(element), slot, None)
                    # Retain unresolved authored references too: publication
                    # must be noticed without requiring another assignment.
                    reference = field.get_raw(element) if field is not None else None
                    if reference is not None and (reference.guid or reference._cached is not None):
                        materials.append((element, slot, reference))
                texture = (
                    type(element).texture if isinstance(element, UIImage)
                    else type(element).background_texture
                    if isinstance(element, UIButton)
                    else None
                )
                if texture is None:
                    continue
                reference = texture.get_raw(element)
                if (element.__dict__.get("_render_texture") is not None
                        or element.__dict__.get("_tensor_source") is not None
                        or isinstance(reference, RenderTextureRef)):
                    images.append(element)
                elif isinstance(reference, TextureRef) and reference.guid:
                    imported[str(reference.guid)] = None
            self.materials = tuple(materials)
            self.images = tuple(images)
            self.imported_textures = tuple(imported)
            self.bindings_revision = bindings_revision
            self.resource_states = None
        if not self.materials and not self.images:
            if self.element_resources:
                for element in self.element_resources:
                    self.invalidate(element)
                self.element_resources.clear()
            self.resource_states = ((), ())
            self.snapshot = (self.generation, geometry_revision, (), ())
            return self.snapshot
        image_revisions = []
        for element in self.images:
            source = element._image_texture_source()
            revision = getattr(source, "revision", None)
            state = (id(source), revision) if revision is not None else None
            image_revisions.append(state)
        # Inspect each shared material once in this publication. Retain normal
        # reference resolution (including unresolved GUIDs), but do not read
        # the same native version/texture for every control that uses it.
        material_revisions = {}
        material_states = []
        for element, slot, reference in self.materials:
            owner = reference._cached
            identity = ("owner", id(owner)) if owner is not None else ("guid", reference.guid)
            if identity not in material_revisions:
                material_revisions[identity] = material_visual_revision(element, slot)
            material_states.append(material_revisions[identity])
        resource_states = tuple(material_states), tuple(image_revisions)
        if resource_states != self.resource_states:
            resources = {element: [None, None, state]
                         for element, state in zip(self.images, image_revisions)}
            for (element, slot, _), state in zip(self.materials, material_states):
                resources.setdefault(element, [None, None, None])[slot == "text_material"] = state
            current_resources = {element: tuple(state) for element, state in resources.items()}
            for element in self.element_resources.keys() | current_resources.keys():
                if self.element_resources.get(element) != current_resources.get(element):
                    self.invalidate(element)
            self.element_resources = current_resources
            self.resource_states = resource_states
        self.snapshot = (
            self.generation,
            geometry_revision,
            # A resolved reference and an unresolved alias can share one
            # material; lazy resolution must not change the dependency set.
            tuple(dict.fromkeys(material_revisions.values())),
            tuple(image_revisions),
        )
        return self.snapshot


_runtime_dependencies = _UICommandDependencies()


def _runtime_command_epoch(dependencies=None):
    """Only this capture's topology and shared author edits replace its groups."""
    dependencies = _runtime_dependencies if dependencies is None else dependencies
    return (dependencies.generation, _get_shared_visual_revision())


def _runtime_ui_signature(scene, canvases, width, height, texture_generation, world_elements,
                          persistent_scene, runtime_scenes, dependencies):
    """Track layout, poses and assets for command-list reuse.

    UI components increment a shared generation on visual mutation. Scene
    snapshots cover hierarchy and active-state changes. Transform, material
    and RenderTexture generations also invalidate already-recorded commands.
    """
    if type(canvases) is not tuple:
        canvases = tuple(canvases)
    if type(world_elements) is not tuple:
        world_elements = tuple(world_elements)
    visual_revision = get_runtime_ui_revision()
    scenes = (scene, persistent_scene) if runtime_scenes is None else runtime_scenes
    for canvas in canvases:
        canvas_elements(canvas)
    # Immediate submissions without native layout branches (including Web)
    # still need the Scene revision to detect changes above World controls.
    world_structure = getattr(dependencies, "world_structure", None)
    track_scene_structure = world_elements and world_structure is None
    membership = (
        tuple((id(world), int(getattr(world, "world_id", 0)),
               int(getattr(world, "structure_version", 0)) if track_scene_structure else world_structure,
               int(getattr(world, "temporal_discontinuity_revision", 0)))
              for world in scenes if world is not None),
        tuple((id(canvas), canvas._cached_elements_version, canvas._cached_elements_revision)
              for canvas in canvases),
        world_elements,
    )
    tracker = _runtime_dependencies if dependencies is None else dependencies
    dependencies = tracker.revision(membership, canvases, world_elements)
    from .inx_ui_screen_component import _get_layout_revision

    return (
        int(width),
        int(height),
        int(texture_generation),
        visual_revision,
        _get_layout_revision(),
        dependencies,
    )


def runtime_ui_revision(scene, canvases, width: int, height: int,
                        texture_generation: int = 0, world_elements=(),
                        persistent_scene=None, runtime_scenes=None, *, dependencies=None) -> int:
    """Build the integer revision consumed by the native command-list cache."""
    signature = hash(_runtime_ui_signature(scene, canvases, width, height, texture_generation, world_elements,
                                           persistent_scene, runtime_scenes, dependencies)) & _REVISION_MASK
    return signature or 1


def register_ui_renderer(component_cls_name: str, backend: str, fn: Callable, *, retain_commands: bool = False):
    """Register a renderer function for a UI component type.

    Args:
        component_cls_name: e.g. ``"UIText"``, ``"UIImage"``.
        backend: ``"editor"`` or ``"runtime"``.
        fn: Callable with backend-specific signature (see below).
        retain_commands: Opt a pure runtime draw into command packet reuse.
            The draw must accept retained_packet=True, leave opacity to the
            packet compositor and call mark_runtime_ui_dirty(element) when
            any private drawing input changes. Stateful draws run every frame.
    """
    if backend == "runtime":
        if retain_commands:
            _RETAINED_COMPONENTS.add(component_cls_name)
        else:
            _RETAINED_COMPONENTS.discard(component_cls_name)
    _RENDERERS[(component_cls_name, backend)] = fn
    _RESOLVED_RENDERERS.clear()
    mark_runtime_ui_dirty()


def get_ui_renderer(component_cls_name: str, backend: str) -> Optional[Callable]:
    """Look up a registered renderer."""
    return _RENDERERS.get((component_cls_name, backend))


def _resolve_renderer(elem_type: type, backend: str) -> Optional[Callable]:
    cache_key = (elem_type, backend)
    cached = _RESOLVED_RENDERERS.get(cache_key, None)
    if cache_key in _RESOLVED_RENDERERS:
        return cached

    fn = _RENDERERS.get((elem_type.__name__, backend))
    if fn is None:
        for base in elem_type.__mro__[1:]:
            fn = _RENDERERS.get((base.__name__, backend))
            if fn is not None:
                break

    _RESOLVED_RENDERERS[cache_key] = fn
    return fn


def _dispatch_font_failure(fn, elem, kwargs) -> bool:
    """Run one handler; a missing font identity stops only this element."""
    try:
        fn(elem, **kwargs)
        return True
    except ui_font_asset.FontAssetUnavailable as error:
        ui_font_asset.report_font_asset_error(error)
        return False


def dispatch(elem, backend: str, *, retained_packet=False, **kwargs):
    """Dispatch rendering of *elem* to the registered handler.

    Returns True if a handler was found and called, False otherwise.
    """
    fn = _resolve_renderer(type(elem), backend)
    if fn is None:
        return False
    if retained_packet:
        kwargs["retained_packet"] = True
    if backend != 'editor':
        return _dispatch_font_failure(fn, elem, kwargs)
    from infernux.lib._Infernux import _ScreenRectGeometry
    pivot = elem.pivot
    source_rect = (kwargs['base_sx'], kwargs['base_sy'], kwargs['base_sw'], kwargs['base_sh'])
    rotation = elem.get_layout_rotation()
    geometry = _ScreenRectGeometry(source_rect, rotation, (float(pivot.x), 1 - float(pivot.y)))
    kwargs['base_sx'], kwargs['base_sy'] = geometry.render_rect[:2]
    scale = elem.get_layout_scale()
    if scale == (1.0, 1.0):
        return _dispatch_font_failure(fn, elem, kwargs)
    context = kwargs['ctx']
    first = context._draw_vertex_cursor()
    try:
        fn(elem, **kwargs)
    finally:
        context._scale_draw_vertices(first, *geometry.pivot_position, rotation, *scale)
    return True


# ══════════════════════════════════════════════════════════════════════
#  Built-in renderers — EDITOR back-end (ImGui draw-list)
# ══════════════════════════════════════════════════════════════════════

def _editor_render_text(elem, ctx, base_sx, base_sy, base_sw, base_sh, zoom, get_tex_id, **_kw):
    """Render a UIText element in the UI Editor panel."""
    material_state = material_visual_state(elem)
    attrs = extract_common(elem, material_state=material_state, material_in_shader=True)
    color = attrs["color"]
    if elem.rich_text or elem.__dict__.get("_text_geometry") is not None:
        align_x, align_y = text_align_to_float(elem.text_align_h, elem.text_align_v)
        ctx.draw_text_geometry(
            base_sx, base_sy, base_sx + base_sw, base_sy + base_sh, elem._resolve_text_geometry(),
            color[0], color[1], color[2], color[3], align_x, align_y, zoom,
            attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"], elem.overflow != TextOverflow.Visible,
            attrs["opacity"], material_state["color"],
        )
        return
    color = _multiply_rgba(color, material_state["color"])
    ta = _extract_text_attrs(elem, scale=zoom)
    clip = getattr(elem, "overflow", TextOverflow.Visible) != TextOverflow.Visible
    text_size = max(1.0, ta["font_size"] * zoom)
    editor_wrap_width = (
        0.0 if getattr(elem, "is_auto_width", lambda: False)() else base_sw
    )
    arguments = (
        base_sx, base_sy, base_sx + base_sw, base_sy + base_sh,
        elem.text,
        color[0], color[1], color[2], color[3] * attrs["opacity"],
        ta["align_x"], ta["align_y"], text_size,
        editor_wrap_width,
        attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"], clip,
        ta["font_path"], ta["line_height"], ta["letter_spacing"],
    )
    ctx.draw_text_ex_aligned(
        *arguments,
        *([ta["fallback_font_paths"]] if ta["fallback_font_paths"] else []),
    )


def _editor_render_image(elem, ctx, base_sx, base_sy, base_sw, base_sh, zoom, get_tex_id, **_kw):
    """Render a UIImage element in the UI Editor panel."""
    attrs = extract_common(elem)
    color = attrs["color"]
    cr, cg, cb = color[0], color[1], color[2]
    ca = color[3] * attrs["opacity"]
    tex_path = image_texture_source(elem, material_visual_state(elem))
    tex_id = get_tex_id(tex_path) if tex_path else 0
    rounding = attrs["corner_radius"] * zoom
    if tex_id:
        uv = elem.uv_rect
        if elem.image_type == elem.Type.FILLED:
            ctx.draw_filled_image(
                tex_id,base_sx,base_sy,base_sx+base_sw,base_sy+base_sh,
                uv.x,uv.y,uv.x+uv.z,uv.y+uv.w,cr,cg,cb,ca,
                elem.fill_amount,int(elem.fill_method),elem.fill_origin,elem.fill_clockwise,
                attrs["rotation"],attrs["mirror_h"],attrs["mirror_v"],
            )
            return
        ctx.draw_image_rect(
            tex_id, base_sx, base_sy,
            base_sx + base_sw, base_sy + base_sh,
            uv.x, uv.y, uv.x + uv.z, uv.y + uv.w,
            cr, cg, cb, ca,
            attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"],
            rounding,
        )
    else:
        _draw_editor_placeholder(ctx, base_sx, base_sy, base_sw, base_sh,
                                 cr, cg, cb, ca, rounding, attrs["corner_radius"] * zoom,
                                 attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"])

def _draw_editor_placeholder(ctx, x, y, w, h, cr, cg, cb, ca, rounding, rect_rounding, rotation=0.0, mirror_h=False, mirror_v=False):
    """Draw a placeholder rect with tint + cross pattern (editor backend)."""
    # Editor styling is an editor-only capability.  Keeping this import at the
    # editor rendering boundary prevents Player/Web runtime UI from loading the
    # native editor theme registry.
    from infernux.engine.ui.theme import Theme

    tint = Theme.UI_EDITOR_PLACEHOLDER_TINT
    alpha = Theme.UI_EDITOR_PLACEHOLDER_ALPHA
    ctx.draw_filled_rect_rotated(x, y, x + w, y + h,
                         cr * tint, cg * tint, cb * tint, ca * alpha,
                         rotation, mirror_h, mirror_v, rounding)
    ctx.draw_rect(x, y, x + w, y + h, 0.5, 0.5, 0.5, 0.5, 1.0, rect_rounding)
    ctx.draw_line(x, y, x + w, y + h, 0.5, 0.5, 0.5, 0.3, 1.0)
    ctx.draw_line(x + w, y, x, y + h, 0.5, 0.5, 0.5, 0.3, 1.0)


# ══════════════════════════════════════════════════════════════════════
#  Built-in renderers — RUNTIME back-end (GPU ScreenUI renderer)
# ══════════════════════════════════════════════════════════════════════

def _runtime_render_text(elem, renderer, ui_list, sx, sy, sw, sh,
                         ref_w, ref_h, scale_x, scale_y, text_scale, get_tex_id, **_kw):
    """Render a UIText element via the GPU ScreenUI renderer."""
    world_transform_owned = bool(_kw.get("world_transform_owned", False))
    material_state = material_visual_state(elem)
    retained_packet = bool(_kw.get("retained_packet", False))

    raw_color = getattr(elem, "color", None)
    if raw_color and len(raw_color) >= 4:
        c0, c1, c2, c3 = float(raw_color[0]), float(raw_color[1]), float(raw_color[2]), float(raw_color[3])
    else:
        padded = _pad_rgba(raw_color)
        c0, c1, c2, c3 = float(padded[0]), float(padded[1]), float(padded[2]), float(padded[3])
    opacity = 1.0 if retained_packet else _element_opacity(elem)
    rotation = 0.0 if world_transform_owned else float(elem.get_layout_rotation())
    mirror_h = bool(getattr(elem, "mirror_x", False))
    mirror_v = bool(getattr(elem, "mirror_y", False))
    elem_dict = elem.__dict__
    if elem.rich_text or elem_dict.get("_text_geometry") is not None:
        align_x, align_y = text_align_to_float(elem.text_align_h, elem.text_align_v)
        _bind_runtime_material(renderer, ui_list, material_state, clear_default=not retained_packet)
        renderer.add_text_geometry(
            ui_list, sx, sy, sx + sw, sy + sh, elem._resolve_text_geometry(),
            c0, c1, c2, c3, align_x, align_y, text_scale,
            rotation, mirror_h, mirror_v, elem.overflow != TextOverflow.Visible,
            opacity,
        )
        return
    align_x, align_y = text_align_to_float(
        getattr(elem, "text_align_h", TextAlignH.Left),
        getattr(elem, "text_align_v", TextAlignV.Top),
    )
    font_path, fallback_font_paths = ui_font_asset.ui_font_paths(elem)
    font_size_raw = float(elem.font_size)
    line_height = float(elem.line_height)
    letter_spacing = float(elem.letter_spacing) * text_scale

    wrap_width = float(elem.get_wrap_width()) if hasattr(elem, "get_wrap_width") else 0.0
    scaled_wrap_width = 0.0 if wrap_width <= 0.0 else wrap_width * text_scale

    font_size = max(1.0, font_size_raw * text_scale)
    ca = c3 * opacity
    eff_wrap = 0.0 if getattr(elem, "is_auto_width", lambda: False)() else scaled_wrap_width
    clip = getattr(elem, "overflow", TextOverflow.Visible) != TextOverflow.Visible
    _bind_runtime_material(renderer, ui_list, material_state, clear_default=not retained_packet)
    if fallback_font_paths:
        renderer.add_text(
            ui_list, sx, sy, sx + sw, sy + sh, elem.text,
            c0, c1, c2, ca, align_x, align_y, font_size,
            eff_wrap, rotation, mirror_h, mirror_v,
            font_path, line_height, letter_spacing, clip, fallback_font_paths,
        )
    else:
        renderer.add_text(
            ui_list, sx, sy, sx + sw, sy + sh, elem.text,
            c0, c1, c2, ca, align_x, align_y, font_size,
            eff_wrap, rotation, mirror_h, mirror_v,
            font_path, line_height, letter_spacing, clip,
        )


def _runtime_render_image(elem, renderer, ui_list, sx, sy, sw, sh,
                          scale_x, scale_y, get_tex_id, **_kw):
    """Render a UIImage element via the GPU ScreenUI renderer."""
    material_state = material_visual_state(elem)
    tex_path = image_texture_source(elem, material_state)
    tex_id = get_tex_id(tex_path) if tex_path else 0
    if tex_path and not tex_id:
        return
    world_transform_owned = bool(_kw.get("world_transform_owned", False))
    retained_packet = bool(_kw.get("retained_packet", False))

    raw_color = getattr(elem, "color", None)
    if raw_color and len(raw_color) >= 4:
        cr, cg, cb, c3 = float(raw_color[0]), float(raw_color[1]), float(raw_color[2]), float(raw_color[3])
    else:
        padded = _pad_rgba(raw_color)
        cr, cg, cb, c3 = float(padded[0]), float(padded[1]), float(padded[2]), float(padded[3])
    opacity = 1.0 if retained_packet else _element_opacity(elem)
    ca = c3 * opacity
    rotation = 0.0 if world_transform_owned else float(elem.get_layout_rotation())
    mirror_h = bool(getattr(elem, "mirror_x", False))
    mirror_v = bool(getattr(elem, "mirror_y", False))
    rounding = float(getattr(elem, "corner_radius", 0.0)) * min(scale_x, scale_y)
    _bind_runtime_material(renderer, ui_list, material_state, clear_default=not retained_packet)
    if tex_id:
        uv = elem.uv_rect
        if elem.image_type == elem.Type.FILLED:
            renderer.add_filled_image(
                ui_list, tex_id, sx, sy, sx + sw, sy + sh, uv.x, uv.y, uv.x + uv.z, uv.y + uv.w,
                cr, cg, cb, ca, elem.fill_amount, int(elem.fill_method), elem.fill_origin, elem.fill_clockwise,
                rotation, mirror_h, mirror_v,
            )
            return
        renderer.add_image(
            ui_list, tex_id, sx, sy, sx + sw, sy + sh,
            uv.x, uv.y, uv.x + uv.z, uv.y + uv.w,
            cr, cg, cb, ca, rotation, mirror_h, mirror_v, rounding,
        )
    else:
        renderer.add_filled_rect(
            ui_list, sx, sy, sx + sw, sy + sh,
            cr, cg, cb, ca, rounding, rotation, mirror_h, mirror_v,
        )


# ── Register built-in renderers ──────────────────────────────────────

register_ui_renderer("UIText", "editor", _editor_render_text)
register_ui_renderer("UIImage", "editor", _editor_render_image)
register_ui_renderer("UIText", "runtime", _runtime_render_text)
register_ui_renderer("UIImage", "runtime", _runtime_render_image)


# ══════════════════════════════════════════════════════════════════════
#  UIButton renderers — shared helpers + per-backend glue
# ══════════════════════════════════════════════════════════════════════

def _get_button_bg(elem, material_state=None, *, apply_material=True):
    """Return the button's background colour as a 4-element list."""
    material_state = material_state or material_visual_state(elem)
    background = _pad_rgba(elem.background_color)
    tint = _pad_rgba(elem.get_current_tint())
    value = _multiply_rgba(background, tint)
    return _multiply_rgba(value, material_state["color"]) if apply_material else value


def _get_label_attrs(elem, scale: float, material_state=None, *, material_in_shader=False):
    """Return (label, color, text_attrs) for a button's label text."""
    label = elem.label or ""
    material_state = material_state or material_visual_state(elem, "text_material")
    lc = _pad_rgba(elem.label_color)
    if not material_in_shader:
        lc = _multiply_rgba(lc, material_state["color"])
    # Buttons default to Center/Center alignment
    ah = getattr(elem, "text_align_h", TextAlignH.Center)
    av = getattr(elem, "text_align_v", TextAlignV.Center)
    ax, ay = text_align_to_float(ah, av)
    from .ui_font_asset import ui_font_paths

    font_path, fallback_font_paths = ui_font_paths(elem)
    ta = {
        "font_path": font_path,
        "fallback_font_paths": fallback_font_paths,
        "font_size": float(elem.font_size),
        "line_height": float(elem.line_height),
        "letter_spacing": float(elem.letter_spacing) * scale,
        "align_x": ax,
        "align_y": ay,
    }
    return label, lc, ta


def _editor_render_button(elem, ctx, base_sx, base_sy, base_sw, base_sh, zoom, get_tex_id, **_kw):
    """Render a UIButton element in the UI Editor panel."""
    background_material = material_visual_state(elem)
    text_material = material_visual_state(elem, "text_material")
    attrs = extract_common(elem, material_state=background_material)
    bg = _get_button_bg(elem, background_material)
    rounding = attrs["corner_radius"] * zoom

    # Background: texture image or solid fill
    tex_path = image_texture_source(elem, background_material)
    tex_id = get_tex_id(tex_path) if tex_path else 0
    if tex_id:
        ctx.draw_image_rect(
            tex_id,
            base_sx, base_sy, base_sx + base_sw, base_sy + base_sh,
            0.0, 0.0, 1.0, 1.0,
            bg[0], bg[1], bg[2], bg[3] * attrs["opacity"],
            attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"],
            rounding,
        )
    else:
        ctx.draw_filled_rect_rotated(
            base_sx, base_sy, base_sx + base_sw, base_sy + base_sh,
            bg[0], bg[1], bg[2], bg[3] * attrs["opacity"],
            attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"],
            rounding,
        )

    # Label
    label, lc, ta = _get_label_attrs(elem, scale=zoom, material_state=text_material)
    if label:
        font_size = max(1.0, ta["font_size"] * zoom)
        arguments = (
            base_sx, base_sy, base_sx + base_sw, base_sy + base_sh,
            label,
            lc[0], lc[1], lc[2], lc[3] * attrs["opacity"],
            ta["align_x"], ta["align_y"], font_size,
            base_sw,
            attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"], False,
            ta["font_path"], ta["line_height"], ta["letter_spacing"],
        )
        ctx.draw_text_ex_aligned(
            *arguments,
            *([ta["fallback_font_paths"]] if ta["fallback_font_paths"] else []),
        )


def _runtime_render_button(elem, renderer, ui_list, sx, sy, sw, sh,
                           scale_x, scale_y, text_scale, get_tex_id, **_kw):
    """Render a UIButton element via the GPU ScreenUI renderer."""
    background_material = material_visual_state(elem)
    text_material = material_visual_state(elem, "text_material")
    tex_path = image_texture_source(elem, background_material)
    tex_id = get_tex_id(tex_path) if tex_path else 0
    world_transform_owned = bool(_kw.get("world_transform_owned", False))

    attrs = extract_common(
        elem,
        world_transform_owned=world_transform_owned,
        material_state=background_material,
        material_in_shader=True,
        defer_opacity=_kw.get("retained_packet", False),
    )
    bg = _get_button_bg(elem, background_material, apply_material=False)
    r, g, b = bg[0], bg[1], bg[2]
    a = bg[3] * attrs["opacity"]
    rounding = attrs["corner_radius"] * min(scale_x, scale_y)

    # Background: texture image or solid fill
    commands = []
    if tex_id:
        arguments = (
            ui_list, tex_id,
            sx, sy, sx + sw, sy + sh,
            0.0, 0.0, 1.0, 1.0,
            r, g, b, a,
            attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"],
            rounding,
        )
        commands.append(("image", arguments))
    else:
        commands.append(("rect", (ui_list, sx, sy, sx + sw, sy + sh, r, g, b, a, rounding,
                                  attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"])))

    # Label
    label, lc, ta = _get_label_attrs(
        elem, scale=text_scale, material_state=text_material, material_in_shader=True
    )
    if label:
        font_size = max(1.0, ta["font_size"] * text_scale)
        text_arguments = (
            ui_list,
            sx, sy, sx + sw, sy + sh,
            label,
            lc[0], lc[1], lc[2], lc[3] * attrs["opacity"],
            ta["align_x"], ta["align_y"], font_size,
            sw,
            attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"],
            ta["font_path"], ta["line_height"], ta["letter_spacing"],
        )
        if ta["fallback_font_paths"]:
            text_arguments += (False, ta["fallback_font_paths"])
        commands.append(("text", text_arguments))

    for kind, arguments in commands:
        if kind == "image":
            _bind_runtime_material(renderer, ui_list, background_material)
            renderer.add_image(*arguments)
        elif kind == "rect":
            _bind_runtime_material(renderer, ui_list, background_material)
            renderer.add_filled_rect(*arguments)
        else:
            _bind_runtime_material(renderer, ui_list, text_material)
            renderer.add_text(*arguments)


register_ui_renderer("UIButton", "editor", _editor_render_button)
register_ui_renderer("UIButton", "runtime", _runtime_render_button)


def _value_fill_rect(elem, x, y, width, height):
    fraction = float(elem.normalized_value)
    direction = elem.fill_direction
    from infernux.ui.enums import UIFillDirection
    if direction == UIFillDirection.RightToLeft:
        fill_width = width * fraction
        return x + width - fill_width, y, fill_width, height
    if direction == UIFillDirection.BottomToTop:
        fill_height = height * fraction
        return x, y + height - fill_height, width, fill_height
    if direction == UIFillDirection.TopToBottom:
        return x, y, width, height * fraction
    return x, y, width * fraction, height


def _value_part_rect(rect, owner, attrs):
    """Keep a fill or handle on the control's pivot when it rotates/mirrors."""
    x, y, width, height = rect
    ox, oy, ow, oh = owner
    dx, dy = x + width * 0.5 - ox - ow * 0.5, y + height * 0.5 - oy - oh * 0.5
    if attrs["mirror_h"]:
        dx = -dx
    if attrs["mirror_v"]:
        dy = -dy
    angle = radians(attrs["rotation"])
    c, s = cos(angle), sin(angle)
    return (ox + ow * 0.5 + dx * c - dy * s - width * 0.5,
            oy + oh * 0.5 + dx * s + dy * c - height * 0.5, width, height)


def _editor_render_progress(elem, ctx, base_sx, base_sy, base_sw, base_sh, zoom, **_kw):
    attrs = extract_common(elem)
    background = _multiply_rgba(_pad_rgba(elem.background_color), attrs["color"])
    fill = _multiply_rgba(_pad_rgba(elem.fill_color), attrs["color"])
    rounding = attrs["corner_radius"] * zoom
    ctx.draw_filled_rect_rotated(
        base_sx, base_sy, base_sx + base_sw, base_sy + base_sh,
        background[0], background[1], background[2],
        background[3] * attrs["opacity"],
        attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"], rounding,
    )
    owner = base_sx, base_sy, base_sw, base_sh
    x, y, width, height = _value_part_rect(_value_fill_rect(elem, *owner), owner, attrs)
    if width > 0.0 and height > 0.0:
        ctx.draw_filled_rect_rotated(
            x, y, x + width, y + height,
            fill[0], fill[1], fill[2], fill[3] * attrs["opacity"],
            attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"], rounding,
        )


def _runtime_render_progress(elem, renderer, ui_list, sx, sy, sw, sh,
                             scale_x, scale_y, **_kw):
    material_state = material_visual_state(elem)
    attrs = extract_common(
        elem,
        world_transform_owned=bool(_kw.get("world_transform_owned", False)),
        material_state=material_state,
        material_in_shader=True,
        defer_opacity=_kw.get("retained_packet", False),
    )
    background = _multiply_rgba(_pad_rgba(elem.background_color), attrs["color"])
    fill = _multiply_rgba(_pad_rgba(elem.fill_color), attrs["color"])
    rounding = attrs["corner_radius"] * min(scale_x, scale_y)
    _bind_runtime_material(renderer, ui_list, material_state)
    renderer.add_filled_rect(
        ui_list, sx, sy, sx + sw, sy + sh,
        background[0], background[1], background[2],
        background[3] * attrs["opacity"], rounding,
        attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"],
    )
    owner = sx, sy, sw, sh
    x, y, width, height = _value_part_rect(_value_fill_rect(elem, *owner), owner, attrs)
    if width > 0.0 and height > 0.0:
        _bind_runtime_material(renderer, ui_list, material_state)
        renderer.add_filled_rect(
            ui_list, x, y, x + width, y + height,
            fill[0], fill[1], fill[2], fill[3] * attrs["opacity"], rounding,
            attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"],
        )


def _editor_render_slider(elem, ctx, base_sx, base_sy, base_sw, base_sh, zoom, **kwargs):
    _editor_render_progress(elem, ctx, base_sx, base_sy, base_sw, base_sh, zoom, **kwargs)
    attrs = extract_common(elem)
    handle = _multiply_rgba(_pad_rgba(elem.handle_color), attrs["color"])
    x, y, width, height = _value_fill_rect(elem, base_sx, base_sy, base_sw, base_sh)
    from infernux.ui.enums import UIFillDirection
    size = float(elem.handle_size) * zoom
    if elem.fill_direction in (UIFillDirection.LeftToRight, UIFillDirection.RightToLeft):
        center_x = x + width if elem.fill_direction == UIFillDirection.LeftToRight else x
        center_y = base_sy + base_sh * 0.5
    else:
        center_x = base_sx + base_sw * 0.5
        center_y = y if elem.fill_direction == UIFillDirection.BottomToTop else y + height
    x, y, width, height = _value_part_rect(
        (center_x - size * 0.5, center_y - size * 0.5, size, size),
        (base_sx, base_sy, base_sw, base_sh), attrs,
    )
    ctx.draw_filled_rect_rotated(
        x, y, x + width, y + height,
        handle[0], handle[1], handle[2], handle[3] * attrs["opacity"],
        attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"], size * 0.5,
    )


def _runtime_render_slider(elem, renderer, ui_list, sx, sy, sw, sh,
                           scale_x, scale_y, **kwargs):
    _runtime_render_progress(
        elem, renderer, ui_list, sx, sy, sw, sh, scale_x, scale_y, **kwargs
    )
    material_state = material_visual_state(elem)
    attrs = extract_common(
        elem,
        world_transform_owned=bool(kwargs.get("world_transform_owned", False)),
        material_state=material_state,
        material_in_shader=True,
        defer_opacity=kwargs.get("retained_packet", False),
    )
    handle = _multiply_rgba(_pad_rgba(elem.handle_color), attrs["color"])
    x, y, width, height = _value_fill_rect(elem, sx, sy, sw, sh)
    from infernux.ui.enums import UIFillDirection
    size = float(elem.handle_size) * min(scale_x, scale_y)
    if elem.fill_direction in (UIFillDirection.LeftToRight, UIFillDirection.RightToLeft):
        center_x = x + width if elem.fill_direction == UIFillDirection.LeftToRight else x
        center_y = sy + sh * 0.5
    else:
        center_x = sx + sw * 0.5
        center_y = y if elem.fill_direction == UIFillDirection.BottomToTop else y + height
    _bind_runtime_material(renderer, ui_list, material_state)
    x, y, width, height = _value_part_rect(
        (center_x - size * 0.5, center_y - size * 0.5, size, size),
        (sx, sy, sw, sh), attrs,
    )
    renderer.add_filled_rect(
        ui_list,
        x, y, x + width, y + height,
        handle[0], handle[1], handle[2], handle[3] * attrs["opacity"], size * 0.5,
        attrs["rotation"], attrs["mirror_h"], attrs["mirror_v"],
    )


def _render_visual_neutral_container(_elem, **_kwargs):
    return None


register_ui_renderer("UIFrame", "editor", _render_visual_neutral_container)
register_ui_renderer("UIFrame", "runtime", _render_visual_neutral_container)
register_ui_renderer("UIProgressBar", "editor", _editor_render_progress)
register_ui_renderer("UIProgressBar", "runtime", _runtime_render_progress)
register_ui_renderer("UISlider", "editor", _editor_render_slider)
register_ui_renderer("UISlider", "runtime", _runtime_render_slider)


# These renderers emit only the ScreenUI drawing commands. Third-party
# renderers may use other renderer operations; their existing contract is
# unchanged and they are not captured as retained native geometry.
_RETAINED_RUNTIME_RENDERERS = frozenset({
    _runtime_render_text, _runtime_render_image, _runtime_render_button,
    _runtime_render_progress, _runtime_render_slider, _render_visual_neutral_container,
})


def _can_retain_runtime_commands(element) -> bool:
    cls = type(element)
    if _resolve_renderer(cls, "runtime") in _RETAINED_RUNTIME_RENDERERS:
        return True
    # Follow the same first registration as dispatch. A derived override
    # must not inherit a base renderer's retention contract.
    if _RETAINED_COMPONENTS:
        for base in cls.__mro__:
            if (base.__name__, "runtime") in _RENDERERS:
                return base.__name__ in _RETAINED_COMPONENTS
    return False
