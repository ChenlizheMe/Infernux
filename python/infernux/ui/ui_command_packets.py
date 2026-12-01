"""Retained native UI geometry, owned by one submission target.

Element edits dirty their subscribed groups. Unchanged geometry is published
as an ordered batch, without per-element measurement/key polling each frame.
"""

from itertools import compress
from weakref import WeakSet

from .ui_render_dispatch import _UICommandDependencies, _can_retain_runtime_commands, _element_opacity, resolve_text_layout
from .inx_ui_screen_component import _get_canvas_layout_revision, _get_layout_revision
from .ui_canvas_utils import scene_canvas_cache_key


class UIFrameViewCache:
    """Retain only the views used by the current and preceding World frame."""

    def __init__(self, create):
        self._create = create
        self._worlds = {}

    def get(self, world, epoch, frame, camera):
        source = epoch, frame
        cached = self._worlds.get(world)
        if cached is None or cached[0] != source:
            previous = cached[2] if cached is not None and cached[0][0] == epoch else {}
            cached = source, previous, {}
            self._worlds[world] = cached
        _, previous, current = cached
        entry = current.get(camera)
        if entry is None:
            entry = previous.pop(camera, None)
            if entry is None:
                entry = self._create()
            current[camera] = entry
        return entry

    def retire_world(self, world):
        self._worlds.pop(world, None)


class _CommandGroup:
    def __init__(self, elements, texture_cache, topology_revision):
        self.elements = tuple(elements)
        self.topology_revision = topology_revision
        self.indices = {element: index for index, element in enumerate(self.elements)}
        self.geometry = [None] * len(self.elements)
        self.custom = {index for index, element in enumerate(self.elements)
                       if not _can_retain_runtime_commands(element)}
        self.dirty = set(range(len(self.elements)))
        self.opacities = [1.0] * len(self.elements)
        self.hidden = set()
        self.opacity_dirty = self.dirty - self.custom
        self.layout_revision = None
        self.texture_cache = texture_cache
        self.textures = {}
        for element in self.elements:
            state = element.__dict__
            if '_ui_command_groups' not in state:
                state['_ui_command_groups'] = WeakSet()
            state['_ui_command_groups'].add(self)

    def invalidate(self, element):
        index = self.indices[element]
        self.dirty.add(index)
        if index not in self.custom:
            self.opacity_dirty.add(index)

    def invalidate_alpha(self, element):
        index = self.indices[element]
        if index in self.custom:
            self.dirty.add(index)
        else:
            self.opacity_dirty.add(index)

    def update_opacities(self):
        for index in self.opacity_dirty:
            opacity = _element_opacity(self.elements[index])
            self.opacities[index] = opacity
            if opacity <= 0.0:
                self.hidden.add(index)
            else:
                self.hidden.discard(index)
                if self.geometry[index] is None:
                    self.dirty.add(index)
        self.opacity_dirty.clear()

    def capture(self, index, renderer, draw, args):
        # Consume this edit before drawing: edits made by the draw itself must
        # still reach the next publication, not be erased on its return.
        self.dirty.discard(index)
        if index in self.hidden:
            # Native playback emits no commands for this opacity. Leave the
            # latest geometry to be captured when the element becomes visible.
            self.geometry[index] = None
            self.textures.pop(index, None)
            return
        renderer.begin_command_packet()
        self.texture_cache.begin_command_packet()
        try:
            if index in self.custom:
                draw(self.elements[index], renderer, *args)
            else:
                draw(self.elements[index], renderer, *args, retained_packet=True)
            self.geometry[index] = renderer.end_command_packet()
        except BaseException:
            renderer.abort_command_packet()
            raise
        finally:
            bindings = self.texture_cache.end_command_packet()
            if bindings:
                self.textures[index] = bindings
            else:
                self.textures.pop(index, None)


class _ScopedCommandDependencies:
    """Keep native pose observations alive across unrelated Canvas edits."""

    def __init__(self, invalidate, *, retain_geometry):
        self._invalidate = invalidate
        self._retain_geometry = retain_geometry
        self._canvases = {}
        self._entries = ()
        self._members = None
        self._imported_parts = ()
        self._world = _UICommandDependencies(invalidate, retain_geometry=retain_geometry)
        self.key = None
        self.generation = 0
        self.scopes = None
        self.imported_textures = ()

    @property
    def retain_geometry(self):
        return self._retain_geometry

    @retain_geometry.setter
    def retain_geometry(self, value):
        self._retain_geometry = value
        self._world.retain_geometry = value
        for dependencies in self._canvases.values():
            dependencies.retain_geometry = value

    def topology_revision(self, scope):
        return (self._world if scope is None else self._canvases[scope]).generation

    def revision(self, key, canvases, world_elements):
        # The runtime signature supplies ordered members and each Canvas's
        # topology revision. A reparent with identical flattened order still
        # replaces that Canvas's native ancestor observations.
        if key != self.key:
            self.key = key
            self.generation += 1
            members = key[1]
            if members != self._members:
                self._members = members
                current = {}
                for canvas, _elements, _topology in members:
                    identity = id(canvas)
                    dependencies = self._canvases.get(identity)
                    if dependencies is None:
                        dependencies = _UICommandDependencies(self._invalidate, retain_geometry=self._retain_geometry)
                    current[identity] = dependencies
                self._canvases = current
                self.scopes = {None, *current}
            self._entries = tuple(
                (id(canvas), (canvas,), self._canvases[id(canvas)],
                 (scene_canvas_cache_key(canvas.game_object.scene), elements, topology))
                for canvas, elements, topology in members
            )
            self._world_key = key[0], world_elements
        snapshots = []
        for identity, scoped_canvases, dependencies, local_key in self._entries:
            snapshots.append((identity, dependencies.revision(local_key, scoped_canvases, ())))
        world = self._world.revision(self._world_key, (), world_elements)
        parts = tuple(dependencies.imported_textures for _, _, dependencies, _ in self._entries)
        parts += (self._world.imported_textures,)
        if (len(parts) != len(self._imported_parts)
                or any(current is not previous for current, previous in zip(parts, self._imported_parts))):
            self._imported_parts = parts
            self.imported_textures = tuple(dict.fromkeys(guid for part in parts for guid in part))
        return self.generation, tuple(snapshots), world


class UICommandPackets:
    def __init__(self, texture_cache, *, freeze_custom=False):
        self.freeze_custom = freeze_custom
        self.epoch = None
        self.groups = {}
        self.dependencies = _ScopedCommandDependencies(self._invalidate, retain_geometry=freeze_custom)
        self.prepared_pose_reads = False
        self.pending = []
        self.pending_opacities = []
        self.font_epoch = None
        self.texture_cache = texture_cache
        self.texture_generation = None
        self.has_pending_textures = False
        self.selected_textures_pending = False
        self._texture_engine = None
        self._capture_pending = False
        self._retained_scopes = None

    def begin_capture(self):
        """Advance a retained view to a new source; retries keep its sealed draws."""
        self._capture_pending = True
        self.dependencies.retain_geometry = False
        for group in self.groups.values():
            # Authored draw callbacks can read non-field state. Run them once
            # for each new source even when no serialized field was edited.
            group.dirty.update(group.custom)

    def seal_capture(self):
        self._capture_pending = False
        self.dependencies.retain_geometry = self.freeze_custom

    def _invalidate(self, element):
        for group in self.groups.values():
            if element in group.indices:
                group.invalidate(element)

    def prepare(self, epoch, *, font_epoch=None, texture_engine=None, prepared_pose_reads=False):
        self.prepared_pose_reads = prepared_pose_reads
        self.pending.clear()
        self.pending_opacities.clear()
        self._texture_engine = texture_engine
        self.selected_textures_pending = False
        if font_epoch is not None:
            self.font_epoch = font_epoch
        if epoch != self.epoch:
            self.groups.clear()
            self.epoch = epoch
        scopes = self.dependencies.scopes
        if (scopes is not None and scopes is not self._retained_scopes
                and (not self.freeze_custom or self._capture_pending)):
            self._retained_scopes = scopes
            for scope in self.groups.keys() - scopes:
                del self.groups[scope]
        cache = self.texture_cache
        if cache.has_pending or cache.generation != self.texture_generation:
            self.has_pending_textures = False
            for group in self.groups.values():
                for index, bindings in group.textures.items():
                    self.has_pending_textures |= any(state[1] for state in bindings.values())
                    if any((state[1] and not self.freeze_custom) or cache.binding_state(guid) != state
                           for guid, state in bindings.items()):
                        group.dirty.add(index)
            self.texture_generation = cache.generation

    def measure(self, element, renderer, scale):
        """Measure changed text before any sibling layout is consumed."""
        state = element.__dict__
        if state.get('_text_layout_font_epoch') != self.font_epoch:
            state.pop('_text_layout_key', None)
            state['_text_layout_font_epoch'] = self.font_epoch
        resolve_text_layout(element, renderer.measure_text, scale)

    def _queue_packet(self, group, index):
        opacity = group.opacities[index]
        if opacity <= 0.0:
            return
        self.pending.append(group.geometry[index])
        self.pending_opacities.append(opacity)
        if not self.selected_textures_pending:
            bindings = group.textures.get(index)
            if bindings:
                self.selected_textures_pending = any(state[1] for state in bindings.values())

    def submit_elements(self, elements, renderer, draw, *args, scope=None, scale=1.0, layout_canvas=None):
        # View settings belong to epoch; membership belongs to this scope.
        # A callback's membership edits publish with the next source, never
        # by recreating its sealed group and replaying it on a retry.
        group = self.groups.get(scope)
        elements = tuple(elements)
        topology_revision = self.dependencies.topology_revision(scope)
        if group is None or (
            (group.topology_revision != topology_revision or group.elements != elements)
            and (not self.freeze_custom or self._capture_pending)
        ):
            group = self.groups[scope] = _CommandGroup(elements, self.texture_cache, topology_revision)
        try:
            if self._texture_engine is not None:
                polled = {}
                for index, bindings in group.textures.items():
                    for guid, previous in bindings.items():
                        current = polled.get(guid)
                        if current is None:
                            self.texture_cache._get_imported(self._texture_engine, guid)
                            current = polled[guid] = self.texture_cache.binding_state(guid)
                        if (current[1] and not self.freeze_custom) or current != previous:
                            group.dirty.add(index)
            for index in sorted(group.dirty | group.custom):
                self.measure(group.elements[index], renderer, scale)
            layout_revision = (_get_canvas_layout_revision(layout_canvas) if layout_canvas is not None
                               else _get_layout_revision())
            if group.layout_revision != layout_revision:
                if not self.freeze_custom or self._capture_pending:
                    group.dirty.update(index for index in range(len(group.elements))
                                       if not self.freeze_custom or index not in group.custom)
                group.layout_revision = layout_revision

            if not group.custom:
                group.update_opacities()
                for index in sorted(group.dirty):
                    group.capture(index, renderer, draw, args)
                if group.hidden:
                    if len(group.hidden) == len(group.geometry):
                        return
                    self.pending.extend(compress(group.geometry, group.opacities))
                    self.pending_opacities.extend(filter(None, group.opacities))
                else:
                    self.pending.extend(group.geometry)
                    self.pending_opacities.extend(group.opacities)
                if not self.selected_textures_pending:
                    self.selected_textures_pending = any(
                        state[1] for index, bindings in group.textures.items() if index not in group.hidden
                        for state in bindings.values())
                return

            # Custom draws keep their authored position and real renderer.
            # They may mutate a later sibling; observe that edit before it is
            # submitted, just as the ordinary sequential draw path does.
            for index, _element in enumerate(group.elements):
                if index in group.custom and (not self.freeze_custom or index in group.dirty):
                    self.flush(renderer)
                    # Native object/transform bindings require a command
                    # packet even for authored draws. Record and enqueue it
                    # here every submission; do not retain it as a clean draw.
                    group.capture(index, renderer, draw, args)
                    self._queue_packet(group, index)
                    # A custom draw may change any text's intrinsic size.
                    # Publish those sizes before the next sibling consumes
                    # layout, including text already drawn earlier this frame.
                    # Clean groups do no extra work; the text layout key keeps
                    # unchanged glyph measurements cached.
                    for dirty_index in sorted(group.dirty):
                        self.measure(group.elements[dirty_index], renderer, scale)
                    layout_revision = (_get_canvas_layout_revision(layout_canvas) if layout_canvas is not None
                                       else _get_layout_revision())
                    if layout_revision != group.layout_revision:
                        if not self.freeze_custom or self._capture_pending:
                            # New-source reflow updates builtins. A custom draw
                            # already run for this source must remain sealed.
                            group.dirty.update(index for index in range(len(group.elements))
                                               if not self.freeze_custom or index not in group.custom)
                        group.layout_revision = layout_revision
                else:
                    group.update_opacities()
                    if index in group.dirty:
                        group.capture(index, renderer, draw, args)
                    self._queue_packet(group, index)
        except BaseException:
            # Discard an incomplete publication; do not keep stale packets as
            # a fallback or retry the failed draw here.
            self.groups.clear()
            self.pending.clear()
            self.pending_opacities.clear()
            raise

    def flush(self, renderer):
        if self.pending:
            # Append resolves native World spans too. Scope just that engine
            # call, including intermediate flushes before custom callbacks.
            if self.prepared_pose_reads:
                previous = renderer._set_prepared_pose_reads(True)
                try:
                    renderer.append_command_packets(self.pending, self.pending_opacities)
                finally:
                    renderer._set_prepared_pose_reads(previous)
            else:
                renderer.append_command_packets(self.pending, self.pending_opacities)
            self.pending.clear()
            self.pending_opacities.clear()
