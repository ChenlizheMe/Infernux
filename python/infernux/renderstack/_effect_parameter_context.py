"""Isolated graph-builder state for replaying one mounted effect's values."""
from __future__ import annotations

from heapq import merge
from itertools import compress, islice

from infernux.lib import GraphTextureDesc
from infernux.rendergraph.graph import BufferHandle, RenderGraph, RenderPassBuilder, TextureHandle, WorkBinding
from infernux.renderstack.pass_result import PassResult
from infernux.renderstack.resource_bus import ResourceBus


class _NewEffectInput(Exception):
    """A parameter edit first requested an input absent from the recorded graph."""


def _require_graph_rebuild(*_):
    raise _NewEffectInput


def _fork(graph, resources):
    # Clone builder-owned Python state, keeping imported GPU owners borrowed.
    # deepcopy would attempt to copy native allocations and renderer handles.
    memo = {}

    def clone(value):
        identity = id(value)
        if identity in memo:
            return memo[identity]
        if isinstance(value, (RenderGraph, RenderPassBuilder, TextureHandle, BufferHandle, WorkBinding, PassResult)):
            if isinstance(value, TextureHandle):
                result = GraphTextureDesc.__new__(type(value))
                GraphTextureDesc.__init__(result, value)
            else:
                result = object.__new__(type(value))
            memo[identity] = result
            result.__dict__.update({key: clone(item) for key, item in vars(value).items()})
            if isinstance(result, RenderGraph):
                # These closures compile pipeline stages into the live graph.
                # A value replay records this effect, not the enclosing stack.
                result._injection_callback = None
                result._effect_stage_callback = None
            elif isinstance(result, PassResult):
                # Inputs actually consumed by setup are frozen after its first
                # recording. A replay must never invoke a live graph closure.
                if value._materialize is not None:
                    result._materialize = _require_graph_rebuild
                result._providers = dict.fromkeys(value._providers, _require_graph_rebuild)
            return result
        if isinstance(value, dict):
            result = {}
            memo[identity] = result
            result.update((clone(key), clone(item)) for key, item in value.items())
            return result
        if isinstance(value, list):
            result = []
            memo[identity] = result
            result.extend(clone(item) for item in value)
            return result
        if isinstance(value, tuple):
            result = tuple(clone(item) for item in value)
            memo[identity] = result
            return result
        if isinstance(value, set):
            result = {clone(item) for item in value}
            memo[identity] = result
            return result
        return value

    forked = clone(graph)
    return forked, ResourceBus(clone(resources), graph=forked)


def _freeze(value):
    if isinstance(value, WorkBinding):
        return ("work_binding", value.name)
    if isinstance(value, dict):
        return tuple((key, _freeze(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(value)
    return value


def _freeze_texture(handle):
    return GraphTextureDesc(handle), _freeze(vars(handle))


def _freeze_work_binding(binding):
    return (
        binding.name,
        # Keep the immutable recipe alive as well as comparing identity:
        # equal port layouts do not imply equal prepared computation.
        id(binding._native), binding._native,
        tuple(sorted((name, source.name, source.byte_offset, source.byte_size)
                     for name, source in binding._input_bindings.items())),
    )


def _freeze_pass(render_pass):
    return _freeze({
        key: tuple(value) if key == "_parameters" else value
        for key, value in vars(render_pass).items()
        if key not in {"_graph", "_order", "_parameter_block"}
    })


def graph_structure(graph):
    """Exact builder structure, excluding only dynamic parameter values."""
    return (
        tuple(_freeze_texture(handle) for handle in sorted(graph._textures, key=lambda x: x.name)),
        tuple(_freeze(vars(handle)) for handle in sorted(graph._buffers, key=lambda x: x.name)),
        tuple(_freeze_work_binding(binding) for binding in sorted(graph._work_bindings, key=lambda x: x.name)),
        tuple(_freeze_pass(render_pass) for render_pass in sorted(graph._passes, key=lambda p: p._order)),
        tuple(graph.topology_sequence),
        graph._output, graph._linear_output, graph._msaa_samples,
        graph._temporal_jitter,
    )


class EffectGraphCheckpoint:
    """The mount owns its declarations. Lazy inputs belong to their publishing stage."""

    def __init__(self, graph, scope):
        self.prefix = scope + "/"
        self.order = (*graph._order_prefix, graph._topology_serial)
        self.first_pass = graph.pass_count
        self.first_topology = len(graph._topology)
        self.options = {key: getattr(graph, key) for key in (
            "_output", "_linear_output", "_msaa_samples", "_temporal_jitter")}

    def passes(self, graph):
        return [p for p in graph._passes[self.first_pass:] if p.name.startswith(self.prefix)]

    def discard_mount(self, graph):
        for items in (graph._passes, graph._work_bindings):
            items[:] = [item for item in items if not item.name.startswith(self.prefix)]
        for resources in (graph._textures_by_name, graph._buffers_by_name):
            for name in tuple(resources):
                if name.startswith(self.prefix):
                    del resources[name]
        # Descendants of earlier publications can be appended during setup.
        # Compare their publication position at the depth of this mount.
        additions = graph._topology[self.first_topology:]
        keep = [order[:len(self.order)] <= self.order for order, _, _ in additions]
        for kind, declarations in (("ip", graph._injection_points_list),
                                   ("effect_stage", graph._effect_stages_list)):
            flags = [retain for (_, entry_kind, _), retain in zip(additions, keep) if entry_kind == kind]
            if flags:
                declarations[-len(flags):] = compress(declarations[-len(flags):], flags)
        graph._topology[self.first_topology:] = compress(additions, keep)
        graph._pass_results = {
            name: result for name, result in graph._pass_results.items()
            if not result._name_scopes or not (result._name_scopes[-1] + "/").startswith(self.prefix)
        }
        for key, value in self.options.items():
            setattr(graph, key, value)


class EffectParameterContext:
    """Frozen external inputs, with this mount's own declarations removed."""

    def __init__(self, graph, resources, mount):
        self._graph, frozen_bus = _fork(graph, resources)
        mount.discard_mount(self._graph)
        self._resources = frozen_bus.snapshot()
        self._mount = mount

        g = self._graph
        self._n_tex = len(g._textures)
        self._n_buf = len(g._buffers)
        self._n_wb = len(g._work_bindings)
        self._n_pass = len(g._passes)
        self._n_topo = len(g._topology)
        self._n_ip = len(g._injection_points_list)
        self._n_es = len(g._effect_stages_list)
        self._topology_serial = g._topology_serial
        self._pass_result_revision = g._pass_result_revision
        self._pass_results = dict(g._pass_results)
        self._pass_result_scopes = tuple(g._pass_result_scopes)
        self._display_encoded_outputs = set(g._display_encoded_outputs)
        self._geometry_buffer_requirements = g._geometry_buffer_requirements
        self._options = (
            g._output, g._linear_output, g._msaa_samples, g._temporal_jitter,
            g._standard_display_tail, g._scene_radiance, g._builtin_anti_aliasing,
        )
        self._base_buffer_usages = tuple(b.usage for b in g._buffers)

        self._base_tex_sorted = tuple(sorted(
            ((h.name, i, _freeze_texture(h)) for i, h in enumerate(g._textures)),
            key=lambda item: (item[0], item[1]),
        ))
        self._base_tex_tuple = tuple(item[2] for item in self._base_tex_sorted)

        self._base_buf_sorted = tuple(sorted(
            ((h.name, i, _freeze(vars(h))) for i, h in enumerate(g._buffers)),
            key=lambda item: (item[0], item[1]),
        ))
        self._base_buf_tuple = tuple(item[2] for item in self._base_buf_sorted)

        self._base_wb_sorted = tuple(sorted(
            ((b.name, i, _freeze_work_binding(b)) for i, b in enumerate(g._work_bindings)),
            key=lambda item: (item[0], item[1]),
        ))
        self._base_wb_tuple = tuple(item[2] for item in self._base_wb_sorted)

        self._base_pass_sorted = tuple(sorted(
            ((p._order, i, _freeze_pass(p)) for i, p in enumerate(g._passes)),
            key=lambda item: (item[0], item[1]),
        ))
        self._base_pass_tuple = tuple(item[2] for item in self._base_pass_sorted)
        self._max_base_pass_order = self._base_pass_sorted[-1][0] if self._base_pass_sorted else ()

        self._base_topo_sorted = tuple(sorted(g._topology))
        self._base_topo_tuple = tuple((k, l) for _, k, l in self._base_topo_sorted)
        self._max_base_topo_order = self._base_topo_sorted[-1][0] if self._base_topo_sorted else ()

    def _incremental_structure(self, g):
        n_tex = self._n_tex
        if len(g._textures) == n_tex:
            tex_tuple = self._base_tex_tuple
        else:
            new_tex = sorted(
                ((h.name, i, _freeze_texture(h)) for i, h in enumerate(islice(g._textures, n_tex, None), n_tex)),
                key=lambda item: (item[0], item[1]),
            )
            tex_tuple = tuple(
                item[2] for item in merge(self._base_tex_sorted, new_tex, key=lambda item: (item[0], item[1]))
            )

        n_buf = self._n_buf
        buf_usages_same = all(b.usage == usage for b, usage in zip(g._buffers, self._base_buffer_usages))
        if buf_usages_same and len(g._buffers) == n_buf:
            buf_tuple = self._base_buf_tuple
        elif buf_usages_same:
            new_buf = sorted(
                ((h.name, i, _freeze(vars(h))) for i, h in enumerate(islice(g._buffers, n_buf, None), n_buf)),
                key=lambda item: (item[0], item[1]),
            )
            buf_tuple = tuple(
                item[2] for item in merge(self._base_buf_sorted, new_buf, key=lambda item: (item[0], item[1]))
            )
        else:
            buf_tuple = tuple(_freeze(vars(handle)) for handle in sorted(g._buffers, key=lambda x: x.name))

        n_wb = self._n_wb
        if len(g._work_bindings) == n_wb:
            wb_tuple = self._base_wb_tuple
        else:
            new_wb = sorted(
                ((b.name, n_wb + i, _freeze_work_binding(b)) for i, b in enumerate(g._work_bindings[n_wb:])),
                key=lambda item: (item[0], item[1]),
            )
            wb_tuple = tuple(
                item[2] for item in merge(self._base_wb_sorted, new_wb, key=lambda item: (item[0], item[1]))
            )

        n_pass = self._n_pass
        added_passes = g._passes[n_pass:]
        if not added_passes:
            pass_tuple = self._base_pass_tuple
        elif all(p._order > self._max_base_pass_order for p in added_passes):
            pass_tuple = self._base_pass_tuple + tuple(
                _freeze_pass(p) for p in sorted(added_passes, key=lambda p: p._order)
            )
        else:
            new_passes = sorted(
                ((p._order, n_pass + i, _freeze_pass(p)) for i, p in enumerate(added_passes)),
                key=lambda item: (item[0], item[1]),
            )
            pass_tuple = tuple(
                item[2] for item in merge(self._base_pass_sorted, new_passes, key=lambda item: (item[0], item[1]))
            )

        added_topo = g._topology[self._n_topo:]
        if not added_topo:
            topo_tuple = self._base_topo_tuple
        elif all(order > self._max_base_topo_order for order, _, _ in added_topo):
            topo_tuple = self._base_topo_tuple + tuple((k, l) for _, k, l in sorted(added_topo))
        else:
            topo_tuple = tuple((k, l) for _, k, l in merge(self._base_topo_sorted, sorted(added_topo)))

        return (
            tex_tuple, buf_tuple, wb_tuple, pass_tuple, topo_tuple,
            g._output, g._linear_output, g._msaa_samples, g._temporal_jitter,
        )

    def record(self, source, feature, binding_id):
        g = self._graph
        bus = ResourceBus(dict(self._resources), graph=g)
        try:
            with g.name_scope(f"effects/{binding_id}"):
                feature.instantiate(source).setup_passes(g, bus)
            passes = self._mount.passes(g)
            structure = self._incremental_structure(g)
        except _NewEffectInput:
            return None
        finally:
            # Replay only appends declarations after the checkpoint. Drop them
            # in reverse declaration order, including any partial failed setup.
            while g.texture_count > self._n_tex:
                g._textures_by_name.popitem()
            while g.buffer_count > self._n_buf:
                g._buffers_by_name.popitem()
            del g._work_bindings[self._n_wb:]
            del g._passes[self._n_pass:]
            del g._topology[self._n_topo:]
            del g._injection_points_list[self._n_ip:]
            del g._effect_stages_list[self._n_es:]
            for buffer, usage in zip(g._buffers, self._base_buffer_usages):
                if buffer.usage != usage:
                    buffer.usage = usage
            g._topology_serial = self._topology_serial
            g._pass_result_revision = self._pass_result_revision
            if len(g._pass_results) != len(self._pass_results) or g._pass_results != self._pass_results:
                g._pass_results = dict(self._pass_results)
            if g._display_encoded_outputs != self._display_encoded_outputs:
                g._display_encoded_outputs = set(self._display_encoded_outputs)
            g._geometry_buffer_requirements = self._geometry_buffer_requirements
            (
                g._output, g._linear_output, g._msaa_samples, g._temporal_jitter,
                g._standard_display_tail, g._scene_radiance, g._builtin_anti_aliasing,
            ) = self._options
            g._name_scopes.clear()
            g._effect_resource_scopes.clear()
            # Repeated edits must still see the stage that owns this mount.
            g._pass_result_scopes[:] = self._pass_result_scopes
            g._order_prefix = ()
        return passes, structure
