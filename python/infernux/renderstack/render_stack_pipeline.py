"""
RenderStackPipeline — Engine-level entry point bridge to RenderStack.

This class inherits from ``RenderPipeline`` (the engine's existing render
pipeline callback) and acts as the sole coupling point between the engine's
render loop and the RenderStack system.

When the engine calls ``RenderPipeline.render()``, this class:
1. Finds the scene's RenderStack component
2. If found → delegates to ``RenderStack.render()``
3. If not found → executes the engine's default forward pipeline

Usage::

    context.set_render_pipeline(RenderStackPipeline())

The C++ engine side does not need to know about RenderStack — it only
interacts with the standard ``RenderPipeline`` interface.
"""

from __future__ import annotations

from collections import OrderedDict
import weakref

from infernux.lib import SceneManager
from infernux.renderstack.render_pipeline import RenderPipeline
from infernux.renderstack.render_stack import RenderStack


def _scene_cache_key(scene) -> int:
    if scene is None:
        return 0
    world_id = getattr(scene, "world_id", None)
    return int(world_id) if world_id is not None else id(scene)


def _build_default_graph(output_samples: int = 0):
    from infernux.rendergraph.graph import RenderGraph
    from infernux.renderstack.default_forward_pipeline import DefaultForwardPipeline

    pipeline = DefaultForwardPipeline()
    graph = RenderGraph(pipeline.name, output_samples=output_samples)
    pipeline.define_topology(graph)
    graph.set_output("color")
    return graph.build()


class RenderStackPipeline(RenderPipeline):
    """Bridge between the engine render entry point and RenderStack.

    Each scene can have only one active RenderStack. When no RenderStack is
    present, the default forward path is the authoritative pipeline.
    """

    # Leading '_' keeps discover_pipelines() from listing this internal class.
    name: str = "_RenderStackBridge"

    def __init__(self) -> None:
        super().__init__()
        # The no-RenderStack case has one explicit default graph. It is not a
        # recovery path for a broken authored RenderStack.
        self._default_graphs = {}
        # Bounded LRU cache per loaded Scene so unloaded scenes do not accumulate.
        self._cached_stacks: OrderedDict[int, tuple[int, weakref.ReferenceType | None]] = OrderedDict()

    def render(self, context, view) -> None:
        """Render one engine-owned view."""
        self._render(context, view)

    def _render(self, context, view, *, prepare_screen_ui=None) -> None:
        render_stack = self._find_render_stack(context)

        if render_stack is not None:
            render = render_stack.render
            if prepare_screen_ui is not None:
                if getattr(render, "__func__", None) is RenderStack.render:
                    render_stack._render(context, view, prepare_screen_ui=prepare_screen_ui)
                    return
                if not prepare_screen_ui(context, view):
                    return
            render(context, view)
        elif prepare_screen_ui is None or prepare_screen_ui(context, view):
            self._render_default(context, view)

    def should_render_view(self, view) -> bool:
        # Selection runs inside this new view's native WorldExecutionScope.
        # A presentation variant bypasses selection and keeps its sealed F.
        stack = self._find_scene_render_stack(SceneManager.instance().get_active_scene())
        if stack is None:
            return True
        pipeline = stack._pipeline
        if pipeline is None:
            pipeline = stack.pipeline
        should_render = pipeline.should_render_view
        if getattr(should_render, "__func__", None) is RenderPipeline.should_render_view:
            return True
        return should_render(view)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _find_render_stack(self, context):
        return self._find_scene_render_stack(context.scene)

    def _find_scene_render_stack(self, scene):
        """Find the active RenderStack in the current scene.

        Lookup order:
        1. Per-Scene active RenderStack directory
        2. Per-Scene cached scan result, invalidated by ``structure_version``
        3. Full scene scan across Python components
        4. ``None`` to select the engine default renderer
        """
        if scene is None:
            return None

        # The render context owns scene authority.  A process-global cached
        # component may still be alive while a retained old world is being
        # retired, but it must never drive another scene's graph.
        inst = RenderStack.instance(scene)
        if inst is not None:
            return inst

        # Spawning or destroying objects advances structure_version. Without
        # any bound candidate, a rescan of every GameObject cannot find one.
        if not RenderStack.has_bound_candidate(scene):
            return None

        # Fast path: use cached scan result if structure hasn't changed
        scene_key = _scene_cache_key(scene)
        ver = scene.structure_version
        cached_entry = self._cached_stacks.get(scene_key)
        if cached_entry is not None and cached_entry[0] == ver:
            self._cached_stacks.move_to_end(scene_key)
            cached_ref = cached_entry[1]
            cached = cached_ref() if cached_ref is not None else None
            if cached_ref is not None and (
                cached is None
                or not RenderStack._is_effectively_active(
                    cached,
                    scene=scene,
                )
            ):
                self._cached_stacks[scene_key] = (ver, None)
                return None
            if cached is not None:
                RenderStack.activate_instance(cached, scene)
            return cached

        # Slow path: scan scene (only when structure changes)
        found = None
        for obj in scene.get_all_objects():
            if not obj.is_active_in_hierarchy():
                continue
            for comp in obj.get_py_components():
                if isinstance(comp, RenderStack) and RenderStack._is_effectively_active(
                    comp,
                    scene=scene,
                ):
                    found = comp
                    break
            if found is not None:
                break

        self._cached_stacks[scene_key] = (ver, weakref.ref(found) if found is not None else None)
        self._cached_stacks.move_to_end(scene_key)
        while len(self._cached_stacks) > 16:
            self._cached_stacks.popitem(last=False)
        if found is not None:
            RenderStack.refresh_active_instance(scene)
        return found

    def _render_default(self, context, view) -> None:
        """Authoritative rendering path used when no RenderStack exists.

        This builds a graph directly from ``DefaultForwardPipeline`` without
        injecting any user passes.
        """
        samples = context.output_samples
        description = self._default_graphs.get(samples)
        if description is None:
            description = self._default_graphs[samples] = _build_default_graph(samples)
            from infernux.debug import Debug

            screen_ui_passes = tuple(
                render_pass.name
                for render_pass in description.passes
                if "ScreenUI" in render_pass.name
            )
            Debug.log_debug(
                "INFERNUX_RENDER_GRAPH_READY pipeline='Default Forward' "
                f"passes={len(description.passes)} "
                f"screen_ui={','.join(screen_ui_passes) or 'none'}"
            )

        context.render_with_graph(description)
