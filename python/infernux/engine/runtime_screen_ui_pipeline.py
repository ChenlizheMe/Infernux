"""Native render-pipeline integration for runtime Screen UI submission."""

from __future__ import annotations

from infernux.lib import RenderPipelineCallback
from infernux.renderstack.render_stack_pipeline import RenderStackPipeline


class RuntimeScreenUIRenderPipeline(RenderPipelineCallback):
    """Submit Screen UI before delegating each engine-owned camera render."""

    def __init__(self, submission, delegate) -> None:
        super().__init__()
        self._submission = submission
        self._delegate = delegate

    def collect_presentation_pose_objects(self):
        return self._submission.collect_presentation_pose_objects()

    def _retire_ui_world(self, world):
        self._submission.retire_world(world)

    def prepare_world_ui(self, context):
        from infernux.lib._Infernux import _PresentationPosePending
        try:
            if not context._has_screen_ui_snapshot:
                self._submission.submit(
                    force=True, world_id=context._ui_world_id, target_size=(1, 1), camera_size=(1, 1),
                    prepared_pose_reads=bool(context._ui_author_revision),
                    capture_key=(context._ui_world_id, context._ui_world_epoch, context._ui_completed_frame,
                                 context._ui_author_revision, 0),
                    world_only=True,
                )
            return self._submission.capture_completed(context)
        except _PresentationPosePending:
            return False

    def prepare_view_ui(self, context, view):
        from infernux.lib._Infernux import _PresentationPosePending
        try:
            if not context._has_screen_ui_snapshot:
                self._submission.submit(
                    force=True, world_id=view.world_id,
                    target_size=(view.output_width, view.output_height),
                    camera_size=(view.pixel_width, view.pixel_height),
                    prepared_pose_reads=True,
                    capture_key=(view.world_id, view.simulation_epoch, context._ui_completed_frame,
                                 view.presentation_revision, view.camera_id),
                    include_world=False,
                )
            return self._submission.capture_completed(context)
        except _PresentationPosePending:
            return False

    def should_render_view(self, view) -> bool:
        return self._delegate.should_render_view(view)

    def _prepare_screen_ui(self, context, view) -> bool:
        completed = context.capturing_completed_world
        published_world_ui = context._uses_published_world_ui
        if not context._has_screen_ui_snapshot and not context._uses_shared_scene_ui:
            self._submission.submit(
                force=completed,
                world_id=view.world_id,
                target_size=(view.output_width, view.output_height),
                camera_size=(view.pixel_width, view.pixel_height),
                completed_view=view if completed else None,
                include_world=not published_world_ui,
            )
            if completed and not self._submission.capture_completed(context):
                return False
        return True

    def render(self, context, view) -> None:
        render = self._delegate.render
        if (
            type(self._delegate) is RenderStackPipeline
            and context.capturing_completed_world
            and view.render_to_texture
            and getattr(render, "__func__", None) is RenderStackPipeline.render
        ):
            self._delegate._render(context, view, prepare_screen_ui=self._prepare_screen_ui)
        elif self._prepare_screen_ui(context, view):
            render(context, view)

    def dispose(self) -> None:
        self._delegate.dispose()
