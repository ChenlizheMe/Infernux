"""Owner-thread publication of background programs, independent of scene readiness."""
from dataclasses import dataclass
import time
import weakref


@dataclass
class _Preparation:
    scene: weakref.ReferenceType
    started: float
    handle: object = None


class SceneProgramPreparation:
    def __init__(self, begin=None):
        self._begin = begin
        self._pending = {}
        self.last_result = {}

    @staticmethod
    def _owner(scene):
        return int(scene.world_id)

    def request(self, scene):
        owner = self._owner(scene)
        self._cancel(owner)
        self._pending[owner] = _Preparation(weakref.ref(scene), time.perf_counter())
        self._advance_checked(owner)

    def _cancel(self, owner):
        item = self._pending.pop(owner, None)
        if item is not None and item.handle is not None:
            item.handle.cancel()

    def retain(self, scenes):
        owners = {self._owner(scene) for scene in scenes}
        for owner in tuple(self._pending):
            if owner not in owners:
                self._cancel(owner)

    def cancel_all(self):
        for owner in tuple(self._pending):
            self._cancel(owner)

    def poll(self):
        for owner in tuple(self._pending):
            self._advance_checked(owner)

    def _advance_checked(self, owner):
        try:
            self._advance(owner)
        except Exception as error:
            item = self._pending[owner]
            self._cancel(owner)
            self.last_result = dict(world_id=owner, elapsed_seconds=time.perf_counter()-item.started,
                                    programs_prepared=False, error=str(error))
            self._report_error(owner, error)

    @staticmethod
    def _report_error(owner, error):
        from infernux.debug import Debug
        Debug.log_error(f"Scene {owner} GPU physics program preparation failed: {error}")

    def _advance(self, owner):
        item = self._pending[owner]
        scene = item.scene()
        if scene is None:
            self._cancel(owner)
            return
        if item.handle is None:
            if self._begin is None:
                from infernux.lib import Physics
                self._begin = Physics._prepare_scene_programs
            accepted, item.handle = self._begin(scene)
            if not accepted:
                return
        if item.handle is None or item.handle.prepare_pipelines():
            self.last_result = dict(world_id=owner, elapsed_seconds=time.perf_counter()-item.started,
                                    programs_prepared=item.handle is not None)
            del self._pending[owner]

    @property
    def pending_count(self):
        return len(self._pending)
