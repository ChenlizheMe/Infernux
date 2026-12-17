"""Program preparation never gates a scene or retains a retired scene owner."""
import gc
import weakref

from infernux.engine.scene_program_preparation import SceneProgramPreparation


class Scene:
    def __init__(self, owner):
        self.world_id = owner


class Programs:
    def __init__(self):
        self.ready = False
        self.cancelled = False
        self.polls = 0

    def prepare_pipelines(self):
        self.polls += 1
        return self.ready

    def cancel(self):
        self.cancelled = True


def test_loading_can_finish_while_programs_remain_pending():
    scene = Scene(1)
    work = Programs()
    service = SceneProgramPreparation(lambda owner: (True, work))
    assert service.request(scene) is None
    assert service.pending_count == 1
    service.poll()
    assert service.pending_count == 1
    work.ready = True
    service.poll()
    assert service.pending_count == 0
    assert service.last_result['programs_prepared']
    assert not work.cancelled


def test_retiring_one_owner_keeps_other_additive_preparation():
    first, second = Scene(10), Scene(20)
    works = {10: Programs(), 20: Programs()}
    service = SceneProgramPreparation(lambda scene: (True, works[scene.world_id]))
    service.request(first)
    service.request(second)
    service.retain([second])
    assert works[10].cancelled and not works[20].cancelled
    assert service.pending_count == 1
    works[20].ready = True
    service.poll()
    assert service.last_result['world_id'] == 20


def test_reloaded_same_owner_cancels_old_request():
    first, replacement = Scene(10), Scene(10)
    works = [Programs(), Programs()]
    service = SceneProgramPreparation(lambda scene: (True, works[0 if scene is first else 1]))
    service.request(first)
    service.request(replacement)
    assert works[0].cancelled and not works[1].cancelled


def test_pending_shape_publication_retries_without_holding_scene():
    scene = Scene(10)
    reference = weakref.ref(scene)
    attempts = []
    service = SceneProgramPreparation(lambda scene: (attempts.append(scene.world_id) and False, None))
    service.request(scene)
    service.poll()
    assert attempts == [10, 10]
    del scene
    gc.collect()
    assert reference() is None
    service.poll()
    assert service.pending_count == 0


def test_cpu_scene_and_shutdown_do_not_wait_for_programs():
    cpu, gpu = Scene(1), Scene(2)
    work = Programs()
    service = SceneProgramPreparation(lambda scene: (True, None if scene is cpu else work))
    service.request(cpu)
    assert service.pending_count == 0 and not service.last_result['programs_prepared']
    service.request(gpu)
    service.cancel_all()
    assert work.cancelled and service.pending_count == 0


def test_failed_owner_does_not_block_another_scene(monkeypatch):
    first, second = Scene(1), Scene(2)
    work = Programs()
    errors = []
    def begin(scene):
        if scene is first:
            raise RuntimeError('driver preparation failed')
        return True, work
    service = SceneProgramPreparation(begin)
    monkeypatch.setattr(service, '_report_error', lambda owner, error: errors.append((owner, str(error))))
    service.request(first)
    service.request(second)
    assert errors == [(1, 'driver preparation failed')]
    assert service.pending_count == 1
    work.ready = True
    service.poll()
    assert service.pending_count == 0 and service.last_result['world_id'] == 2
