"""Immutable runtime dispatch publications and safe-point semantics."""

from __future__ import annotations

import threading

import pytest

from infernux.components._component_lifecycle import (
    ComponentLifecycleMixin,
    RuntimeExecutionScheduler,
)
from infernux.components.script_loader import (
    ComponentBodyReloadRequest,
    ComponentBodyReloadTransaction,
    _plan_component_class_body_patch,
)
from infernux.components.registry import snapshot_component_registry_state
from infernux.engine.runtime_dispatch import (
    build_type_dispatch_descriptor,
    current_runtime_epoch,
    publish_runtime_dispatch_epoch,
    resolve_runtime_method,
)


def test_inherited_signature_reused_without_stale_contracts(monkeypatch):
    from infernux.engine import runtime_dispatch as dispatch

    def action(self, count: int):
        pass

    def renamed(self, count, other):
        pass

    calls = []
    inspect_contract = dispatch._inspect_method_call_contract

    def observe(function, kind):
        calls.append(kind)
        return inspect_contract(function, kind)

    monkeypatch.setattr(dispatch, "_inspect_method_call_contract", observe)
    first = dispatch.RuntimeMethodDescriptor("action", action, "instance")
    second = dispatch.RuntimeMethodDescriptor("other", action, "instance")
    assert calls == ["instance"]
    assert first.signature == second.signature and first.accepted_arg_counts == (1,)
    action.__annotations__["count"] = "float"
    assert dispatch.RuntimeMethodDescriptor("action", action, "instance").signature != first.signature
    assert dispatch.RuntimeMethodDescriptor("action", action, "static").accepted_arg_counts == (2,)
    action.__code__ = renamed.__code__
    assert dispatch.RuntimeMethodDescriptor("action", action, "instance").accepted_arg_counts == (2,)
    action.__defaults__ = (3,)
    assert dispatch.RuntimeMethodDescriptor("action", action, "instance").accepted_arg_counts == (1, 2)
    assert first.accepted_arg_counts == (1,)


def test_inherited_class_contract_rechecks_defaults_and_annotations(monkeypatch):
    from infernux.engine import runtime_dispatch as dispatch

    class Base:
        @classmethod
        def action(cls, active=False):
            pass

    class Other(Base):
        pass

    calls = []
    inspect_method = dispatch._inspect_method_call_contract

    def inspect(raw, kind):
        calls.append(kind)
        return inspect_method(raw, kind)

    monkeypatch.setattr(dispatch, "_inspect_method_call_contract", inspect)
    method = Base.action.__func__
    method.__annotations__ = {"active": bool, "return": None}

    def describe(owner):
        return dispatch.RuntimeMethodDescriptor("action", owner.action, "class").signature

    assert describe(Base) == describe(Other)
    assert calls == ["class"]
    method.__defaults__ = (True,)
    assert "True" in describe(Base)
    method.__annotations__["active"] = str
    assert "str" in describe(Other)
    values = []
    method.__defaults__ = (values,)
    before = describe(Base)
    values.append(1)
    assert describe(Base) != before
    assert len(calls) == 5


class _EpochProbe(ComponentLifecycleMixin):
    def __init__(self) -> None:
        self._component_id = 1
        self._execution_order = 0
        self._native_generation = 1
        self._enabled = True
        self._is_destroyed = False
        self.calls: list[str] = []

    @property
    def component_id(self) -> int:
        return self._component_id

    @property
    def execution_order(self) -> int:
        return self._execution_order

    def fixed_update(self, _delta_time: float) -> None:
        self.calls.append("fixed-old")

    def update(self, _delta_time: float) -> None:
        self.calls.append(self.helper())

    def late_update(self, _delta_time: float) -> None:
        self.calls.append("late-old")

    def helper(self) -> str:
        return "helper-old"


@pytest.fixture
def _publish():
    """Publish bare mixin probes explicitly and unwind each owner transaction."""
    publications = []

    def publish(component_type, instance):
        del instance
        publication = publish_runtime_dispatch_epoch((component_type,))
        publication.commit()
        publications.append(publication)
        return publication

    try:
        yield publish
    finally:
        for publication in reversed(publications):
            publication.rollback()


def test_lifecycle_scopes_follow_the_published_body_not_the_live_class(monkeypatch, _publish):
    from functools import wraps

    from infernux.components import _component_lifecycle as lifecycle
    from infernux.components.component import InxComponent

    class Probe(_EpochProbe):
        on_destroy = InxComponent.on_destroy
        on_after_deserialize = InxComponent.on_after_deserialize

    component = Probe()
    _publish(Probe, component)
    empty_epoch = current_runtime_epoch()
    entries = []
    enter = lifecycle.component_execution
    monkeypatch.setattr(lifecycle, "component_execution", lambda obj: entries.append(obj) or enter(obj))

    @wraps(InxComponent.on_destroy)
    def destroy(self):
        self.calls.append("destroy")

    Probe.on_destroy = destroy
    Probe.on_after_deserialize = lambda self: self.calls.append("restore")
    component._call_on_after_deserialize()
    assert component._safe_lifecycle_call("on_destroy")
    assert entries == []
    _publish(Probe, component)
    component._call_on_after_deserialize()
    assert component._safe_lifecycle_call("on_destroy")
    assert component._safe_lifecycle_call("on_destroy", epoch=empty_epoch)
    assert component.calls == ["restore", "destroy"]
    assert entries == [component, component]


def test_callback_diagnostic_resolves_only_after_that_phase_succeeds(monkeypatch, _publish):
    from infernux.debug import Debug, DebugConsole

    monkeypatch.setattr(DebugConsole, "_instance", None)
    console = DebugConsole.instance()

    class RecoveryProbe(_EpochProbe):
        broken_update = True
        broken_fixed = True

        def update(self, _delta_time):
            if self.broken_update:
                raise ValueError("update failed")

        def fixed_update(self, _delta_time):
            if self.broken_fixed:
                raise ValueError("fixed failed")

    probe = RecoveryProbe()
    _publish(RecoveryProbe, probe)
    scheduler = RuntimeExecutionScheduler(world_id=0)
    scheduler.register_component(probe)
    frame = scheduler.begin_frame()

    def invoke(phase):
        frame.execute_phase(phase, 0.016)

    try:
        Debug.log_error("unrelated history")
        invoke("update")
        invoke("fixed_update")
        assert console.error_count == 3
        probe.broken_update = False
        invoke("update")
        assert console.error_count == 2
        assert [entry.message for entry in console.get_entries() if entry.diagnostic_owner] == [
            "[Script @ RecoveryProbe.fixed_update] ValueError: fixed failed"
        ]
        probe.broken_fixed = False
        invoke("fixed_update")
        assert [entry.message for entry in console.get_entries()] == ["unrelated history"]
    finally:
        frame.close()
        scheduler.unregister_component(probe)


def test_one_frame_uses_one_epoch_for_fixed_update_update_and_late_update(_publish):
    scheduler = RuntimeExecutionScheduler(world_id=0)
    probe = _EpochProbe()
    _publish(_EpochProbe, probe)
    old_methods = (
        _EpochProbe.fixed_update,
        _EpochProbe.update,
        _EpochProbe.late_update,
        _EpochProbe.helper,
    )
    scheduler.register_component(probe)
    frame = scheduler.begin_frame()
    before = frame.epoch

    def new_fixed(self, _delta_time):
        self.calls.append("fixed-new")

    def new_update(self, _delta_time):
        self.calls.append(self.helper())

    def new_late(self, _delta_time):
        self.calls.append("late-new")

    before_publish = current_runtime_epoch()
    try:
        _publish(_EpochProbe, probe)
    except RuntimeError as exc:
        assert "safe point" in str(exc)
    else:
        raise AssertionError("active frame accepted a runtime publication")
    assert current_runtime_epoch() is before_publish

    # The safe-point guard keeps class body and helper lookup unchanged while
    # this frame is alive; direct self.helper() therefore stays old naturally.
    frame.execute_phase("fixed_update", 0.02)
    frame.execute_phase("fixed_update", 0.02)
    frame.execute_phase("update", 0.016)
    frame.execute_phase("late_update", 0.016)
    assert frame.epoch is before
    assert probe.calls == ["fixed-old", "fixed-old", "helper-old", "late-old"]
    frame.close()

    try:
        _EpochProbe.fixed_update = new_fixed
        _EpochProbe.update = new_update
        _EpochProbe.late_update = new_late
        _EpochProbe.helper = lambda self: "helper-new"
        _publish(_EpochProbe, probe)
        next_frame = scheduler.begin_frame()
        try:
            assert next_frame.epoch.epoch_id > before.epoch_id
            next_frame.execute_phase("fixed_update", 0.02)
            next_frame.execute_phase("update", 0.016)
            next_frame.execute_phase("late_update", 0.016)
        finally:
            next_frame.close()
        assert probe.calls[-3:] == ["fixed-new", "helper-new", "late-new"]
    finally:
        (_EpochProbe.fixed_update, _EpochProbe.update,
         _EpochProbe.late_update, _EpochProbe.helper) = old_methods
        _publish(_EpochProbe, probe)


def test_phase_override_add_and_remove_are_published_to_the_next_frame(_publish):
    class AddRemoveProbe(ComponentLifecycleMixin):
        def __init__(self):
            self._component_id = 2
            self._execution_order = 0
            self._native_generation = 1
            self._enabled = True
            self._is_destroyed = False
            self.calls = []

        def update(self, _delta_time):
            self.calls.append("update")

    scheduler = RuntimeExecutionScheduler(world_id=0)
    probe = AddRemoveProbe()
    _publish(AddRemoveProbe, probe)
    scheduler.register_component(probe)
    assert scheduler.phase_plan("late_update") == ()
    assert scheduler.profiler_snapshot()["plan_builds"] == 1

    AddRemoveProbe.late_update = lambda self, _delta_time: self.calls.append("late")
    _publish(AddRemoveProbe, probe)
    assert scheduler.phase_plan("late_update") == (probe,)
    assert scheduler.profiler_snapshot()["plan_builds"] == 2

    del AddRemoveProbe.late_update
    _publish(AddRemoveProbe, probe)
    assert scheduler.phase_plan("late_update") == ()
    assert scheduler.profiler_snapshot()["plan_builds"] == 3


def test_rolled_back_epoch_id_does_not_reuse_phase_presence(_publish):
    from infernux.engine.runtime_dispatch import has_runtime_phase

    class Probe(ComponentLifecycleMixin):
        def update(self, dt):
            pass

    publication = _publish(Probe, None)
    assert has_runtime_phase(Probe, "update")
    publication.rollback()
    del Probe.update
    replacement = _publish(Probe, None)
    assert publication.after.epoch_id == replacement.after.epoch_id
    assert not has_runtime_phase(Probe, "update")


def test_scene_import_does_not_recheck_previous_scene_work(_publish, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from infernux.lib import _Infernux

    class Resident(_EpochProbe):
        pass

    class Incoming(_EpochProbe):
        pass

    resident, incoming = Resident(), Incoming()
    incoming._component_id = 2
    _publish(Resident, resident)
    _publish(Incoming, incoming)
    scheduler = RuntimeExecutionScheduler(world_id=0, native_bridge=True)
    scheduler.register_component(resident)
    scheduler.register_component(incoming)
    checked = []
    levels = []
    # These direct scheduler probes live in the unbound world.
    monkeypatch.setattr(_Infernux, "_RuntimeWorldScope", nullcontext)
    manager = SimpleNamespace(set_runtime_lifecycle_work_available=levels.append,
                              set_runtime_lifecycle_plan=lambda *args: None)
    scheduler.bind_native_bridge(manager)
    original = scheduler._component_has_runtime_work

    def counted(component):
        checked.append(component)
        return original(component)

    monkeypatch.setattr(scheduler, "_component_has_runtime_work", counted)
    Incoming.animation_update = lambda self, dt: None
    _publish(Incoming, incoming)
    assert checked == [incoming]
    assert levels == [True]
    scheduler.unbind_native_bridge()


def test_idle_ui_skips_gameplay_planning_but_can_start_coroutines(scene, monkeypatch):
    from infernux.ui import UIText

    label = scene.create_game_object("Label").add_component(UIText)
    scheduler = RuntimeExecutionScheduler()
    scheduler.register_component(label)
    refresh = scheduler._refresh_owner_active_mirror
    owners = []

    def read_owner(component):
        owners.append(component)
        return refresh(component)

    monkeypatch.setattr(scheduler, "_refresh_owner_active_mirror", read_owner)
    assert scheduler.phase_plan("update") == ()
    assert owners == []

    def animate():
        yield None
        label.text = "Animated"

    label.start_coroutine(animate())
    assert scheduler.phase_plan("update") == (label,)
    scheduler.execute_phase("update", 0.016)
    assert label.text == "Animated"
    assert scheduler.phase_plan("update") == ()


def test_phase_plan_is_not_rebuilt_for_update_or_helper_replacement(_publish):
    class PlanProbe(ComponentLifecycleMixin):
        def __init__(self):
            self._component_id = 3
            self._execution_order = 0
            self._native_generation = 1
            self._enabled = True
            self._is_destroyed = False

        def update(self, _delta_time):
            return self.helper()

        def helper(self):
            return "old"

    scheduler = RuntimeExecutionScheduler(world_id=0)
    probe = PlanProbe()
    _publish(PlanProbe, probe)
    scheduler.register_component(probe)
    plan = scheduler.phase_plan("update")
    assert plan == (probe,)
    assert scheduler.profiler_snapshot()["plan_builds"] == 1

    PlanProbe.update = lambda self, _delta_time: self.helper()
    PlanProbe.helper = lambda self: "new"
    _publish(PlanProbe, probe)

    assert scheduler.phase_plan("update") is plan
    assert scheduler.profiler_snapshot()["plan_builds"] == 1


def test_native_phase_continuations_keep_their_admission_clock_and_delta(monkeypatch):
    from types import SimpleNamespace
    from infernux.components import _component_lifecycle as lifecycle

    manager = SimpleNamespace(simulation_epoch=1, fixed_step_index=3,
                              _frame_time=SimpleNamespace(frame_count=8))
    monkeypatch.setattr(lifecycle, "_get_scene_manager", lambda: manager)
    scheduler = RuntimeExecutionScheduler(world_id=0)
    calls = []

    class YieldingFrame:
        dispatch_plan = {"update": (1, 2), "fixed_update": (1, 2), "physics_pre_step": (1, 2)}
        update_callbacks = {}

        def execute_phase(self, phase, delta, *, cursor, dispatch_frame):
            calls.append((phase, delta, dispatch_frame, cursor[0]))
            cursor[0] += 1

    first, later = YieldingFrame(), YieldingFrame()
    scheduler._native_frame = first
    scheduler.execute_native_phase("update", .1)
    scheduler.execute_native_phase("fixed_update", .02)
    scheduler._native_frame = later
    scheduler.execute_native_phase("physics_pre_step", .02)
    assert scheduler._resume_native_phase("update")
    assert calls[-1] == ("update", .1, first, 1)

    manager.fixed_step_index += 1
    assert scheduler._resume_native_phase("fixed_update")
    assert len(calls) == 4
    scheduler.execute_native_phase("fixed_update", .03)
    assert calls[-1] == ("fixed_update", .03, later, 0)
    assert scheduler._resume_native_phase("physics_pre_step")
    assert len(calls) == 5
    scheduler.execute_native_phase("fixed_update", .09)
    assert calls[-1] == ("fixed_update", .03, later, 1)

    manager._frame_time.frame_count += 1
    scheduler.execute_native_phase("update", .2)
    assert calls[-1] == ("update", .2, later, 0)
    manager.simulation_epoch += 1
    assert scheduler._resume_native_phase("update")
    assert len(calls) == 7


def test_scheduled_lifecycle_uses_published_epoch_for_instance_static_and_class_methods():
    extra_calls = []

    class DirectEntryProbe(ComponentLifecycleMixin):
        def __init__(self):
            self._enabled = True
            self._coroutine_scheduler = None
            self.calls = []

        def update(self, _delta_time):
            self.calls.append("update")

        def fixed_update(self, _delta_time):
            self.calls.append("fixed")

        def late_update(self, _delta_time):
            self.calls.append("late")

        @staticmethod
        def physics_pre_step(delta_time):
            extra_calls.append(("static", delta_time))

        @classmethod
        def physics_post_step(cls, delta_time):
            extra_calls.append((cls, delta_time))

    assert "_runtime_phase_dispatch" not in DirectEntryProbe.__dict__
    assert "_runtime_phase_invokers" not in DirectEntryProbe.__dict__
    probe = DirectEntryProbe()
    publication = publish_runtime_dispatch_epoch((DirectEntryProbe,))
    publication.commit()
    scheduler = RuntimeExecutionScheduler(world_id=0)
    scheduler.register_component(probe)
    frame = scheduler.begin_frame()
    try:
        frame.execute_phase("fixed_update", 0.1)
        frame.execute_phase("update", 0.1)
        frame.execute_phase("late_update", 0.1)
        descriptor = current_runtime_epoch().require_descriptor(DirectEntryProbe)
        assert len(descriptor.phase_invokers) == 6
        frame.execute_phase("physics_pre_step", 0.2)
        frame.execute_phase("physics_post_step", 0.3)
        assert extra_calls == [("static", 0.2), (DirectEntryProbe, 0.3)]
        assert probe.calls == ["fixed", "update", "late"]
        assert "_runtime_phase_dispatch" not in DirectEntryProbe.__dict__
        assert "_runtime_phase_invokers" not in DirectEntryProbe.__dict__
    finally:
        frame.close()
        scheduler.unregister_component(probe)
        publication.rollback()


def test_scheduler_shares_one_cached_invoker_tuple_across_instances_and_frames(_publish):
    class SharedInvokerProbe(ComponentLifecycleMixin):
        def __init__(self):
            self._enabled = True
            self._coroutine_scheduler = None
            self.calls = 0

        def update(self, _delta_time):
            self.calls += 1

    first = SharedInvokerProbe()
    _publish(SharedInvokerProbe, first)
    second = SharedInvokerProbe()
    scheduler = RuntimeExecutionScheduler(world_id=0)
    scheduler.register_component(first)
    scheduler.register_component(second)

    first_frame = scheduler.begin_frame()
    try:
        descriptor = current_runtime_epoch().descriptor_for(SharedInvokerProbe)
        assert descriptor is not None
        assert descriptor.phase_dispatch is descriptor.phase_dispatch
        assert descriptor.phase_invokers is descriptor.phase_invokers
        first_invokers = first_frame.component_snapshots[id(first)][1]
        second_invokers = first_frame.component_snapshots[id(second)][1]
        assert first_invokers is descriptor.phase_invokers
        assert second_invokers is first_invokers
    finally:
        first_frame.close()

    second_frame = scheduler.begin_frame()
    try:
        assert second_frame.component_snapshots[id(first)][1] is first_invokers
        assert second_frame.component_snapshots[id(second)][1] is first_invokers
    finally:
        second_frame.close()

    independent = build_type_dispatch_descriptor(SharedInvokerProbe)
    assert independent.phase_invokers is independent.phase_invokers


def test_helper_lookup_can_use_old_or_current_epoch(_publish):
    probe = _EpochProbe()
    _publish(_EpochProbe, probe)
    old_helper = _EpochProbe.helper
    before = current_runtime_epoch()
    old = resolve_runtime_method(probe, "helper", epoch=before)
    assert old is not None and old() == "helper-old"

    _EpochProbe.helper = lambda self: "helper-new"
    publication = _publish(_EpochProbe, probe)
    try:
        assert resolve_runtime_method(probe, "helper", epoch=before)() == "helper-old"
        assert resolve_runtime_method(probe, "helper", epoch=publication.after)() == "helper-new"
    finally:
        publication.rollback()
        _EpochProbe.helper = old_helper
        _publish(_EpochProbe, probe)


def test_active_frame_rejects_transaction_before_class_mutation(_publish):
    class ActiveTarget(ComponentLifecycleMixin):
        def update(self, _delta_time):
            return self.helper()

        def helper(self):
            return "old"

    class ActiveCandidate(ComponentLifecycleMixin):
        def update(self, _delta_time):
            return self.helper()

        def helper(self):
            return "new"

    ActiveCandidate.__name__ = ActiveTarget.__name__
    ActiveCandidate.__qualname__ = ActiveTarget.__qualname__
    probe = ActiveTarget()
    _publish(ActiveTarget, probe)
    scheduler = RuntimeExecutionScheduler(world_id=0)
    scheduler.register_component(probe)
    frame = scheduler.begin_frame()
    before = current_runtime_epoch()
    request = ComponentBodyReloadRequest(
        file_path="active_target.py",
        target_types=(ActiveTarget,),
        instances_by_type={ActiveTarget: (probe,)},
    )
    transaction = ComponentBodyReloadTransaction(
        (request,),
        ((ActiveTarget, _plan_component_class_body_patch(ActiveTarget, ActiveCandidate)),),
        registry_entries=(),
        registry_snapshot=snapshot_component_registry_state(),
        module_snapshot={},
        diagnostic_snapshot=({}, 0),
        had_live_targets=True,
        member_status=(),
    )
    try:
        with pytest.raises(RuntimeError, match="safe point"):
            transaction.commit()
    finally:
        frame.close()
    assert not transaction.committed and not transaction.rolled_back
    assert current_runtime_epoch() is before
    assert ActiveTarget.helper(probe) == "old"
    transaction.commit()
    assert transaction.committed
    assert ActiveTarget.helper(probe) == "new"


def test_publication_validation_failure_does_not_advance_epoch(monkeypatch):
    class ValidationProbe(ComponentLifecycleMixin):
        def helper(self):
            return "stable"

    before = current_runtime_epoch()
    import infernux.engine.runtime_dispatch as runtime_dispatch

    def fail_validation(*_args, **_kwargs):
        raise RuntimeError("validation failure")

    monkeypatch.setattr(
        runtime_dispatch,
        "validate_runtime_callback_bindings",
        fail_validation,
    )
    try:
        publish_runtime_dispatch_epoch((ValidationProbe,))
    except RuntimeError as exc:
        assert "validation failure" in str(exc)
    else:
        raise AssertionError("validation failure unexpectedly published")
    assert current_runtime_epoch() is before


def test_deferred_commit_publishes_only_at_commit():
    class DeferredProbe(ComponentLifecycleMixin):
        def helper(self):
            return "stable"

    before = current_runtime_epoch()
    publication = publish_runtime_dispatch_epoch(
        (DeferredProbe,),
        defer_commit=True,
    )

    assert current_runtime_epoch() is before
    publication.commit()
    assert current_runtime_epoch() is publication.after
    assert publication.committed is True
    publication.rollback()
    assert current_runtime_epoch() is before


def test_runtime_epoch_publication_rejects_non_owner_thread():
    class WorkerPublicationProbe(ComponentLifecycleMixin):
        def helper(self):
            return "stable"

    # Bind the publication owner deterministically before starting the worker.
    from infernux.engine.runtime_dispatch import assert_runtime_dispatch_safe_point

    assert_runtime_dispatch_safe_point()
    failures = []

    def publish_from_worker():
        try:
            publish_runtime_dispatch_epoch((WorkerPublicationProbe,))
        except Exception as exc:
            failures.append(exc)

    worker = threading.Thread(target=publish_from_worker)
    worker.start()
    worker.join(timeout=2.0)

    assert worker.is_alive() is False
    assert len(failures) == 1
    assert "owner thread" in str(failures[0])


def test_stale_publication_token_cannot_rewind_a_newer_epoch(_publish):
    class StaleProbe(ComponentLifecycleMixin):
        def helper(self):
            return "stable"

    first = _publish(StaleProbe, StaleProbe())
    second = _publish(StaleProbe, StaleProbe())
    first.rollback()
    assert current_runtime_epoch() is second.after
    second.rollback()
    assert current_runtime_epoch() is first.after
