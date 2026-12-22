"""Tests for frame and application lifecycle order and component lookup."""

from __future__ import annotations

import sys
from pathlib import Path

from infernux.components import InxComponent
from infernux.components.builtin.box_collider import BoxCollider
from infernux.components.builtin.rigidbody import Rigidbody
from infernux.components.script_loader import load_all_components_from_file
from infernux.input import Input
from infernux.lib import Vector3
from tests.python.test_play_enter_recovery import authoring_project, complete_transition


def test_unity_component_lookup_and_convenience_apis(scene) -> None:
    class ProbeA(InxComponent):
        pass

    class ProbeB(InxComponent):
        pass

    root = scene.create_game_object("Root")
    child = scene.create_game_object("Child")
    inactive_child = scene.create_game_object("InactiveChild")
    child.transform.set_parent(root.transform)
    inactive_child.transform.set_parent(root.transform)
    inactive_child.active = False

    root_a = root.add_component(ProbeA)
    assert root_a is not None
    assert root_a.name == "Root"
    root_a.name = "RenamedRoot"
    assert root.name == "RenamedRoot"
    assert root_a.name == "RenamedRoot"
    assert root_a.is_active_and_enabled is True

    root_b = root_a.add_component(ProbeB)
    child_b1 = child.add_component(ProbeB)
    child_b2 = child.add_component(ProbeB)
    inactive_b = inactive_child.add_component(ProbeB)
    rb = root_a.add_component(Rigidbody)
    assert rb is not None

    found, got_b = root_a.try_get_component(ProbeB)
    assert found is True and got_b is root_b
    found_rb, got_rb = root.try_get_component(Rigidbody)
    assert found_rb is True and got_rb is not None

    class MissingComp(InxComponent):
        pass

    found_missing, got_missing = root_a.try_get_component(MissingComp)
    assert found_missing is False and got_missing is None

    assert root_a.get_component(ProbeB) is root_b
    assert len(root_a.get_components(ProbeB)) == 1
    assert len(child.get_components(ProbeB)) == 2

    active_descendants = root_a.get_components_in_children(ProbeB, include_inactive=False)
    assert active_descendants == [root_b, child_b1, child_b2]

    all_descendants = root_a.get_components_in_children(ProbeB, include_inactive=True)
    assert all_descendants == [root_b, child_b1, child_b2, inactive_b]

    assert child_b1.get_component_in_parent(ProbeA) is root_a
    ancestors_b = child_b1.get_components_in_parent(ProbeB)
    assert ancestors_b == [child_b1, child_b2, root_b]

    root_a.enabled = False
    assert root_a.is_active_and_enabled is False
    root_a.enabled = True
    root.active = False
    assert root_a.is_active_and_enabled is False


def test_unity_frame_and_application_lifecycle_order(authoring_project) -> None:
    state = authoring_project
    database = state.manager._asset_database
    script_dir = Path(database.assets_root) / state.path.parent.name / "Scripts"
    script_dir.mkdir(parents=True, exist_ok=True)
    script_file = script_dir / "LifecycleRecorder.py"
    script_file.write_text(
        "from infernux.components import InxComponent\n"
        "from infernux.coroutine import WaitForEndOfFrame, WaitForFixedUpdate\n\n"
        "EVENTS = []\n\n"
        "class EarlyProbe(InxComponent):\n"
        "    def awake(self):\n"
        "        EVENTS.append('early:awake')\n"
        "    def on_enable(self):\n"
        "        EVENTS.append('early:on_enable')\n"
        "    def start(self):\n"
        "        EVENTS.append('early:start')\n"
        "        self.start_coroutine(self._co())\n"
        "    def _co(self):\n"
        "        EVENTS.append('early:co_start')\n"
        "        yield WaitForFixedUpdate()\n"
        "        EVENTS.append('early:co_after_fixed')\n"
        "        yield None\n"
        "        EVENTS.append('early:co_after_update')\n"
        "        yield WaitForEndOfFrame()\n"
        "        EVENTS.append('early:co_end_of_frame')\n"
        "    def fixed_update(self, dt: float):\n"
        "        EVENTS.append('early:fixed_update')\n"
        "    def update(self, dt: float):\n"
        "        EVENTS.append('early:update')\n"
        "    def late_update(self, dt: float):\n"
        "        EVENTS.append('early:late_update')\n"
        "    def on_trigger_enter(self, other):\n"
        "        EVENTS.append('early:on_trigger_enter')\n"
        "    def on_application_focus(self, has_focus: bool):\n"
        "        EVENTS.append(f'early:focus:{has_focus}')\n"
        "    def on_application_pause(self, paused: bool):\n"
        "        EVENTS.append(f'early:pause:{paused}')\n"
        "    def on_application_quit(self):\n"
        "        EVENTS.append('early:quit')\n"
        "    def on_disable(self):\n"
        "        EVENTS.append('early:on_disable')\n"
        "    def on_destroy(self):\n"
        "        EVENTS.append('early:on_destroy')\n\n"
        "class LateProbe(InxComponent):\n"
        "    def awake(self):\n"
        "        EVENTS.append('late:awake')\n"
        "    def on_application_pause(self, paused: bool):\n"
        "        EVENTS.append(f'late:pause:{paused}')\n"
        "    def on_application_quit(self):\n"
        "        EVENTS.append('late:quit')\n",
        encoding="utf-8",
    )
    imported = database.import_asset(str(script_file))
    assert imported.succeeded
    classes = {cls.__name__: cls for cls in load_all_components_from_file(str(script_file))}

    scene = state.scene
    actor = scene.create_game_object("Actor")
    actor.transform.position = Vector3(0.0, 0.0, 0.0)
    actor_rb = actor.add_component(Rigidbody)
    actor_rb.use_gravity = False
    actor.add_component(BoxCollider)
    early = actor.add_component(classes["EarlyProbe"])
    early.execution_order = -10
    late = actor.add_component(classes["LateProbe"])
    late.execution_order = 10

    trigger_obj = scene.create_game_object("TriggerZone")
    trigger_obj.transform.position = Vector3(0.0, 0.0, 0.0)
    trigger_col = trigger_obj.add_component(BoxCollider)
    trigger_col.is_trigger = True

    state.path.write_text(scene.serialize_asset(), encoding="utf-8")
    assert database.import_asset(str(state.path)).succeeded

    assert state.manager.enter_play_mode()
    complete_transition(state)
    assert state.manager.is_playing

    events = None
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.startswith("_infernux_runtime_") and mod_name.endswith("LifecycleRecorder"):
            events = getattr(mod, "EVENTS", None)
            if events is not None:
                break
    assert events is not None

    # Advance two simulation frames
    state.host.tick(0.02)
    state.host.tick(0.02)

    assert events.index("early:awake") < events.index("early:on_enable") < events.index("early:start")
    assert events.index("early:awake") < events.index("late:awake")
    assert events.index("early:fixed_update") < events.index("early:co_after_fixed")
    # Play may publish an initial Update before the first fixed step is due.
    # Check ordering inside the frame that actually simulates the trigger.
    fixed = events.index("early:fixed_update")
    update = events.index("early:update", fixed)
    late = events.index("early:late_update", update)
    assert fixed < events.index("early:on_trigger_enter") < update
    assert update < events.index("early:co_after_update") < late
    assert late < events.index("early:co_end_of_frame")

    # Focus transitions during active Play
    Input._notified_game_focus = None
    Input.set_game_focused(False)
    Input.set_game_focused(True)
    assert "early:focus:False" in events
    assert "early:focus:True" in events
    assert events.index("early:focus:False") < events.index("early:focus:True")

    # Pause & Resume across execution_order (-10 before +10)
    assert state.manager.pause()
    assert state.manager.resume()
    p_true_early = events.index("early:pause:True")
    p_true_late = events.index("late:pause:True")
    p_false_early = events.index("early:pause:False")
    p_false_late = events.index("late:pause:False")
    assert p_true_early < p_true_late < p_false_early < p_false_late

    # Exit Play: on_application_quit must precede on_disable and on_destroy
    assert state.manager.exit_play_mode()
    complete_transition(state)
    assert state.manager.is_edit_mode

    q_early = events.index("early:quit")
    q_late = events.index("late:quit")
    dis_idx = len(events) - 1 - events[::-1].index("early:on_disable")
    des_idx = len(events) - 1 - events[::-1].index("early:on_destroy")
    assert q_early < q_late < dis_idx < des_idx
